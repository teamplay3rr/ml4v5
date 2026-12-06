"""The site's queue worker: takes approved match requests and runs them in the cloud.

  python -m ml4v5.worker              # poll every 20 s until Ctrl+C
  python -m ml4v5.worker --once       # take at most one job, then exit
  python -m ml4v5.worker --until-idle # take jobs until none is waiting, then exit
  python -m ml4v5.worker --fetch-blocked   # download helper: videos YouTube blocked for the cloud are downloaded
                                           # on this computer, uploaded, and their jobs queued again

An approved match request becomes a `queued` row of `analysis_jobs`. Loop: the oldest `queued` row is claimed (status
-> running, only if still queued, so two workers never take the same job), then

  python -m ml4v5.analyse <link> [--at <seconds>] [--match=<name>]   (every stage on Modal; the finished files come
                                                                     back to data/analysis/<name>; last stdout
                                                                     line "ADDED <name>")
  ml4v5.upload: rows + gzipped files for that match, completing the same job row (status -> done)

The last output line is written to the job's `progress` every few seconds (the site shows it), with a heartbeat.
A failure sets status `failed` with a short reason in `error` (the request can be retried on the site, and the
retry continues in the cloud where the run stopped); the full output stays in data/logs/job-<id>.log.
A job left `running` with no heartbeat for STALE_MIN minutes (the worker stopped) goes back to `queued`.
Secrets come from the environment or the env file (ML4V5_ENV_FILE, default worker/.env, see ml4v5.config); they are
never printed.

Watchdog: a job's ml4v5.analyse is stopped after VEX_WORKER_ADD_MIN minutes (default 90) in total or
VEX_WORKER_SILENT_MIN minutes (default 20) without a line of output; each confirmation after VEX_WORKER_CONFIRM_MIN
minutes (default 20). The job then fails with "timed out".

Every update of a claimed row is conditional on it still being this worker's running row: when a job
was requeued (stale heartbeat) and taken again, the first run stops instead of publishing over the second.

Confirmations: the site admin says which robot of an alliance is which team. The oldest `queued` row of
`analysis_confirmations` is claimed the same way and run as

  python -m ml4v5.analyse --confirm <m> --alliance red|blue [--swap] [--run-id ..] [--rev ..]
      (in the cloud: swap paths, rules, stacks, team play; the files come back)
  ml4v5.upload of that match (same job row, which stays "done")

Confirmations go before new matches: they take a minute, a new match takes many minutes.

Removals: the site admin removed a finished match on the site, which already deleted its rows and replay files.
The oldest `queued` row of `analysis_removals` is claimed the same way, then the match is deleted from the cloud
storage (`python -m ml4v5.analyse --forget <name>`, its clip too when no other match uses it), its results here
and its job log, and any replay files still left in storage are swept.

A folder that a current job on the site still uses (the same video added again) is kept. Removals go first.
  --only jobs | confirm | remove     process only one kind
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ml4v5 import upload
from ml4v5.jsonio import Busy, folder_lock, safe_name

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / "data" / "logs"
REMOVE_LOCK_WAIT_S = 120.0      # a removal waits this long for a run that holds the match folder's lock
POLL_S = 20.0
HEARTBEAT_S = 10.0
STALE_MIN = 15
TAIL_LINES = 25
REQUEUE_EVERY_S = 60.0          # the stale-requeue UPDATEs run at most once a minute, not every poll
MAX_BACKOFF_S = 300.0           # consecutive poll failures (network down) back off up to 5 min


def _env_min(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, default)) * 60.0
    except ValueError:
        return default * 60.0


# At most this many new-match runs start in a calendar month (UTC); 0 = no limit. Counted in analysis_runs, so a
# removed match still counts. Further approved jobs stay queued until the next month.
MONTHLY_MAX = int(os.environ.get("VEX_WORKER_MONTHLY_MAX") or 0)
ADD_TOTAL_S = _env_min("VEX_WORKER_ADD_MIN", 90)
ADD_SILENT_S = _env_min("VEX_WORKER_SILENT_MIN", 20)
CONFIRM_TOTAL_S = _env_min("VEX_WORKER_CONFIRM_MIN", 20)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _best(fn, *args, **kw):
    """A status write that must not kill the worker (a network blip while reporting a failure)."""
    try:
        return fn(*args, **kw)
    except Exception as e:
        print(f"worker: {getattr(fn, '__name__', 'update')} failed:", type(e).__name__, str(e)[:200], flush=True)
        return None


_last_run: dict[str, float] = {}


def _due(kind: str, every: float = REQUEUE_EVERY_S) -> bool:
    now = time.monotonic()
    if now - _last_run.get(kind, float("-inf")) < every:
        return False
    _last_run[kind] = now
    return True


class Store:
    """The few queries the worker needs (a fake with the same methods can stand in for it).

    me: this worker's id; when set, progress/fail/publish/confirmation updates only touch rows this worker still
    holds as running (uses the `worker` column).
    """

    def __init__(self, db, me: str | None = None):
        self.db = db
        self.me = me

    def _mine(self, q):
        q = q.eq("status", "running")
        return q.eq("worker", self.me) if self.me else q

    def requeue_stale(self, minutes: int = STALE_MIN) -> int:
        cut = (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat(timespec="seconds")
        r = (self.db.table("analysis_jobs").update({"status": "queued", "worker": None, "updated_at": now_iso(),
                                                    "progress": "Waiting for the worker (restarted)"})
             .eq("status", "running").lt("heartbeat_at", cut).execute())
        return len(r.data or [])

    def next_queued(self) -> dict | None:
        cols = "id, match_key, source_url, youtube_id, at_seconds"
        try:  # an older schema has no match_hint column
            r = self.db.table("analysis_jobs").select(cols + ", match_hint").eq("status", "queued").order("created_at").limit(1).execute()
        except Exception as e:
            if "match_hint" not in str(e) and "42703" not in str(e):
                raise
            r = self.db.table("analysis_jobs").select(cols).eq("status", "queued").order("created_at").limit(1).execute()
        return (r.data or [None])[0]

    def claim(self, job_id: str, worker: str) -> bool:
        t = now_iso()
        r = (self.db.table("analysis_jobs").update({"status": "running", "worker": worker, "started_at": t, "heartbeat_at": t,
                                                    "updated_at": t, "progress": "Starting", "error": None})
             .eq("id", job_id).eq("status", "queued").execute())
        return bool(r.data)

    def runs_this_month(self) -> int:
        start = datetime.now(timezone.utc).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        r = (self.db.table("analysis_runs").select("id", count="exact")
             .gte("started_at", start.isoformat(timespec="seconds")).limit(1).execute())
        return r.count or 0

    def note_run(self, job_id: str) -> None:
        self.db.table("analysis_runs").insert({"job_id": job_id}).execute()

    def blocked_jobs(self) -> list[dict]:
        r = (self.db.table("analysis_jobs").select("id, match_key, source_url, youtube_id, at_seconds, error")
             .eq("status", "failed").like("error", YOUTUBE_BLOCKED + "%").order("updated_at").limit(5).execute())
        return r.data or []

    def requeue_fetched(self, job_id: str) -> bool:
        t = now_iso()
        r = (self.db.table("analysis_jobs").update({"status": "queued", "error": None, "worker": None, "started_at": None,
                                                    "finished_at": None, "updated_at": t,
                                                    "progress": "Waiting for the worker (video uploaded)"})
             .eq("id", job_id).eq("status", "failed").execute())
        return bool(r.data)

    def fetch_failed(self, job_id: str, reason: str) -> None:
        # a new first sentence, so the helper does not try this job again and again
        self.db.table("analysis_jobs").update({"error": reason[:2000], "updated_at": now_iso()}) \
            .eq("id", job_id).eq("status", "failed").execute()

    def progress(self, job_id: str, text: str) -> bool:
        """False when the row is no longer this worker's running job (requeued, failed, taken by another)."""
        t = now_iso()
        r = self._mine(self.db.table("analysis_jobs").update({"progress": text[:500], "heartbeat_at": t, "updated_at": t})
                       .eq("id", job_id)).execute()
        return bool(r.data)

    def fail(self, job_id: str, error: str) -> None:
        t = now_iso()
        self._mine(self.db.table("analysis_jobs").update({"status": "failed", "error": error[-2000:], "progress": None,
                                                          "finished_at": t, "updated_at": t}).eq("id", job_id)).execute()

    # ---- confirmations (missing table = nothing to do)
    def requeue_stale_confirmations(self, minutes: int = STALE_MIN) -> int:
        cut = (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat(timespec="seconds")
        r = (self.db.table("analysis_confirmations").update({"status": "queued", "worker": None, "updated_at": now_iso()})
             .eq("status", "running").lt("heartbeat_at", cut).execute())
        return len(r.data or [])

    def next_confirmation(self) -> dict | None:
        r = (self.db.table("analysis_confirmations")
             .select("id, job_id, alliance, swap, run_id, rev, analysis_jobs(match_key, analysis_name, status)")
             .eq("status", "queued").order("created_at").limit(1).execute())
        row = (r.data or [None])[0]
        if row:
            j = row.pop("analysis_jobs") or {}
            row.update(match_key=j.get("match_key"), analysis_name=j.get("analysis_name") or j.get("match_key"),
                       job_status=j.get("status"))
        return row

    def claim_confirmation(self, cid: str, worker: str) -> bool:
        t = now_iso()
        r = (self.db.table("analysis_confirmations").update({"status": "running", "worker": worker, "started_at": t,
                                                             "heartbeat_at": t, "updated_at": t, "error": None})
             .eq("id", cid).eq("status", "queued").execute())
        return bool(r.data)

    def confirmation_beat(self, cid: str) -> None:
        t = now_iso()
        self._mine(self.db.table("analysis_confirmations").update({"heartbeat_at": t, "updated_at": t}).eq("id", cid)).execute()

    def finish_confirmation(self, cid: str, error: str | None = None) -> None:
        t = now_iso()
        self._mine(self.db.table("analysis_confirmations").update({"status": "failed" if error else "done",
                                                                   "error": error[-2000:] if error else None,
                                                                   "finished_at": t, "updated_at": t}).eq("id", cid)).execute()

    # ---- removals (missing table = nothing to do)
    def requeue_stale_removals(self, minutes: int = STALE_MIN) -> int:
        cut = (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat(timespec="seconds")
        r = (self.db.table("analysis_removals").update({"status": "queued", "worker": None, "updated_at": now_iso()})
             .eq("status", "running").lt("heartbeat_at", cut).execute())
        return len(r.data or [])

    def next_removal(self) -> dict | None:
        r = (self.db.table("analysis_removals").select("id, job_id, match_key, analysis_name")
             .eq("status", "queued").order("created_at").limit(1).execute())
        return (r.data or [None])[0]

    def claim_removal(self, rid: str, worker: str) -> bool:
        t = now_iso()
        r = (self.db.table("analysis_removals").update({"status": "running", "worker": worker, "started_at": t,
                                                        "heartbeat_at": t, "updated_at": t, "error": None})
             .eq("id", rid).eq("status", "queued").execute())
        return bool(r.data)

    def removal_beat(self, rid: str) -> None:
        t = now_iso()
        self._mine(self.db.table("analysis_removals").update({"heartbeat_at": t, "updated_at": t}).eq("id", rid)).execute()

    def finish_removal(self, rid: str, error: str | None = None) -> None:
        t = now_iso()
        self._mine(self.db.table("analysis_removals").update({"status": "failed" if error else "done",
                                                              "error": error[-2000:] if error else None,
                                                              "finished_at": t, "updated_at": t}).eq("id", rid)).execute()

    def release_removal(self, rid: str) -> None:
        """Back to queued (the match folder was busy); the next poll tries again."""
        self._mine(self.db.table("analysis_removals").update({"status": "queued", "worker": None, "updated_at": now_iso()})
                   .eq("id", rid)).execute()

    def folder_in_use(self, name: str) -> bool:
        """True when a job still on the site (any status) uses data/analysis/<name>: the same video added again."""
        a = self.db.table("analysis_jobs").select("id").eq("analysis_name", name).limit(1).execute()
        if a.data:
            return True
        b = self.db.table("analysis_jobs").select("id").is_("analysis_name", "null").eq("match_key", name).limit(1).execute()
        return bool(b.data)

    def job_exists(self, match_key: str) -> bool:
        r = self.db.table("analysis_jobs").select("id").eq("match_key", match_key).limit(1).execute()
        return bool(r.data)

    def sweep_files(self, match_key: str) -> int:
        """Replay files still in storage under <key>/ (the site deletes them too; this catches leftovers)."""
        prefix = match_key
        left = self.db.storage.from_(upload.BUCKET).list(prefix) or []
        names = [f"{prefix}/{o['name']}" for o in left if o.get("name")]
        if names:
            self.db.storage.from_(upload.BUCKET).remove(names)
        return len(names)

    def publish(self, job: dict, name: str, republish: bool = False) -> None:
        """republish: a confirmation of a finished job; the row stays "done" throughout."""
        b = upload.build(name, match_key=job["match_key"])
        upload.send(self.db, b, job_id=job["id"], worker=None if republish else self.me, republish=republish)


def add_command(job: dict) -> list[str]:
    link = job.get("source_url") or f"https://www.youtube.com/watch?v={job['youtube_id']}"
    cmd = [sys.executable, "-m", "ml4v5.analyse", link]
    if job.get("at_seconds") is not None:
        cmd += ["--at", str(int(round(float(job["at_seconds"]))))]
    if job.get("match_hint"):  # the match name typed on the site: finds it in a video of several matches
        # --match=<hint>: a hint starting with "-" ("-1", "--x") must not be parsed as an option
        cmd.append(f"--match={job['match_hint']}")
    return cmd


def parse_added(lines) -> str | None:
    for line in reversed(list(lines)):
        s = line.strip()
        if s.startswith("ADDED "):
            return s[6:].strip() or None
    return None


# ---- short, user-readable errors ------------------------------------------------------------------------
_PATH_RE = re.compile(r"""(?:[A-Za-z]:[\\/]|\\\\|/(?:home|Users|tmp|mnt|var|opt)/)[^\s'"]*""")
_EXC_RE = re.compile(r"^[A-Za-z_][\w.]*(Error|Exception|Exit|Interrupt)\b")


def redact(text: str) -> str:
    """Local file paths (they carry the Windows user name and folder layout) -> <path>."""
    return _PATH_RE.sub("<path>", text)


YOUTUBE_BLOCKED = "YouTube blocked the cloud's download of this video (its bot check)."
_STAGE_RE = re.compile(r"^(?:plan|analyze|sam2|finish|stacks|scouting|collect|confirm|forget): ")


def fetch_command(job: dict) -> str:
    """The command that downloads a job's video on the user's computer and uploads it to the cloud (ml4v5.fetch)."""
    link = job.get("source_url") or f"https://www.youtube.com/watch?v={job['youtube_id']}"
    at = job.get("at_seconds")
    return f"uv run python -m ml4v5.fetch {link}" + (f" --at {int(round(float(at)))}" if at is not None else "")


def short_error(tail: list[str], code: int | None = None) -> str:
    """The line a site user can act on, instead of the raw output tail (tracebacks, local paths).

    The last "worker: ..." / "add: ..." line (the resume command, a local CLI hint, is dropped), else the last
    exception line, else a generic message.
    """
    if any("not a bot" in line or "YouTube download failed" in line for line in tail):
        return YOUTUBE_BLOCKED
    for line in reversed(tail):
        s = _STAGE_RE.sub("", line.strip())          # "plan: add: ..." (a cloud stage's line, see ml4v5.analyse)
        if s.startswith(("worker:", "add:")):
            return redact(s.split("; resume with:")[0]).strip()[:500]
    for line in reversed(tail):
        s = line.strip()
        if _EXC_RE.match(s):
            return redact(s)[:300]
    return f"The analysis failed (exit {code})." if code is not None else "The analysis failed."


def _log_path(kind: str, ident: str) -> Path:
    return LOG_DIR / f"{kind}-{re.sub(r'[^A-Za-z0-9_-]', '', str(ident))[:40]}.log"


def _open_log(kind: str, ident: str):
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        f = open(_log_path(kind, ident), "a", encoding="utf-8")
        f.write(f"==== {now_iso()}\n")
        return f
    except OSError:
        return None


def _log_hint(kind: str, ident: str) -> str:
    from ml4v5.analyse import deployed_app
    if deployed_app():                    # a scheduled cloud worker's files are gone when it stops
        return ""
    return f" (full log on the worker: data/logs/{_log_path(kind, ident).name})"


# ---- running a command with a watchdog -----------------------------------------------------------------
def kill_tree(p: subprocess.Popen) -> None:
    """Kill p and everything it started (yt-dlp/ffmpeg, the SAM 2 GPU process, modal)."""
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True, timeout=30)
        except Exception:
            pass
    try:
        p.kill()
    except OSError:
        pass


def run_add(job: dict, on_line, cmd: list[str] | None = None, *, total_s: float | None = None,
            silent_s: float | None = None, abort: threading.Event | None = None) -> tuple[int, list[str]]:
    """Runs ml4v5.analyse (or cmd), streaming every output line to on_line; returns (exit code, last lines).

    The process tree is killed after total_s seconds in total, silent_s seconds without a line, or when abort
    is set (the row was taken away from this worker); the returned tail then ends with a "worker: ..." line and
    the code is non-zero.
    """
    cmd = cmd or add_command(job)
    total_s = ADD_TOTAL_S if total_s is None else total_s
    silent_s = ADD_SILENT_S if silent_s is None else silent_s
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         text=True, encoding="utf-8", errors="replace", env=env)
    tail: deque[str] = deque(maxlen=TAIL_LINES)
    assert p.stdout is not None
    lines: queue.Queue = queue.Queue()

    def pump() -> None:
        try:
            for raw in p.stdout:
                lines.put(raw)
        except (OSError, ValueError):
            pass
        finally:
            lines.put(None)

    threading.Thread(target=pump, daemon=True).start()
    t0 = last = time.monotonic()
    why = None
    while True:
        try:
            raw = lines.get(timeout=0.5)
        except queue.Empty:
            raw = ""
        if raw is None:
            break
        line = raw.rstrip()
        if line:
            last = time.monotonic()
            tail.append(line)
            print("  |", line, flush=True)
            on_line(line)
        now = time.monotonic()
        if abort is not None and abort.is_set():
            why = "stopped: this job was requeued or taken by another worker"
        elif now - t0 > total_s:
            why = f"timed out after {total_s / 60:.0f} min"
        elif now - last > silent_s:
            why = f"timed out: no progress for {silent_s / 60:.0f} min"
        if why:
            kill_tree(p)
            break
    try:
        code = p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        code = None
    if why:
        prev = tail[-1] if tail else "no output"
        msg = f"worker: {why} (last step: {prev[:200]})"
        tail.append(msg)
        print("  |", msg, flush=True)
        on_line(msg)
        code = code if code not in (0, None) else -9
    return (code if code is not None else -9), list(tail)


def process(store: Store, job: dict, runner=None) -> str:
    """Runs one claimed job to done / failed / lost; returns the final status.

    "lost": the row was requeued or taken by another worker meanwhile; this run stops and writes nothing more.
    """
    lost = threading.Event()
    runner = runner or functools.partial(run_add, abort=lost)
    last = {"text": "Starting"}
    lock = threading.Lock()
    stop = threading.Event()
    log = _open_log("job", job["id"])

    def on_line(line: str) -> None:
        with lock:
            last["text"] = line
            if log:
                try:
                    log.write(line + "\n")
                    log.flush()
                except (OSError, ValueError):
                    pass

    def beat() -> None:  # progress + heartbeat even while a long step prints nothing
        while not stop.wait(HEARTBEAT_S):
            with lock:
                text = last["text"]
            try:
                if store.progress(job["id"], text) is False:
                    print("worker: the job is no longer ours (requeued or taken); stopping it", flush=True)
                    lost.set()
                    return
            except Exception as e:  # a network blip must not kill the job
                print("worker: heartbeat failed:", type(e).__name__, flush=True)

    hb = threading.Thread(target=beat, daemon=True)
    hb.start()

    def quiet() -> None:
        # No heartbeat after this point: a late beat would write a progress line over the final status.
        stop.set()
        hb.join(timeout=HEARTBEAT_S + 5)

    try:
        code, tail = runner(job, on_line)
        quiet()
        if lost.is_set():
            return "lost"
        name = parse_added(tail)
        if code != 0 or not name:
            why = short_error(tail, code) if tail else f"ml4v5.analyse exited with {code}"
            if why == YOUTUBE_BLOCKED:
                why += (" The download helper on your computer (python -m ml4v5.worker --fetch-blocked) fetches it "
                        f"and queues it again; or run `{fetch_command(job)}`, then run it again.")
            _best(store.fail, job["id"], why + _log_hint("job", job["id"]))
            return "failed"
        if store.progress(job["id"], f"Uploading {name}") is False:
            return "lost"
        store.publish(job, name)
        return "done"
    except upload.LostJob as e:
        print("worker:", e, flush=True)
        return "lost"
    except Exception as e:
        quiet()
        on_line(f"worker: {type(e).__name__}: {e}")
        _best(store.fail, job["id"], f"{type(e).__name__}: {redact(str(e))}"[:500] + _log_hint("job", job["id"]))
        return "failed"
    finally:
        quiet()
        if log:
            log.close()


def confirm_commands(c: dict) -> list[list[str]]:
    """The steps of one confirmation, in order (all from the worker folder)."""
    m = c["analysis_name"]
    first = [sys.executable, "-m", "ml4v5.analyse", "--confirm", m, "--alliance", c["alliance"]]
    if c.get("swap"):
        first.append("--swap")
    # --opt=value: a value starting with "-" must not be read as an option
    if c.get("run_id"):
        first.append(f"--run-id={c['run_id']}")
    if c.get("rev") is not None:
        first.append(f"--rev={c['rev']}")
    return [first]


def stale_message(tail: list[str], code: int | None = None) -> str:
    """The useful line from ml4v5.confirm's JSON.

    It prints {"error": ...} and exits 3 when the match changed since the page loaded, and exits 4 when the names
    were saved but the stack rescore failed (the JSON then carries "stacks": "failed: ...").
    """
    for line in reversed(tail):
        if line.startswith("{") and ('"error"' in line or '"stacks"' in line):
            try:
                body = json.loads(line)
            except ValueError:
                break
            if body.get("error"):
                return body["error"]
            if str(body.get("stacks", "")).startswith("failed:"):
                return ("The names were saved, but the points could not be recalculated ("
                        f"{redact(body['stacks'][8:].strip())}). Saving again will retry.")
    return short_error(tail, code)


def process_confirmation(store: Store, c: dict, runner=None) -> str:
    """Runs one claimed confirmation to done / failed; returns the final status."""
    log = _open_log("confirm", c["id"])

    def on_line(line: str) -> None:
        if log:
            try:
                log.write(line + "\n")
            except (OSError, ValueError):
                pass

    runner = runner or (lambda cmd, ol: run_add(c, ol, cmd=cmd, total_s=CONFIRM_TOTAL_S, silent_s=CONFIRM_TOTAL_S))
    stop = threading.Event()

    def beat() -> None:
        while not stop.wait(HEARTBEAT_S):
            try:
                store.confirmation_beat(c["id"])
            except Exception as e:
                print("worker: heartbeat failed:", type(e).__name__, flush=True)

    hb = threading.Thread(target=beat, daemon=True)
    hb.start()

    def finish(error: str | None = None) -> None:
        stop.set()
        hb.join(timeout=HEARTBEAT_S + 5)
        _best(store.finish_confirmation, c["id"], error)

    try:
        if not c.get("analysis_name") or c.get("job_status") != "done":
            finish("That match has no finished replay to confirm.")
            return "failed"
        try:
            safe_name(c["analysis_name"])      # a folder name, never a path
        except ValueError:
            finish("That match has an invalid analysis name.")
            return "failed"
        # No local copy needed: the cloud holds the match and sends every result file back after the confirmation
        # (a worker on a schedule starts with an empty folder each time).
        for cmd in confirm_commands(c):
            code, tail = runner(cmd, on_line)
            if code != 0:
                why = stale_message(tail, code) if "--confirm" in cmd else short_error(tail, code)
                hint = "" if ("--confirm" in cmd and code == 3) else _log_hint("confirm", c["id"])
                finish((why or f"{cmd[2]} exited with {code}") + hint)
                return "failed"
        # the job row is already "done": republish keeps it "done", and a failure leaves it as it was
        store.publish({"id": c["job_id"], "match_key": c["match_key"]}, c["analysis_name"],
                      republish=True)
        finish()
        return "done"
    except Exception as e:
        on_line(f"worker: {type(e).__name__}: {e}")
        finish(f"{type(e).__name__}: {redact(str(e))}"[:500])
        return "failed"
    finally:
        stop.set()
        if log:
            log.close()


def take_confirmation(store: Store, me: str) -> bool:
    """Processes one queued confirmation if there is one. False when none (or the table is missing).

    Never raises: a network error while polling, claiming or finishing is logged.
    """
    try:
        if _due("confirmations"):
            n = store.requeue_stale_confirmations()
            if n:
                print(f"requeued {n} stale confirmation(s)", flush=True)
        c = store.next_confirmation()
    except Exception as e:  # the analysis_confirmations table does not exist
        if "PGRST205" not in str(e) and "analysis_confirmations" not in str(e):
            print("worker: confirmation poll failed:", type(e).__name__, str(e)[:200], flush=True)
        return False
    try:
        if not c or not store.claim_confirmation(c["id"], me):
            return False
    except Exception as e:
        print("worker: confirmation claim failed:", type(e).__name__, str(e)[:200], flush=True)
        return False
    print(f"confirm {c['id'][:8]} {c['match_key']} {c['alliance']} swap={c['swap']}", flush=True)
    print(f"confirm {c['id'][:8]} -> {process_confirmation(store, c)}", flush=True)
    return True


def _rmtree(path: Path) -> None:
    """shutil.rmtree that also removes read-only files (Windows marks some downloaded/cached files read-only)."""
    def force(fn, p, exc):
        try:
            os.chmod(p, 0o700)
            fn(p)
        except OSError:
            raise exc from None
    shutil.rmtree(path, onexc=force)   # Python >= 3.12 (pyproject)


def delete_local(name: str, job_id: str | None = None) -> list[str]:
    """Permanently deletes the results in data/analysis/<name> and the job's log (the cloud copy goes with
    `ml4v5.analyse --forget`).

    Returns what was deleted (paths relative to the worker folder). Raises Busy when another run (a
    confirmation) still holds the folder after REMOVE_LOCK_WAIT_S.
    """
    safe_name(name)
    gone: list[str] = []
    folder = upload.ANALYSIS / name
    # leftovers of a removal that crashed halfway (names starting with "_" are not match folders)
    for old in upload.ANALYSIS.glob(f"_removing-{name}-*") if upload.ANALYSIS.exists() else []:
        _rmtree(old)
    if folder.is_dir():
        with folder_lock(folder, wait_s=REMOVE_LOCK_WAIT_S):
            pass                         # nobody is using it right now; the rename below takes it away at once
        trash = upload.ANALYSIS / f"_removing-{name}-{int(time.time())}"
        try:
            folder.rename(trash)          # atomic: other runs never see a half-deleted match folder
        except PermissionError as e:
            raise Busy(f"{name} is in use (a file inside is open)") from e
        _rmtree(trash)
        gone.append(f"data/analysis/{name}")
    if job_id:
        log = _log_path("job", job_id)
        if log.exists():
            log.unlink()
            gone.append(f"data/logs/{log.name}")
    return gone


def process_removal(store: Store, r: dict, runner=None) -> str:
    """Runs one claimed removal to done / failed; returns the final status."""
    log = _open_log("remove", r["id"])

    def on_line(line: str) -> None:
        print("  |", line, flush=True)
        if log:
            try:
                log.write(line + "\n")
            except (OSError, ValueError):
                pass

    runner = runner or (lambda cmd, ol: run_add(r, ol, cmd=cmd, total_s=CONFIRM_TOTAL_S, silent_s=CONFIRM_TOTAL_S))
    stop = threading.Event()

    def beat() -> None:
        while not stop.wait(HEARTBEAT_S):
            try:
                store.removal_beat(r["id"])
            except Exception as e:
                print("worker: heartbeat failed:", type(e).__name__, flush=True)

    hb = threading.Thread(target=beat, daemon=True)
    hb.start()

    def finish(error: str | None = None) -> None:
        stop.set()
        hb.join(timeout=HEARTBEAT_S + 5)
        _best(store.finish_removal, r["id"], error)

    try:
        name = r.get("analysis_name") or r.get("match_key")
        try:
            safe_name(name)              # a folder name, never a path
        except ValueError:
            finish("That match has an invalid analysis name.")
            return "failed"
        if store.job_exists(r["match_key"]):
            # the same video was added again after the removal: its new files live under the same key
            on_line(f"remove: {r['match_key']} is on the site again; storage files kept")
        else:
            n = store.sweep_files(r["match_key"])
            if n:
                on_line(f"remove: {n} leftover replay file(s) deleted from storage")
        if store.folder_in_use(name):
            on_line(f"remove: data/analysis/{name} is used by a match on the site again; folder kept")
        else:
            code, tail = runner([sys.executable, "-m", "ml4v5.analyse", "--forget", name], on_line)
            if code != 0:
                finish((short_error(tail, code) or "the cloud copy could not be deleted") + _log_hint("remove", r["id"]))
                return "failed"
            try:
                gone = delete_local(name, r.get("job_id"))
            except Busy as e:
                # another run holds the folder: give the row back, the next poll tries again
                on_line(f"remove: {e}; trying again later")
                stop.set()
                hb.join(timeout=HEARTBEAT_S + 5)
                _best(store.release_removal, r["id"])
                return "busy"
            on_line("remove: deleted " + (", ".join(gone) if gone else "nothing else"))
        finish()
        return "done"
    except Exception as e:
        on_line(f"worker: {type(e).__name__}: {e}")
        finish(f"{type(e).__name__}: {redact(str(e))}"[:500] + _log_hint("remove", r["id"]))
        return "failed"
    finally:
        stop.set()
        if log:
            log.close()


def take_removal(store: Store, me: str) -> bool:
    """Processes one queued removal if there is one. False when none (or the table is missing). Never raises."""
    try:
        if _due("removals"):
            n = store.requeue_stale_removals()
            if n:
                print(f"requeued {n} stale removal(s)", flush=True)
        r = store.next_removal()
    except Exception as e:  # the analysis_removals table does not exist
        if "PGRST205" not in str(e) and "analysis_removals" not in str(e):
            print("worker: removal poll failed:", type(e).__name__, str(e)[:200], flush=True)
        return False
    try:
        if not r or not store.claim_removal(r["id"], me):
            return False
    except Exception as e:
        print("worker: removal claim failed:", type(e).__name__, str(e)[:200], flush=True)
        return False
    print(f"remove {r['id'][:8]} {r['match_key']} ({r.get('analysis_name') or r['match_key']})", flush=True)
    status = process_removal(store, r)
    print(f"remove {r['id'][:8]} -> {status}", flush=True)
    return status != "busy"


def fetch_blocked(store: Store) -> bool:
    """The download helper (on a computer YouTube does not block): a job the cloud could not download is downloaded
    here, uploaded to the cloud storage (ml4v5.fetch) and queued again; the cloud worker then uses that copy."""
    jobs = store.blocked_jobs()
    if not jobs:
        return False
    import modal
    from ml4v5.fetch import fetch_here
    volume = modal.Volume.from_name("ml4v5-work", create_if_missing=True)
    for job in jobs:
        link = job.get("source_url") or f"https://www.youtube.com/watch?v={job['youtube_id']}"
        at = job.get("at_seconds")
        print(f"helper: job {job['id'][:8]} {job['match_key']}: YouTube blocked the cloud; downloading here", flush=True)
        try:
            ok = fetch_here(link, str(int(round(float(at)))) if at is not None else None, volume,
                            why="helper: downloading the video on this computer (download only) for the cloud")
        except Exception as e:
            print("helper:", type(e).__name__, redact(str(e))[:200], flush=True)
            ok = False
        if ok and store.requeue_fetched(job["id"]):
            print(f"helper: job {job['id'][:8]} uploaded and queued again", flush=True)
        elif not ok:
            _best(store.fetch_failed, job["id"], "YouTube blocked the cloud's download, and the download helper on your "
                  f"computer could not download it either. Try `{fetch_command(job)}` yourself, then run it again.")
    return True


def take_job(store: Store, me: str) -> bool:
    """Processes one queued job if there is one; raises on a poll/claim error (main backs off)."""
    if _due("jobs"):
        n = store.requeue_stale()
        if n:
            print(f"requeued {n} stale job(s)", flush=True)
    job = store.next_queued()
    if not job:
        return False
    if MONTHLY_MAX and store.runs_this_month() >= MONTHLY_MAX:
        if _due("cap", 3600):
            print(f"worker: {MONTHLY_MAX} runs this month already; queued jobs wait until the next month", flush=True)
        return False
    if not store.claim(job["id"], me):
        return False
    if MONTHLY_MAX:
        _best(store.note_run, job["id"])
    print(f"job {job['id'][:8]} {job['match_key']}: {job.get('source_url')}", flush=True)
    print(f"job {job['id'][:8]} -> {process(store, job)}", flush=True)
    return True


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--once", action="store_true", help="take at most one job, then exit")
    ap.add_argument("--fetch-blocked", action="store_true", help="the download helper: only download, on this "
                    "computer, the videos YouTube blocked for the cloud, and queue those jobs again")
    ap.add_argument("--until-idle", action="store_true", help="take jobs until none is waiting, then exit (for a "
                    "worker started on a schedule)")
    ap.add_argument("--interval", type=float, default=POLL_S)
    ap.add_argument("--env", type=Path, default=upload.DEFAULT_ENV)
    ap.add_argument("--only", choices=("jobs", "confirm", "remove"),
                    help="process only new matches, only confirmations or only removals")
    a = ap.parse_args(argv)
    me = f"{socket.gethostname()}:{os.getpid()}"
    store = Store(upload.client(a.env), me=me)
    upload.check_ready(store.db)
    failures = 0
    if not a.fetch_blocked:
        print(f"worker {me}: polling analysis_removals + analysis_confirmations + analysis_jobs every {a.interval:.0f} s (Ctrl+C stops)", flush=True)
    if a.fetch_blocked:
        print("helper: watching for jobs YouTube blocked for the cloud (every minute; Ctrl+C stops)", flush=True)
        while True:
            try:
                fetch_blocked(store)
                failures = 0
            except KeyboardInterrupt:
                raise
            except Exception as e:
                failures += 1
                print("helper: poll failed:", type(e).__name__, str(e)[:200], flush=True)
            if a.once:
                return
            time.sleep(min(MAX_BACKOFF_S, 60 * 2 ** min(failures, 2)))
    while True:
        try:
            if a.only in (None, "remove") and take_removal(store, me):
                failures = 0
                if a.once:
                    return
                continue
            if a.only in (None, "confirm") and take_confirmation(store, me):
                failures = 0
                if a.once:
                    return
                continue
            if a.only in (None, "jobs") and take_job(store, me):
                failures = 0
                if a.once:
                    return
                continue
            failures = 0
            if a.until_idle:
                return
        except KeyboardInterrupt:
            raise
        except Exception as e:  # database or network down: keep polling, slower
            failures += 1
            print("worker: poll failed:", type(e).__name__, str(e)[:200], flush=True)
        if a.once or (a.until_idle and failures >= 3):
            return
        time.sleep(min(MAX_BACKOFF_S, a.interval * 2 ** min(failures, 4)) if failures else a.interval)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("worker stopped")
