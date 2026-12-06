"""Publish analysed matches to a match database and its file storage.

  python -m ml4v5.upload <match> [<match> ...]             # to the database
  python -m ml4v5.upload <match> --to-dir <folder>         # same rows/files, to a folder

What goes up per match:
  analysis_jobs        one row (upsert on match_key; match_key = the analysis name unless --job-id is given)
  analysis_robots      the four robots (team, alliance, seen %, how the names were decided)
  analysis_team_stats  per team from scouting.json (points, toggles, park, cycles, territory + the whole entry)
  analysis_events      scouting.json events (score / remove / toggle / park with time and field position)
  Storage "analysis"   <match_key>/{tracks,stacks,scouting}.<hash>.json.gz (gzipped)

The YouTube video and its sync offset come from data/analysis/<m>/add.json (ml4v5.add: a livestream clip starts
at at - 30 s) or from the video file name (data/samples/yt_<id>.mp4 = the whole YouTube video, offset 0). A video
that was never on YouTube gets no player; the replay runs on its own clock.

Secrets: SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY from the environment, else from the env file (--env, default
ML4V5_ENV_FILE or worker/.env). Nothing secret is printed. --to-dir writes job.json (job row + robots + stats +
events) and the three .json.gz files, which the replay viewer can read in local development.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS = ROOT / "data" / "analysis"
DEFAULT_ENV = Path(os.environ.get("ML4V5_ENV_FILE") or ROOT / ".env")
BUCKET = "analysis"
FILES = ("tracks", "stacks", "scouting")
KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
YT_FILE_RE = re.compile(r"(?:^|/)yt_([A-Za-z0-9_-]{11})(?:_t(\d+(?:\.\d+)?))?\.mp4$")
PRE_S = 30.0  # ml4v5.add cuts a livestream at [at - 30 s, at + 170 s]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def num(v):
    return None if v is None else (round(float(v), 3) if isinstance(v, (int, float)) else None)


def video_info(meta: dict, add: dict | None) -> dict:
    """{youtube_id, at_seconds, video_offset_s, source_url, video} for the player sync."""
    vid, at = None, None
    if add and add.get("video_id"):
        vid, at = add["video_id"], add.get("at")
    else:
        m = YT_FILE_RE.search(str(meta.get("video") or "").replace("\\", "/"))
        if m:
            vid, at = m.group(1), (float(m.group(2)) if m.group(2) else None)
    if not vid or not re.fullmatch(r"[A-Za-z0-9_-]{11}", vid):
        return {"youtube_id": None, "at_seconds": None, "video_offset_s": None, "source_url": None, "video": "local"}
    off = max(0.0, float(at) - PRE_S) if at is not None else 0.0
    return {"youtube_id": vid, "at_seconds": at, "video_offset_s": round(off, 3),
            "source_url": f"https://www.youtube.com/watch?v={vid}", "video": "youtube"}


def calib_rms(meta: dict):
    c = meta.get("calibration")
    if isinstance(c, dict):
        return num(c.get("rms_mm"))
    m = re.search(r"'rms_mm':\s*([0-9.]+)", str(c or ""))
    return float(m.group(1)) if m else None


def official_pair(off) -> tuple[int | None, int | None]:
    """The official RobotEvents score as (red, blue).

    RobotEvents and scouting.json write ``red_score``/``blue_score``; tracks.json `official` also has a ``red``
    key that is the list of red TEAMS, so reading only ``off["red"]`` would make both scores null whenever
    scouting.json is missing (the site would then compare its estimate with nothing at all).
    """
    if not isinstance(off, dict):
        return None, None

    def pick(*names):
        for n in names:
            v = off.get(n)
            if isinstance(v, int) and not isinstance(v, bool):
                return v
        return None

    return pick("red_score", "red"), pick("blue_score", "blue")


# The stack model was trained on broadcast views up to about 50 degrees below level. A camera far above the field
# looking more steeply down makes its reading unreliable (measured: at 60 degrees it missed most stacks; views of
# 45-50 degrees with 10 px pieces still read well). Such matches are flagged on the site until the model learns
# those views.
STEEP_TILT_DEG = 55.0


def stack_warning(d: Path) -> dict | None:
    """{"why": "overhead_camera", "tilt_deg", "piece_px"} when the stack reading is unreliable."""
    st = read_json(d / "stacks.json") or {}
    tilt = ((st.get("meta") or {}).get("toggle_camera") or {}).get("tilt_deg")
    heights = sorted(b[3] - b[1] for s in st.get("samples") or [] for g in (s.get("goals") or {}).values()
                     for b in g.get("boxes") or [])
    px = heights[len(heights) // 2] if heights else None
    why = "overhead_camera" if isinstance(tilt, (int, float)) and tilt > STEEP_TILT_DEG else None
    return {"why": why, "tilt_deg": round(float(tilt), 1) if isinstance(tilt, (int, float)) else None,
            "piece_px": round(float(px), 1) if px is not None else None} if why else None


def build(name: str, folder: Path | None = None, match_key: str | None = None) -> dict:
    """Everything the site needs for one analysed match: {job, robots, team_stats, events, files: {name: bytes}}."""
    d = folder or (ANALYSIS / name)
    tracks = read_json(d / "tracks.json")
    if not tracks:
        raise SystemExit(f"upload: {d} has no tracks.json (run the analysis first)")
    meta = tracks.get("meta", {})
    sc = read_json(d / "scouting.json") or {}
    add = read_json(d / "add.json")
    key = match_key or name
    if not KEY_RE.match(key):
        raise SystemExit(f"upload: {key!r} can't be a site address (letters, digits, _ and - only)")
    teams = list(sc.get("teams") or meta.get("teams") or [])
    if len(teams) != 4:
        raise SystemExit(f"upload: {name} needs 4 teams, has {teams}")
    off = sc.get("official") or (tracks.get("official") if isinstance(tracks.get("official"), dict) else None)
    o_red, o_blue = official_pair(off)
    est = sc.get("estimate") or {}
    v = video_info(meta, add)
    job = {
        "match_key": key, "analysis_name": name, "status": "done", "progress": None, "error": None,
        **{k: v[k] for k in ("youtube_id", "at_seconds", "video_offset_s", "source_url")},
        "event_name": sc.get("event") or (add or {}).get("event"), "event_sku": sc.get("event_sku") or (add or {}).get("event_sku"),
        "match_name": sc.get("match_name") or (off or {}).get("name") or (add or {}).get("match_name"),
        "red_teams": teams[:2], "blue_teams": teams[2:],
        "official_red": o_red if isinstance(o_red, int) else None, "official_blue": o_blue if isinstance(o_blue, int) else None,
        "estimate_red": est.get("red"), "estimate_blue": est.get("blue"),
        "summary": {"t_begin": meta.get("t_begin"), "t_end": meta.get("t_end"), "start": meta.get("start"),
                    "driver_start": meta.get("driver_start"), "calibration_rms_mm": calib_rms(meta),
                    "overhead_pct": num(meta.get("overhead_pct")), "video": v["video"],
                    "video_note": None if v["video"] == "youtube" else "This match's video was never on YouTube, so there is no player."},
        "finished_at": now_iso(), "updated_at": now_iso(),
    }
    if not sc:
        job["summary"]["scouting"] = "missing"
    warn = stack_warning(d)
    if warn:
        job["summary"]["stack_warning"] = warn
    names = meta.get("names") or {}
    seen = (meta.get("sanity") or {}).get("seen_pct") or []
    robots = []
    for i, t in enumerate(teams):
        a = "red" if i < 2 else "blue"
        n = names.get(a) or {}
        src = "confirmed" if (d / "names_confirmed.json").exists() else ("plates" if n.get("agree") else "guess")
        robots.append({"slot": i, "team_number": t, "alliance": a, "observed_pct": num(seen[i]) if i < len(seen) else None,
                       "names_source": src, "plate_agree": n.get("agree"), "plate_reads": n.get("reads")})
    stats = []
    for t, s in (sc.get("team_stats") or {}).items():
        p, tg, cy, te = s.get("points") or {}, s.get("toggles") or {}, s.get("cycles") or {}, s.get("territory") or {}
        stats.append({
            "team_number": t, "alliance": s.get("alliance") or (sc.get("alliance") or {}).get(t, "red"),
            "points_total": num(p.get("total")), "points_auto": num(p.get("auto")), "points_driver": num(p.get("driver")),
            "defend_n": (tg.get("defend") or {}).get("n"), "defend_success": (tg.get("defend") or {}).get("success"),
            "attack_n": (tg.get("attack") or {}).get("n"), "attack_success": (tg.get("attack") or {}).get("success"),
            "flips": tg.get("flips"), "midfield_at_end": (s.get("park") or {}).get("midfield_at_end"),
            "auto_distance_m": num((s.get("auto") or {}).get("distance_m")),
            "cycles_n": cy.get("n"), "cycle_median_s": num(cy.get("median_s")), "cycle_best_s": num(cy.get("best_s")),
            "territory_own": num(te.get("own")), "territory_mid": num(te.get("mid")), "territory_their": num(te.get("their")),
            "stats": s,
        })
    events = [{"type": e.get("type"), "t": num(e.get("t")), "team_number": e.get("team"), "x": num(e.get("x")),
               "y": num(e.get("y")), "goal": e.get("goal") or e.get("toggle"), "success": e.get("success"),
               "period": e.get("period"), "confidence": num(e.get("confidence"))}
              for e in (sc.get("events") or []) if e.get("type") and e.get("t") is not None]
    files = {}
    for f in FILES:
        p = d / f"{f}.json"
        if p.exists():
            files[f] = gzip.compress(p.read_bytes(), compresslevel=9, mtime=0)
    return {"job": job, "robots": robots, "team_stats": stats, "events": events, "files": files}


# ---- writers -------------------------------------------------------------------------------------------------

def to_dir(bundles: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for b in bundles:
        k = b["job"]["match_key"]
        md = out / k
        md.mkdir(exist_ok=True)
        job = {**b["job"], "files": {f: f"{k}/{f}.json.gz" for f in b["files"]}, "created_at": b["job"]["finished_at"],
               "started_at": None, "heartbeat_at": None, "submitted_by_name": None, "worker": None}
        (md / "job.json").write_text(json.dumps({"job": job, "robots": b["robots"], "team_stats": b["team_stats"],
                                                 "events": b["events"]}, indent=1), encoding="utf-8")
        for f, data in b["files"].items():
            (md / f"{f}.json.gz").write_bytes(data)
        print(f"wrote {md} ({sum(len(x) for x in b['files'].values()) // 1024} KB gz)")


def load_env(path: Path) -> dict:
    env = {k: os.environ[k] for k in ("SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY") if os.environ.get(k)}
    if len(env) < 2 and path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"\s*(SUPABASE_URL|SUPABASE_SERVICE_ROLE_KEY)\s*=\s*(.*)$", line)
            if m and m.group(1) not in env:
                env[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    if len(env) < 2:
        raise SystemExit(f"upload: SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY not set (env or {path})")
    return env


def client(env_path: Path = DEFAULT_ENV):
    try:
        from supabase import create_client
    except ImportError:
        raise SystemExit(
            "upload: publishing to a database needs the optional dependency (pip install 'ml4v5[publish]', "
            "or uv sync --extra publish). To write the files to a folder instead, use --to-dir <folder>."
        )
    env = load_env(env_path)
    return create_client(env["SUPABASE_URL"].strip(), env["SUPABASE_SERVICE_ROLE_KEY"].strip())


class MigrationMissing(SystemExit):
    pass


def check_ready(db) -> None:
    try:
        db.table("analysis_jobs").select("id").limit(1).execute()
    except Exception as e:  # postgrest APIError: PGRST205 = table missing
        raise MigrationMissing("upload: the match tables are missing; create them from the database "
                               "schema first") from e


def storage_path(key: str, f: str, data: bytes) -> str:
    """<match>/<file>.<content hash>.json.gz: a new name whenever the content changes, because the storage CDN
    keeps serving an overwritten object for up to an hour (even with cache-control 0), so a re-upload to the same
    name (a confirmation, a re-score) would show the old replay."""
    return f"{key}/{f}.{hashlib.sha256(data).hexdigest()[:12]}.json.gz"


class LostJob(RuntimeError):
    """The job row is no longer this worker's (requeued after a stale heartbeat, taken by another worker)."""


def _children(db, b: dict, jid: str) -> None:
    for table, rows in (("analysis_robots", b["robots"]), ("analysis_team_stats", b["team_stats"]), ("analysis_events", b["events"])):
        db.table(table).delete().eq("job_id", jid).execute()
        if rows:
            for i in range(0, len(rows), 500):
                db.table(table).insert([{**r, "job_id": jid} for r in rows[i:i + 500]]).execute()


def _mine(q, worker: str | None):
    """Restrict a job-row update to this worker's running claim."""
    return q.eq("worker", worker).eq("status", "running") if worker else q


def send(db, b: dict, job_id: str | None = None, *, worker: str | None = None,
         republish: bool = False) -> str:
    """Writes one match. With job_id the existing job row (queued by the site) is completed; else upsert by key.

    Order matters: files, then the row (still running), then the child tables, and "done" only at the very end.
    Marking the row done first would let a failure halfway leave a job the site shows as finished with half its
    stats.

    worker: the claiming worker's id; every row update is then conditional on the row still being this worker's
    running job, and LostJob is raised when it is not (a requeued job's first worker must not publish over the
    second run).
    republish: the row is already "done" (a confirmation re-publishes it): files, then the child tables, then the
    row with the new file paths, which stays "done" throughout. Flipping it to "running" would show a finished
    match as running, let a stale-heartbeat requeue re-run it, and let a failure mark a good match "failed";
    a failure raises and leaves the row as it was.
    """
    k = b["job"]["match_key"]
    paths = {}
    for f, data in b["files"].items():
        p = storage_path(k, f, data)
        db.storage.from_(BUCKET).upload(p, data, {"content-type": "application/gzip", "upsert": "true"})
        paths[f] = p
    if republish:
        if not job_id:
            raise ValueError("republish needs the job id")
        _children(db, b, job_id)
        row = {**b["job"], "files": paths, "status": "done", "progress": None, "error": None,
               "updated_at": now_iso()}
        row.pop("match_key")
        db.table("analysis_jobs").update(row).eq("id", job_id).execute()
        _remove_old_files(db, k, paths)
        return job_id
    row = {**b["job"], "files": paths, "status": "running", "finished_at": None,
           "heartbeat_at": now_iso()}
    if job_id:
        row.pop("match_key")  # keep the address the site gave the job
        r = _mine(db.table("analysis_jobs").update(row).eq("id", job_id), worker).execute()
        if worker and not r.data:
            raise LostJob("the job was requeued or taken by another worker; not publishing")
        jid = job_id
    else:
        r = db.table("analysis_jobs").upsert(row, on_conflict="match_key").execute()
        jid = r.data[0]["id"]
    try:
        _children(db, b, jid)
    except Exception as e:
        # Say so on the row: "failed", with the reason, rather than a done job that is missing its tables.
        try:
            _mine(db.table("analysis_jobs").update({"status": "failed", "updated_at": now_iso(),
                                                    "error": f"upload: publishing failed: {type(e).__name__}: {e}"[:2000]}
                                                   ).eq("id", jid), worker).execute()
        except Exception:
            pass
        raise
    r = _mine(db.table("analysis_jobs").update({"status": "done", "finished_at": b["job"].get("finished_at") or now_iso(),
                                                "updated_at": now_iso(), "error": None, "progress": None}).eq("id", jid),
              worker).execute()
    if worker and not r.data:
        raise LostJob("the job was requeued or taken by another worker while publishing")
    _remove_old_files(db, k, paths)
    return jid


def _remove_old_files(db, k: str, paths: dict) -> None:
    try:  # the files of earlier uploads of this match, now that the row points at the new ones
        keep = {q.rsplit("/", 1)[1] for q in paths.values()}
        old = [f"{k}/{o['name']}" for o in (db.storage.from_(BUCKET).list(k) or []) if o.get("name") not in keep]
        if old:
            db.storage.from_(BUCKET).remove(old)
    except Exception as e:
        print("upload: old files not removed:", type(e).__name__, flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("matches", nargs="*", help="analysis names in data/analysis")
    ap.add_argument("--to-dir", type=Path, help="write the rows and files to this folder instead of the database")
    ap.add_argument("--job-id", help="complete this analysis_jobs row (the worker); one match only")
    ap.add_argument("--key", help="site address for the match (default: the analysis name); one match only")
    ap.add_argument("--env", type=Path, default=DEFAULT_ENV)
    a = ap.parse_args(argv)
    if (a.job_id or a.key) and len(a.matches) != 1:
        ap.error("--job-id / --key take exactly one match")
    if not a.matches:
        ap.error("name at least one match")
    bundles = [build(m, match_key=a.key) for m in a.matches]
    if a.to_dir:
        to_dir(bundles, a.to_dir)
        return
    db = client(a.env)
    check_ready(db)
    for b in bundles:
        jid = send(db, b, a.job_id)
        print(f"uploaded {b['job']['analysis_name']} -> /m/{b['job']['match_key']} (job {jid[:8]}, "
              f"{len(b['team_stats'])} teams, {len(b['events'])} events, {sum(len(x) for x in b['files'].values()) // 1024} KB gz)")


if __name__ == "__main__":
    sys.exit(main())
