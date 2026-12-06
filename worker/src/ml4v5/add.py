"""Plan a match from a YouTube link, and run its stages. Runs inside the cloud analysis (scripts/cloud.py);
`python -m ml4v5.analyse` is the command that starts it.

  plan:   python -m ml4v5.add <YouTube link> --yes [--at 1:23:45] [--name <m>] [--teams R1,R2,B1,B2]
              [--match "Qualifier #<n>"] [--start S --driver-start S]
  stage:  python -m ml4v5.add --name <m> --step analyze|robotevents|stacks|scouting
  report: python -m ml4v5.add --name <m> --report

1. Video: yt-dlp. A single-match upload (<= 10 min) is taken whole; a livestream / multi-match video needs
   --at <match timestamp> (h:mm:ss, m:ss or s; a little before the 3-2-1 is fine): only
   [at - 30 s, at + 240 s] is downloaded (download_ranges + force_keyframes_at_cuts). Normalised to
   720p / 30 fps / no audio -> data/samples/yt_<id>.mp4 (livestream: yt_<id>_t<at s>.mp4) + .title.txt/.desc.txt.
2. Season: Override only. A title/description naming Push Back, or teams that only played each other
   in Push Back, is rejected.
3. Teams: team numbers (1234A) from the title, then the description, then the score overlay (OCR); matched
   to a RobotEvents match (ml4v5.robotevents), which gives red/blue, the event, match name and the official
   score. A match name in the title (Qual 62, QF #2-1, SF 1-1, Final #1-1, R16 #3-1) picks between rematches.
4. Auto + driver start: the overlay clock read with PaddleOCR (scripts/clock_ocr.py -> ml4v5.clock.find_starts).
   Not confident: the plan stops with a message; pass --start/--driver-start.
5. Stages: analyze (VEX_OVERHEAD_MIN, default 0.65, also written to settings.json) -> robotevents
   (official.json) -> tracking (SAM 2, then ml4v5.tracking) -> stacks (broadcast panels, then the stack reader)
   -> scouting. Every decision is kept in data/analysis/<m>/add.json.
6. The plan's last stdout line is `PLANNED <name> <next stage>` (the next stage is where an earlier run of the
   same match stopped, or "done"). Any failure exits non-zero with an `add: ...` message on stderr.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from .clock import find_starts
from .ingest import normalize, parse_timestamp, probe
from .media import ffmpeg
from .jsonio import safe_name, write_json
from .config import OCR_PYTHON

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "data" / "samples"
ANALYSIS = ROOT / "data" / "analysis"
OCR_PY = OCR_PYTHON
SINGLE_MAX_S = 600          # longer than this without --at = a livestream / several matches
MULTI_MIN_S = 200           # a video longer than this may hold several matches: the overlay is scanned for match names
MULTI_MAX_S = 1200          # longer than this (livestreams) needs --at: scanning costs ~1 s of CPU per video second
SCAN_EVERY_S = 2.0
MIN_RUN_S = 30             # shorter name runs are bracket / intro graphics, not a match
MATCH_LEN_S = 150           # auto 15 + pause + driver 105 + margin: the clip is cut so the whole match fits
PRE_S, POST_S = 30.0, 240.0  # livestream cut around --at: auto 15 + pause (up to ~90 s) + driver 105 + margin
STEPS = ("analyze", "robotevents", "tracking", "stacks", "scouting")
ROUNDS = {2: "Qualifier", 3: "QF", 4: "SF", 5: "Final", 6: "R16"}
ROUND_CODE = {2: "q", 3: "qf", 4: "sf", 5: "f", 6: "r16"}

# ---------------------------------------------------------------- parsing (no network)

_ID = re.compile(r"(?:v=|youtu\.be/|/live/|/shorts/|/embed/)([\w-]{11})")
# V5RC team numbers: 1-5 digits + a letter (1069A, 11A, 98601Y). Bare numbers are years/scores, not teams.
TEAM = re.compile(r"(?<![\w#@/:.-])(\d{1,5}[A-Z])(?![\w-])")


def video_id(link: str) -> str:
    link = link.strip()
    if re.fullmatch(r"[\w-]{11}", link):
        return link
    m = _ID.search(link)
    if not m:
        raise ValueError(f"not a YouTube video link: {link!r}")
    return m.group(1)


def sample_name(vid: str, at: float | None = None) -> str:
    """Same naming as the existing samples (yt_<id>, a leading '-' dropped); livestream cuts get _t<seconds>."""
    return "yt_" + vid.lstrip("-") + (f"_t{int(at)}" if at is not None else "")


def parse_teams(text: str) -> list[str]:
    """Team numbers in order of appearance, unique."""
    out = []
    for t in TEAM.findall(text or ""):
        if t not in out:
            out.append(t)
    return out


def title_sides(title: str) -> tuple[list[str], list[str]] | None:
    """'A & B vs C & D' -> ([A, B], [C, D]) (colours unknown: titles list either alliance first)."""
    parts = re.split(r"\s+vs\.?\s+", title or "", maxsplit=1, flags=re.I)
    if len(parts) != 2:
        return None
    # the segment around 'vs' only: stop at the separators titles use between fields
    left = re.split(r"[|(\[]", parts[0])[-1]
    right = re.split(r"[|)\]]", parts[1])[0]
    a, b = parse_teams(left), parse_teams(right)
    return (a, b) if a and b else None


def desc_alliances(desc: str) -> dict[str, list[str]]:
    """'Red Alliance:' / 'Blue Alliance:' sections of a description -> {'red': [...], 'blue': [...]}."""
    out, cur = {}, None
    for line in (desc or "").splitlines():
        m = re.match(r"\s*(red|blue)\s+alliance\b", line, re.I)
        if m:
            cur = m.group(1).lower()
            out.setdefault(cur, [])
            line = line[m.end():]
        elif not line.strip():
            continue
        if cur:
            for t in parse_teams(line):
                if t not in out[cur]:
                    out[cur].append(t)
    return {k: v for k, v in out.items() if v}


_REF = [  # (round, regex); abbreviations need a number, words don't ("Semifinals | ...")
    (6, r"\b(?:r16|round\s+of\s+16)\s*#?\s*(\d+)(?:\s*-\s*(\d+))?"),
    (3, r"\b(?:quarter\s*-?\s*finals?|qf)\s*#?\s*(\d+)?(?:\s*-\s*(\d+))?"),
    (4, r"\b(?:semi\s*-?\s*finals?|sf)\s*#?\s*(\d+)?(?:\s*-\s*(\d+))?"),
    (5, r"\b(?:finals?|f(?=\s*#?\s*\d))\s*#?\s*(\d+)?(?:\s*-\s*(\d+))?"),
    (2, r"\b(?:qual(?:ifier|ification)?s?(?:\s+match)?|q)\s*#?\s*(\d{1,3})\b"),
]


def parse_match_ref(text: str) -> dict | None:
    """'Qual 62' -> {round 2, matchnum 62}; 'QF #2-1' -> {round 3, instance 2, matchnum 1};
    'Semifinals' -> {round 4}; 'Final #1-1' -> {round 5, instance 1, matchnum 1}. 'Qualifier 2026' -> None."""
    s = text or ""
    if re.search(r"\b(full\s+finals|final\s+four|finals\s+matches|semifinals\s*&\s*finals)\b", s, re.I):
        s = re.sub(r"\b(full\s+finals|final\s+four|finals\s+matches|semifinals\s*&\s*finals)\b", " ", s, flags=re.I)
    best = None
    for rnd, pat in _REF:
        m = re.search(pat, s, re.I)
        if not m:
            continue
        if rnd == 2:
            ref = {"round": 2, "instance": 1, "matchnum": int(m.group(1))}
        else:
            a, b = m.group(1), m.group(2)
            ref = {"round": rnd, "instance": int(a) if a else None, "matchnum": int(b) if b else None}
        if best is None or m.start() < best[0]:
            best = (m.start(), ref)
    ref = best[1] if best else None
    # V5 finals are one series: the overlay's "F 2" is RobotEvents' "Final #1-2", so a lone finals number is the match
    if ref and ref["round"] == 5 and ref["instance"] is not None and ref["matchnum"] is None:
        ref = {**ref, "instance": 1, "matchnum": ref["instance"]}
    return ref


def ref_label(ref: dict) -> str:
    """{round 2, matchnum 4} -> 'Q4'; {round 4, instance 1, matchnum 1} -> 'SF 1-1'."""
    if ref["round"] == 2:
        return f"Q{ref['matchnum']}"
    head = {3: "QF", 4: "SF", 5: "F", 6: "R16"}.get(ref["round"], f"R{ref['round']}")
    i, n = ref.get("instance"), ref.get("matchnum")
    return head + (f" {i}" if i is not None else "") + (f"-{n}" if i is not None and n is not None else "")


def same_match(hint: dict, seen: dict) -> bool:
    """Does an overlay reference fit the typed one? Parts the person left out ('SF 1') match anything."""
    if hint["round"] != seen["round"]:
        return False
    return all(hint.get(k) is None or seen.get(k) is None or hint[k] == seen[k] for k in ("instance", "matchnum"))


def overlay_matches(text_times: list) -> list[dict]:
    """Runs of the same match name on the score overlay: [{label, ref, t0, t1, n}] in time order.
    A name read again within 30 s continues the run (the overlay flickers, OCR misses frames)."""
    runs: list[dict] = []
    for t, txt in sorted(text_times, key=lambda x: x[0]):
        if len(txt) > 24:                      # titles / lower thirds, not the match label
            continue
        ref = parse_match_ref(txt)
        if not ref or (ref["round"] == 2 and not ref.get("matchnum")) or (ref["round"] != 2 and ref.get("instance") is None):
            continue
        label = ref_label(ref)
        last = next((r for r in reversed(runs) if r["label"] == label), None)
        if last and t - last["t1"] <= 30:
            last["t1"], last["n"] = t, last["n"] + 1
        else:
            runs.append({"label": label, "ref": ref, "t0": t, "t1": t, "n": 1})
    # a real match keeps its name on screen for ~2.5 min; bracket graphics between matches flash "SF 1" for seconds
    return [r for r in runs if r["n"] >= 2 and r["t1"] - r["t0"] >= MIN_RUN_S]


def pick_run(runs: list[dict], hint: dict) -> dict | None:
    """The run of the typed match; a match replayed later in the video = the last one."""
    fits = [r for r in runs if same_match(hint, r["ref"])]
    return max(fits, key=lambda r: r["t0"]) if fits else None


def clip_start(run: dict) -> float:
    """The --at for a run: its start, but late enough that the whole match fits when the name shows long before."""
    return max(run["t0"], run["t1"] - MATCH_LEN_S)


def scan_overlay(vid: str, info: dict) -> list[dict]:
    """Downloads the whole video, reads the overlay every SCAN_EVERY_S s and returns its match-name runs."""
    whole = download(vid, None, info)
    out = SAMPLES / f"{whole.stem}.scan.json"
    if not OCR_PY.exists():
        raise SystemExit(f"add: no OCR interpreter ({OCR_PY}): the match can't be found on the overlay; pass --at instead")
    if not out.exists() or out.stat().st_mtime < whole.stat().st_mtime:
        print(f"scanning the score overlay for match names every {SCAN_EVERY_S:.0f} s (about as long as the video)",
              flush=True)
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
        subprocess.run([str(OCR_PY), str(ROOT / "scripts" / "clock_ocr.py"), str(whole), "--out", str(out), "--scan-only",
                        "--locate-every", str(SCAN_EVERY_S)], check=True, cwd=str(ROOT), env=env, stderr=subprocess.DEVNULL)
    runs = overlay_matches(json.loads(out.read_text(encoding="utf-8")).get("text_times", []))
    print("overlay matches: " + (", ".join(f"{r['label']} at {r['t0']:.0f}-{r['t1']:.0f} s" for r in runs) or "none read"), flush=True)
    return runs


def ref_fits(ref: dict | None, m: dict) -> bool:
    """Does a RobotEvents match ({round, instance, matchnum}) fit the title's reference?"""
    if not ref:
        return True
    if m.get("round") != ref["round"]:
        return False
    if ref["round"] == 2:
        return m.get("matchnum") == ref["matchnum"]
    i, n = ref.get("instance"), ref.get("matchnum")
    if i is not None and n is not None:
        return (m.get("instance"), m.get("matchnum")) == (i, n)
    if i is not None:       # one number: 'SF 2' = bracket 2; 'Final 2' = final match 2
        return m.get("instance") == i or (ref["round"] == 5 and m.get("matchnum") == i)
    return True


def match_label(m: dict) -> str:
    """RobotEvents-style name from {round, instance, matchnum}."""
    if m["round"] == 2:
        return f"Qualifier #{m['matchnum']}"
    return f"{ROUNDS.get(m['round'], 'Match')} #{m.get('instance')}-{m.get('matchnum')}"


_STOP = {"vex", "v5", "v5rc", "vrc", "robotics", "robot", "competition", "signature", "sig", "event", "high", "school",
         "middle", "hs", "ms", "the", "at", "and", "presented", "by", "blended", "override", "challenge", "tournament",
         "invitational", "classic", "qualifier", "championship", "day", "a", "an", "in", "for", "season"}


def event_short(event: str) -> str:
    """'<Host> Signature at the Grand Arena: VEX V5 ...' -> 'ga';
    'North Valley Signature Event: ...' -> 'nv'; 'Lakeside: Override ...' -> 'lakeside'."""
    name = (event or "event").split(":")[0]
    if re.search(r"\bat\b", name, re.I):
        name = re.split(r"\bat\b", name, flags=re.I)[-1]
    words = [w for w in re.findall(r"[A-Za-z]+", name) if w.lower() not in _STOP]
    if not words:
        return "event"
    if len(words) == 1 or all(w.lower() == "of" for w in words[1:]):
        return words[0].lower()[:10]
    return "".join(w[0] for w in words).lower()[:5]


def match_code(m: dict) -> str:
    """{round 2, matchnum 62} -> 'q62'; {round 5, instance 1, matchnum 1} -> 'f11'."""
    if m["round"] == 2:
        return f"q{m['matchnum']}"
    return f"{ROUND_CODE.get(m['round'], 'm')}{m.get('instance') or ''}{m.get('matchnum') or ''}"


def default_name(event: str | None, m: dict | None, vid: str) -> str:
    if not m:
        return "yt_" + vid.lstrip("-").lower().replace("-", "_")
    return f"{event_short(event or '')}_{match_code(m)}"


def is_push_back(text: str) -> bool:
    return bool(re.search(r"push\s*-?\s*back", text or "", re.I))


# ---------------------------------------------------------------- RobotEvents

class Ambiguous(LookupError):
    def __init__(self, msg, cands):
        super().__init__(msg)
        self.cands = cands


def _season_id(word: str) -> int | None:
    from . import robotevents as rv
    return next((s["id"] for s in rv.get("/seasons", {"program[]": 1}) if word in s["name"].lower()), None)


def _summary(m: dict) -> dict:
    al = {a["color"]: a for a in m["alliances"]}
    return {"event": m["event"]["name"], "event_id": m["event"]["id"], "event_sku": m["event"].get("code"),
            "id": m.get("id"), "name": m["name"], "round": m.get("round"), "instance": m.get("instance"), "matchnum": m.get("matchnum"),
            "red": [t["team"]["name"] for t in al["red"]["teams"]], "blue": [t["team"]["name"] for t in al["blue"]["teams"]],
            "red_score": al["red"].get("score"), "blue_score": al["blue"].get("score"), "scored": m.get("scored")}


def pick_match(matches: list[dict], teams: list[str], ref: dict | None, hint: str = "") -> list[dict]:
    """RobotEvents match dicts holding all `teams`, narrowed by the title's match reference, then by event
    words of the title when rematches remain. Pure (no network)."""
    want = {t.upper() for t in teams}
    c = [m for m in matches if want <= {t["team"]["name"].upper() for a in m["alliances"] for t in a["teams"]}]
    if ref:
        # A reference typed or in the title that fits none of the matches means "no official score", even with all
        # four teams known: the same four teams in another round (a QF vs its SF rematch, Q7 vs Q62) must not be
        # accepted, or its score would drive the reconciliation.
        c = [m for m in c if ref_fits(ref, m)]
    if len(c) > 1 and hint:
        words = {w for w in re.findall(r"[a-z]{4,}", hint.lower()) if w not in _STOP}
        scored = [(len(words & set(re.findall(r"[a-z]{4,}", m["event"]["name"].lower()))), m) for m in c]
        top = max(s for s, _ in scored)
        if top:
            c = [m for s, m in scored if s == top]
    seen, out = set(), []
    for m in c:                         # a team's match list can repeat a match (several divisions)
        if m["id"] not in seen:
            seen.add(m["id"])
            out.append(m)
    return out


def lookup(teams: list[str], ref: dict | None, hint: str) -> dict | None:
    """-> _summary of the one Override match, None if none; raises Ambiguous / a Push Back SystemExit."""
    from . import robotevents as rv
    if not teams:
        return None
    season = rv.override_season()
    for t in teams[:3]:
        try:
            tid = rv.team_id(t)
        except LookupError:
            continue
        c = pick_match(rv.get(f"/teams/{tid}/matches", {"season[]": season}), teams, ref, hint)
        if len(c) == 1:
            return _summary(c[0])
        if len(c) > 1:
            raise Ambiguous(f"{len(c)} Override matches fit {teams} {ref or ''}", [_summary(m) for m in c])
        pb = _season_id("push back")
        if pb and len(teams) >= 2 and pick_match(rv.get(f"/teams/{tid}/matches", {"season[]": pb}), teams, ref, hint):
            raise SystemExit(f"add: {' '.join(teams)} played this match in Push Back (2025-26), not Override - "
                             "only Override 2026-27 matches can be added")
        return None
    return None


# ---------------------------------------------------------------- console

def ask(a, question: str, hint: str) -> str:
    if a.yes or not sys.stdin.isatty():
        raise SystemExit(f"add: {question} - can't ask (--yes or no console). {hint}")
    return input(question + " ").strip()


def ask_seconds(a, what: str, flag: str) -> float:
    v = ask(a, f"{what} (seconds into the clip, or m:ss)?", f"Pass {flag}.")
    return parse_timestamp(v)


# ---------------------------------------------------------------- download + clock

# YouTube asks some cloud addresses to "confirm you're not a bot". Other player clients usually still work from the
# same address, so a refusal is retried with them; the last resort is the user's computer (ml4v5.fetch).
YT_CLIENTS = (None, "tv_embedded", "mweb")


def _yt(opts: dict, fn):
    import yt_dlp
    from yt_dlp.utils import DownloadError
    last = None
    for client in YT_CLIENTS:
        o = dict(opts)
        if client:
            o["extractor_args"] = {"youtube": {"player_client": [client]}}
        try:
            with yt_dlp.YoutubeDL(o) as y:
                return fn(y)
        except DownloadError as e:
            last = e
            if "not a bot" not in str(e) and "reload" not in str(e):
                raise
            print(f"video: YouTube refused this request{f' ({client})' if client else ''}; trying another way",
                  flush=True)
    raise last


INFO_KEYS = ("title", "description", "duration", "is_live", "was_live")


def info_of(vid: str) -> dict:
    """The video's title, description and length. Kept next to the clip, so running the same match again (a retry,
    or a run that stopped) does not ask YouTube a second time."""
    cache = SAMPLES / f"yt_{vid}.info.json"
    try:
        return json.loads(cache.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    info = _yt({"quiet": True, "no_warnings": True, "skip_download": True},
               lambda y: y.extract_info(f"https://www.youtube.com/watch?v={vid}", download=False))
    keep = {k: info.get(k) for k in INFO_KEYS}
    SAMPLES.mkdir(parents=True, exist_ok=True)
    write_json(cache, keep, compact=False)
    return keep


def download(vid: str, at: float | None, info: dict, end: float | None = None) -> Path:
    """The whole video, or [at - PRE_S, at + POST_S] (a livestream), or [at - PRE_S, end] (one match of several)."""
    name = sample_name(vid, at)
    SAMPLES.mkdir(parents=True, exist_ok=True)
    clip, raw = SAMPLES / f"{name}.mp4", SAMPLES / f"{name}.raw.mp4"
    (SAMPLES / f"{name}.title.txt").write_text(info.get("title") or "", encoding="utf-8")
    (SAMPLES / f"{name}.desc.txt").write_text(info.get("description") or "", encoding="utf-8")
    if clip.exists():
        print(f"video: {clip.relative_to(ROOT)} already there", flush=True)
        return clip
    t0 = time.perf_counter()
    t_from, t_to = max(0.0, at - PRE_S) if at is not None else 0.0, end if end is not None else (at or 0.0) + POST_S
    whole = SAMPLES / f"{sample_name(vid)}.mp4"
    sent = [p for p in SAMPLES.glob(f"{name}.raw.*") if p.suffix not in (".part", ".ytdl")]
    if sent:                                             # downloaded on the user's computer (ml4v5.fetch) and uploaded
        raw = sent[0]
        print(f"video: using the copy uploaded from the user's computer ({raw.name})", flush=True)
    elif at is not None and whole.exists():              # one match of a video that is already here whole
        raw = SAMPLES / f"{name}.raw.mp4"
        subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-ss", f"{t_from:.3f}", "-i", str(whole),
                        "-t", f"{t_to - t_from:.3f}", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
                        str(raw)], check=True)
        print(f"video: cut {t_from:.0f}-{t_to:.0f} s from {whole.name}", flush=True)
    else:
        opts = {"format": "bv*[height<=720][ext=mp4]/bv*[height<=720]/b[height<=720]/b", "outtmpl": str(raw),
                "quiet": True, "no_warnings": True, "noprogress": True, "overwrites": True}
        if at is not None:
            from yt_dlp.utils import download_range_func
            opts.update({"download_ranges": download_range_func(None, [(t_from, t_to)]), "force_keyframes_at_cuts": True})
        _yt(opts, lambda y: y.download([f"https://www.youtube.com/watch?v={vid}"]))
        if not raw.exists():                             # yt-dlp may pick another container
            alt = sorted(SAMPLES.glob(f"{name}.raw.*"))
            if not alt:
                raise SystemExit(f"add: yt-dlp gave no file for {vid}")
            raw = alt[0]
    normalize(raw, clip)
    raw.unlink(missing_ok=True)
    w, h, fps = probe(clip)
    print(f"video: {clip} {w}x{h} {fps:.0f} fps ({time.perf_counter() - t0:.0f} s) -> saved in data/samples", flush=True)
    return clip


def read_clock(clip: Path, out: Path) -> dict:
    if not OCR_PY.exists():
        print(f"clock: no OCR interpreter ({OCR_PY}) - start times must be given", flush=True)
        return {"reads": [], "texts": {}, "region": None}
    if not out.exists() or out.stat().st_mtime < clip.stat().st_mtime:
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
        subprocess.run([str(OCR_PY), str(ROOT / "scripts" / "clock_ocr.py"), str(clip), "--out", str(out)],
                       check=True, cwd=str(ROOT), env=env, stderr=subprocess.DEVNULL)
    return json.loads(out.read_text(encoding="utf-8"))


def overlay_teams(texts: dict) -> list[str]:
    """Team numbers the overlay showed in at least 2 located frames (most frequent first)."""
    c = {}
    for txt, n in texts.items():
        for t in parse_teams(txt.upper().replace("O", "0") if re.search(r"\d", txt) else txt):
            c[t] = c.get(t, 0) + n
    return [t for t, n in sorted(c.items(), key=lambda kv: -kv[1]) if n >= 2][:8]


# ---------------------------------------------------------------- chain

def run(cmd: list[str], env: dict | None = None) -> None:
    print("$", " ".join(cmd[2:] if cmd[:2] == [sys.executable, "-m"] else cmd), flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True, cwd=str(ROOT), env={**os.environ, "PYTHONIOENCODING": "utf-8", **(env or {})})
    print(f"  ({time.perf_counter() - t0:.0f} s)", flush=True)


def tracking_mode(d: Path) -> str | None:
    """meta.tracking.mode of the folder's tracks.json (None: no file, unreadable, or no tracking yet)."""
    try:
        meta = json.loads((d / "tracks.json").read_text(encoding="utf-8")).get("meta") or {}
    except (OSError, ValueError):
        return None
    return str((meta.get("tracking") or {}).get("mode") or "") or None


def first_missing_step(d: Path, plan: dict) -> str:
    """The first chain step with no output in this folder: where a retry has to start.

    analyze writes dets.json.gz, then tracks.json, then (its YOLO-tracker pass, retrack) tracks.json + states.json
    with meta.tracking.mode "two-way": all three must be there, or analyze did not finish. Tracking is finished
    only when tracks.json says SAM 2 made it (mode "sam2-pure..."; ml4v5.tracking writes states.json before
    tracks.json). states.json alone is NOT a signal: analyze writes it too, so trusting it would let a retry after
    a failed tracking step skip SAM 2 and the plate names and publish the seed tracks.
    """
    if not all((d / f).exists() for f in ("dets.json.gz", "tracks.json", "states.json")) or tracking_mode(d) is None:
        return "analyze"
    if plan.get("official") and not (d / "official.json").exists():
        return "robotevents"
    if not str(tracking_mode(d)).startswith("sam2-pure"):
        return "tracking"
    if not (d / "stacks.json").exists():
        return "stacks"
    if not (d / "scouting.json").exists():
        return "scouting"
    return "done"


def step(plan: dict, name: str) -> None:
    """One stage of the match, in this container (tracking is the SAM 2 stage plus ml4v5.tracking)."""
    m, d = plan["name"], ANALYSIS / plan["name"]
    om = str(plan.get("overhead_min", 0.65))
    if name == "analyze":
        run([sys.executable, "-m", "ml4v5.analyze", str(ROOT / plan["video"]), "--name", m, "--teams", ",".join(plan["teams"]),
             "--start", str(plan["start"]), "--driver-start", str(plan["driver_start"])], {"VEX_OVERHEAD_MIN": om})
        write_json(d / "settings.json", {"overhead_min": plan.get("overhead_min", 0.65)})
    elif name == "robotevents":
        if plan.get("official"):
            # The match prepare() picked (exact event, round and scores), not a second lookup by name, which
            # could pick another match ('Qualifier #6' also fits '#62') or fail on the network.
            off = refresh_official(plan["official"], plan["teams"])
            write_json(d / "official.json", off, compact=False)
            print(f"robotevents: {off['name']} | red {off.get('red_score')} - blue {off.get('blue_score')} -> official.json",
                  flush=True)
        else:
            print("robotevents: no RobotEvents match - no official score to compare with", flush=True)
    elif name == "stacks":
        if OCR_PY.exists():   # the broadcast's BONUS / AWP panels (ml4v5.overlay); stacks uses them when found
            try:
                run([sys.executable, "-m", "ml4v5.overlay", m])
            except subprocess.CalledProcessError as e:
                print(f"overlay: not read ({e}); the auto bonus stays estimated", flush=True)
        run([sys.executable, "-m", "ml4v5.stacks", m])
    elif name == "scouting":
        run([sys.executable, "-m", "ml4v5.scouting", m])
    else:
        raise SystemExit(f"add: unknown stage {name}")


def refresh_official(off: dict, teams: list[str]) -> dict:
    """The stored match, with its scores re-read from RobotEvents by match id when possible (a match added
    right after it was played may have had no score yet). Any failure keeps the stored copy."""
    if not off.get("id"):
        return off
    try:
        from . import robotevents as rv
        tid = rv.team_id(teams[0])
        for m in rv.get(f"/teams/{tid}/matches", {"season[]": rv.override_season()}):
            if m.get("id") == off["id"]:
                return _summary(m)
    except Exception as e:  # network, token, RobotEvents down: the stored copy is the same match
        print(f"robotevents: scores not refreshed ({type(e).__name__}); using the stored match", flush=True)
    return off


def report(plan: dict) -> None:
    d = ANALYSIS / plan["name"]
    print("\n== added", plan["name"], "==")
    off = plan.get("official")
    print(f"  {plan.get('event') or '(event unknown)'} | {plan.get('match_name') or '?'}")
    print(f"  red {plan['teams'][0]} {plan['teams'][1]}  vs  blue {plan['teams'][2]} {plan['teams'][3]}")
    print(f"  auto start {plan['start']} s, driver start {plan['driver_start']} s ({plan['start_source']})")
    tj = d / "tracks.json"
    if tj.exists():
        meta = json.loads(tj.read_text())["meta"]
        print(f"  overhead {meta.get('overhead_pct')}%, tracking {meta.get('tracking', {}).get('mode', 'seed only')}")
        for a, n in (meta.get("names") or {}).items():
            print(f"  names {a}: {n.get('reads', 0)} plate reads, agree {n.get('agree')} / disagree {n.get('disagree')}"
                  f" -> {'confirmed by plates' if n.get('confirmed') else 'unconfirmed: confirm them with ml4v5.confirm or on the site'}")
        s = meta.get("sanity") or {}
        if s:
            print(f"  sanity: {json.dumps(s)[:200]}")
    sj = d / "stacks.json"
    if sj.exists():
        sc = json.loads(sj.read_text())["score"]
        f = sc["final"]["total"]
        print(f"  score estimate {f['red']}-{f['blue']}" + (f" vs official {off['red_score']}-{off['blue_score']}" if off else " (no official score)"))


# ---------------------------------------------------------------- main

def same_video(prev: dict, vid: str, at: float | None) -> bool:
    """Is a stored add.json the same video (and, for a livestream cut, the same match time) as this request?"""
    if prev.get("video_id") and prev["video_id"] != vid:
        return False
    pa = prev.get("at")
    if (pa is None) != (at is None):
        return False
    return pa is None or abs(float(pa) - float(at)) <= MATCH_LEN_S


def resume_name(name: str, vid: str, at: float | None, explicit: bool = False, base: Path | None = None) -> str:
    """The folder for this request: `name`, unless it already holds ANOTHER video (or another match time of the
    same livestream), then `name_<video id>[_t<at>]`, so another video of the same match (or a different link
    for it) never silently gets the first video's analysis. Folders without add.json and an explicit --name
    always use `name`."""
    base = base or ANALYSIS
    prev = base / name / "add.json"
    if explicit or not prev.exists():
        return name
    try:
        plan = json.loads(prev.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return name
    if same_video(plan, vid, at):
        return name
    alt = f"{name}_{re.sub(r'[^A-Za-z0-9_-]', '', vid.lstrip('-'))[:6]}" + (f"_t{int(at)}" if at is not None else "")
    print(f"add: analysis/{name} holds another video; this one goes to analysis/{alt}", flush=True)
    return alt


def prepare(a) -> dict:
    vid = video_id(a.link)
    at = parse_timestamp(a.at) if a.at else None
    info = info_of(vid)
    title, desc, dur = info.get("title") or "", info.get("description") or "", info.get("duration") or 0
    print(f"video {vid}: {title!r}, {dur} s{' (live)' if info.get('was_live') or info.get('is_live') else ''}", flush=True)
    if is_push_back(title) or (is_push_back(desc) and not re.search(r"override", title + desc, re.I)):
        raise SystemExit("add: this video is Push Back (2025-26); only Override 2026-27 matches can be added")
    live = info.get("is_live") or (not dur and info.get("was_live"))
    if at is None and (dur > MULTI_MAX_S or live):
        # a live / just-ended stream reports no duration (so do not say "the video is 0 min long")
        why = "this is a livestream" if not dur else f"the video is {dur // 60} min long (a livestream)"
        raise SystemExit(f"add: {why}: pass the match time with --at <timestamp>, e.g. --at 1:23:45")
    clip_end = None
    if at is None and dur > MULTI_MIN_S:
        hint = parse_match_ref(a.match) if a.match else None
        if a.match and not hint:
            raise SystemExit(f"add: can't read the match name {a.match!r}: write it like Q4, QF 2-1, SF 1-1 or F 1")
        runs = scan_overlay(vid, info)
        if hint:
            run = pick_run(runs, hint)
            if not run:
                seen = ", ".join(dict.fromkeys(r["label"] for r in runs)) or "none could be read"
                raise SystemExit(f"add: {ref_label(hint)} is not on this video's score overlay (matches seen: {seen}). "
                                 "Check the match name, or give the start time instead.")
            # the clip holds just this match (the clock of the matches before/after would confuse the start finder);
            # `at` keeps its meaning (clip start = at - PRE_S) so the site's player offset stays right
            at = float(round(max(0.0, clip_start(run) - 2)) + PRE_S)
            clip_end = run["t1"] + 4
            print(f"match {run['label']}: on the overlay {run['t0']:.0f}-{run['t1']:.0f} s, clip {max(0, at - PRE_S):.0f}-{clip_end:.0f} s", flush=True)
        else:
            labels = list(dict.fromkeys(r["label"] for r in runs))
            if len(labels) >= 2:
                raise SystemExit(f"add: this video has several matches: {', '.join(labels)}. "
                                 "Say which one with the match name (e.g. --match \"" + labels[0] + "\").")
            if dur > SINGLE_MAX_S:
                raise SystemExit(f"add: the video is {dur // 60} min long and no match name could be read on its overlay: "
                                 "pass --at <timestamp> of the match")
    clip = download(vid, at, info, end=clip_end)
    clock = read_clock(clip, SAMPLES / f"{clip.stem}.clock.json")

    # teams + RobotEvents
    ref = parse_match_ref(a.match or title) or parse_match_ref(desc)
    if a.teams:
        teams = a.teams.upper().split(",")
    else:
        teams = parse_teams(title)
        for t in parse_teams(desc):
            if len(teams) < 4 and t not in teams:
                teams.append(t)
    if clip_end is not None and not a.teams:
        # one match cut from a video of several: the title/description list every team in the video, the clip's
        # own score overlay shows this match's four
        ov = overlay_teams(clock.get("texts", {}))
        if len(ov) >= 4:
            print(f"teams from this match's overlay: {ov[:4]}", flush=True)
            teams = ov[:4]
    found = None
    try:
        found = lookup(teams, ref, title + " " + desc) if teams else None
    except Ambiguous as e:
        print(f"RobotEvents: {e}:", flush=True)
        for i, c in enumerate(e.cands):
            print(f"  [{i}] {c['name']} | {c['event'][:70]} | red {c['red']} blue {c['blue']}")
        while True:
            k = ask(a, "Which match? [number]", "Pass --match \"<RobotEvents match name>\".")
            if k.isdigit() and int(k) < len(e.cands):
                found = e.cands[int(k)]
                break
            print(f"  answer 0-{len(e.cands) - 1}", flush=True)
    if found is None:
        ov = overlay_teams(clock.get("texts", {}))
        if ov and set(ov) - set(teams):
            print(f"teams: title/description gave {teams}; overlay shows {ov}", flush=True)
            try:
                found = lookup(ov[:4], ref, title + " " + desc)
            except Ambiguous:
                found = None
    if found:
        red, blue = found["red"], found["blue"]
        print(f"RobotEvents: {found['name']} | {found['event']} | red {red} {found['red_score']} - blue {blue} "
              f"{found['blue_score']}", flush=True)
        if len(red) != 2 or len(blue) != 2:
            raise SystemExit(f"add: RobotEvents match has {len(red)}v{len(blue)} teams; only 2v2 V5RC matches are supported")
        teams4 = red + blue
    else:
        al = desc_alliances(desc)
        sides = title_sides(title)
        if len(al.get("red", [])) == 2 and len(al.get("blue", [])) == 2:
            teams4 = al["red"] + al["blue"]
        elif len(teams) == 4 and a.teams:
            teams4 = teams
        elif sides and len(sides[0]) == 2 and len(sides[1]) == 2:
            c = ask(a, f"Not on RobotEvents. Is {' & '.join(sides[0])} the RED alliance? [y/n]",
                    "Pass --teams R1,R2,B1,B2 (red first).")
            teams4 = sides[0] + sides[1] if c.lower().startswith("y") else sides[1] + sides[0]
        else:
            v = ask(a, f"Teams not found (title/description gave {teams}). Teams red1,red2,blue1,blue2?",
                    "Pass --teams R1,R2,B1,B2.")
            teams4 = v.upper().replace(" ", "").split(",")
        print(f"teams (no RobotEvents match, no official score): red {teams4[:2]} blue {teams4[2:]}", flush=True)
        if len(teams4) != 4:
            raise SystemExit(f"add: need 4 teams, got {teams4}")

    # name
    name = a.name or default_name(found["event"] if found else None, found, vid)
    name = resume_name(name, vid, at, explicit=bool(a.name))
    for base in (ANALYSIS, ROOT / "data" / "eval"):
        d0 = base / name
        if not ((d0 / "tracks.json").exists() or (d0 / "dets.json.gz").exists()):
            continue
        if base.name == "eval":
            raise SystemExit(f"add: eval/{name} is a held-out match - pass another --name")
        # A retry of a match that already has a folder: the site's "Try again", the same link submitted again, or
        # a step that failed after analyze. Resume at the first step with no output instead of exiting, so a job
        # that failed once can be retried from the site without deleting the folder by hand.
        prev = d0 / "add.json"
        if not prev.exists():
            raise SystemExit(f"add: analysis/{name} exists but has no add.json - delete the folder or pass another --name")
        if not a.yes and sys.stdin.isatty():
            raise SystemExit(f"add: analysis/{name} already exists - pass another --name, or --yes to resume it")
        plan = json.loads(prev.read_text())
        if not same_video(plan, vid, at):
            raise SystemExit(f"add: analysis/{name} holds another video ({plan.get('video_id')}) - pass another --name")
        plan["_resume"] = first_missing_step(d0, plan)
        print(f"add: analysis/{name} already exists - resuming at {plan['_resume']}", flush=True)
        return plan

    # start times
    st = find_starts([tuple(r) for r in clock.get("reads", [])])
    print(f"clock: region {clock.get('region')}, {st['n_clock']} clock reads; auto start {st['start']} "
          f"driver start {st['driver_start']}" + ("" if st["confident"] else f"  NOT confident: {'; '.join(st['why'])}"), flush=True)
    start, drv, source = st["start"], st["driver_start"], "clock OCR"
    if a.start is not None or a.driver_start is not None:
        start = parse_timestamp(a.start) if a.start is not None else start
        drv = parse_timestamp(a.driver_start) if a.driver_start is not None else drv
        source = "given" if (a.start is not None and a.driver_start is not None) else "given + clock OCR"
    elif not st["confident"]:
        print(f"  the clock shows 0:15 when auto starts and 1:45 when driver starts; video {clip.relative_to(ROOT)}" + (
            f"\n  the video is {dur} s long: if it holds several matches, pass --at <match timestamp>" if at is None and dur > 200 else ""))
        start = ask_seconds(a, f"Auto start [OCR guess {st['start']}]", "--start")
        drv = ask_seconds(a, f"Driver start [OCR guess {st['driver_start']}]", "--driver-start")
        source = "asked"
    if start is None or drv is None:
        raise SystemExit("add: start times unknown - pass --start and --driver-start")
    return {"version": 1, "name": name, "link": a.link, "video_id": vid, "at": at, "title": title,
            "video": clip.relative_to(ROOT).as_posix(), "teams": teams4, "teams_from_title": teams, "match_ref": ref,
            "event": found and found["event"], "event_sku": found and found.get("event_sku"),
            "match_name": found and found["name"], "official": found, "start": round(float(start), 2),
            "driver_start": round(float(drv), 2), "start_source": source,
            "clock": {k: st[k] for k in ("auto", "driver", "confident", "why", "n_clock")} | {"region": clock.get("region")},
            "overhead_min": float(os.environ.get("VEX_OVERHEAD_MIN", "0.65")), "added": time.strftime("%Y-%m-%d %H:%M:%S")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("link", nargs="?", help="YouTube link (or video id)")
    ap.add_argument("--at", help="livestreams: match timestamp in the video (h:mm:ss / m:ss / s)")
    ap.add_argument("--name", help="analysis name (default <event>_<match>, e.g. states_q12)")
    ap.add_argument("--yes", action="store_true", help="never ask: stop with a message where an answer is needed")
    ap.add_argument("--teams", help="R1,R2,B1,B2 (overrides the title)")
    ap.add_argument("--match", help="match name, e.g. 'Qualifier #62' (overrides the title)")
    ap.add_argument("--start", help="auto start in the clip (overrides the clock OCR)")
    ap.add_argument("--driver-start", help="driver start in the clip (overrides the clock OCR)")
    ap.add_argument("--step", choices=("analyze", "robotevents", "stacks", "scouting"), help="run one stage (--name)")
    ap.add_argument("--report", action="store_true", help="print the summary of a finished match (--name)")
    a = ap.parse_args()
    if a.name:
        try:
            safe_name(a.name)          # a folder name, never a path
        except ValueError as e:
            ap.error(str(e))
    if a.step or a.report:
        if not a.name:
            ap.error("--step and --report need --name")
        plan = json.loads((ANALYSIS / a.name / "add.json").read_text())
        if a.report:
            report(plan)
            return
        try:
            step(plan, a.step)
        except subprocess.CalledProcessError as e:
            raise SystemExit(f"add: stage {a.step} failed (exit {e.returncode})")
        return
    if not a.link:
        ap.error("a YouTube link is needed")
    try:
        plan = prepare(a)
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"add: {' '.join(map(str, e.cmd[:2]))} ... failed (exit {e.returncode})")
    except Exception as e:
        if type(e).__name__ not in ("DownloadError", "ExtractorError"):   # yt_dlp.utils
            raise
        raise SystemExit(f"add: YouTube download failed ({str(e).strip()[:300]})")
    resume = plan.pop("_resume", None)
    d = ANALYSIS / plan["name"]
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / "add.json", plan, compact=False)
    print(f"plan: data/analysis/{plan['name']}/add.json  teams {plan['teams']}  start {plan['start']}  driver {plan['driver_start']}",
          flush=True)
    print(f"PLANNED {plan['name']} {first_missing_step(d, plan) if resume else 'analyze'}", flush=True)


if __name__ == "__main__":
    main()
