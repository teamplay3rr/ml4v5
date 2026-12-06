"""The autonomous result as the broadcast shows it.

  python -m ml4v5.overlay <match> [...] [--rescan]   -> data/analysis/<m>/overlay.json

Standard VEX broadcast overlays (Signature events and others) put a "BONUS" panel under the alliance that won the
Autonomous Bonus (both alliances on a tie) and an "AWP" panel under each alliance that earned the Autonomous Win
Point, from the end of auto to the end of the match. scripts/overlay_bonus.py (PaddleOCR) finds those words, plus the team numbers, in a frame every 3 s from 0:14 to 5 s after the match (overlay_raw.json).

Which alliance a panel belongs to: the colour of the panel behind the word (a ring just outside the text box: red
or blue), else the team number nearest to it in the same overlay column. A panel counts when seen in at least
MIN_FRAMES frames and in at least MIN_SHARE of the frames where that word was read at all (a stray read of
"BONUS" elsewhere then does not). No panel seen at all: no broadcast result ("bonus": null) and the estimate from
the stacks stays.

overlay.json: {"bonus": {"red": 12, "blue": 0} | {"red": 6, "blue": 6} | null, "awp": {"red": bool, "blue": bool}
| null, "seen": {"bonus": {"red": n, "blue": n}, "awp": {...}}, "frames": n, "source": "broadcast"}
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from .config import OCR_PYTHON
from .jsonio import write_json

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS = ROOT / "data" / "analysis"
OCR_PY = OCR_PYTHON
MIN_FRAMES = 3
MIN_SHARE = 0.25
COLOUR_GAP = 30          # BGR: red panel when R - B > this, blue when B - R > this
EVERY_S = 3.0
PTS_AUTO = 12


def panel_alliance(hit: dict, team_hits: list[dict], alliance_of: dict[str, str]) -> str | None:
    ring = hit.get("ring")
    if ring:
        b, _, r = ring
        if r - b > COLOUR_GAP:
            return "red"
        if b - r > COLOUR_GAP:
            return "blue"
    x0, y0, x1, y1 = hit["box"]
    cx, cy, h = (x0 + x1) / 2, (y0 + y1) / 2, y1 - y0
    best = None
    for t in team_hits:
        a = alliance_of.get(t["text"].upper().replace("O", "0"))
        if not a:
            continue
        tx0, ty0, tx1, ty1 = t["box"]
        if abs((tx0 + tx1) / 2 - cx) > 4 * max(h, ty1 - ty0):      # another column of the overlay
            continue
        d = abs((ty0 + ty1) / 2 - cy)
        if best is None or d < best[0]:
            best = (d, a)
    return best[1] if best else None


def decide(raw: dict, alliance_of: dict[str, str]) -> dict:
    frames = raw.get("frames") or []
    seen = {k: {"red": 0, "blue": 0} for k in ("bonus", "awp")}
    any_seen = {"bonus": 0, "awp": 0}
    for f in frames:
        teams = [h for h in f["hits"] if h["kind"] == "team"]
        for k in ("bonus", "awp"):
            hits = [h for h in f["hits"] if h["kind"] == k]
            if hits:
                any_seen[k] += 1
            got = {a for a in (panel_alliance(h, teams, alliance_of) for h in hits) if a}
            for a in got:
                seen[k][a] += 1

    def shown(k):
        n = any_seen[k]
        return {a: seen[k][a] >= MIN_FRAMES and seen[k][a] >= MIN_SHARE * n for a in ("red", "blue")} if n else None

    b, w = shown("bonus"), shown("awp")
    bonus = None
    if b and (b["red"] or b["blue"]):
        bonus = ({"red": PTS_AUTO // 2, "blue": PTS_AUTO // 2} if b["red"] and b["blue"]
                 else {"red": PTS_AUTO if b["red"] else 0, "blue": PTS_AUTO if b["blue"] else 0})
    # AWP is only known when the overlay has the panel at all: an overlay that shows BONUS but no AWP word may
    # simply not have an AWP panel, so "no AWP" is only claimed when some AWP panel was read in this video.
    awp = w if w and (w["red"] or w["blue"]) else None
    return {"bonus": bonus, "awp": awp, "seen": seen, "frames_with": any_seen, "frames": len(frames),
            "source": "broadcast"}


def scan(m: str, rescan: bool = False) -> dict | None:
    d = ANALYSIS / m
    meta = json.loads((d / "tracks.json").read_text(encoding="utf-8"))["meta"]
    raw_f = d / "overlay_raw.json"
    video = ROOT / meta["video"]
    if rescan or not raw_f.exists() or raw_f.stat().st_mtime < video.stat().st_mtime:
        if not OCR_PY.exists():
            print(f"overlay: no OCR interpreter ({OCR_PY}); the auto bonus stays estimated", flush=True)
            return None
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
        subprocess.run([str(OCR_PY), str(ROOT / "scripts" / "overlay_bonus.py"), str(video), "--out", str(raw_f),
                        "--from", str(float(meta["start"]) + 14.0), "--to", str(float(meta["driver_start"]) + 110.0),
                        "--every", str(EVERY_S)], check=True, cwd=str(ROOT), env=env, stderr=subprocess.DEVNULL)
    raw = json.loads(raw_f.read_text(encoding="utf-8"))
    tr = json.loads((d / "tracks.json").read_text(encoding="utf-8"))
    alliance_of = {r["team"]: r["alliance"] for r in tr["robots"]}
    out = decide(raw, alliance_of)
    write_json(d / "overlay.json", out, compact=False)
    return out


def load(d: Path) -> dict | None:
    """overlay.json of a match folder, or None."""
    try:
        return json.loads((d / "overlay.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("matches", nargs="+")
    ap.add_argument("--rescan", action="store_true", help="read the video again even if overlay_raw.json is there")
    a = ap.parse_args()
    for m in a.matches:
        r = scan(m, a.rescan)
        print(m, json.dumps({k: r[k] for k in ("bonus", "awp", "seen", "frames_with")} if r else None), flush=True)


if __name__ == "__main__":
    main()
