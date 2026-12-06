"""Team names confirmed by the site admin: per alliance, keep or swap the two partners.

  python -m ml4v5.confirm <m> --alliance red|blue [--swap] [--run-id <id>] [--no-stacks]

A confirmation saved on the site becomes a row the worker (ml4v5.worker) claims and runs this for. It
1. swaps the two robots of that alliance in tracks.json / states.json if asked (robot k = meta.teams[k] stays
   true: the PATHS move, the names stay in their slots),
2. writes data/analysis/<m>/names_confirmed.json (per alliance: confirmed order, swapped yes/no, timestamp,
   tracking run_id, SAM 2 object per team, and a 1 Hz path signature per team),
3. re-derives what hangs on the robot order: rules + team stats (rules.analyze_rules), physics report,
   meta.confirmed (what the replay on the site shows), then stack credit + team stack points
   (`python -m ml4v5.stacks <m> --rescore`).

Later tracking re-runs (ml4v5.tracking finish) call `apply_confirmed` after the plate names: the confirmed
names win over plate votes. A re-run can renumber robots, so the record is matched by PATH, not by index:
for each confirmed alliance the new two paths are compared with the saved signatures and the assignment
(keep / swap) with the smaller median distance is applied.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .jsonio import Busy, commit_files, folder_lock, recover_commit, safe_name, write_json  # noqa: F401 (re-export)

ROOT = Path(__file__).resolve().parents[2]
FILE = "names_confirmed.json"
SIG_STEP_S = 1.0


def adir(m: str) -> Path:
    return ROOT / "data" / "analysis" / m


def alliance_slots(robots: list[dict], alliance: str) -> list[int]:
    return [k for k, r in enumerate(robots) if r["alliance"] == alliance]


def swap_alliance(tracks: dict, states: list[dict], alliance: str) -> tuple[int, int]:
    """Exchange the two partner PATHS of one alliance; slot k keeps id k and name meta.teams[k]."""
    robots = tracks["robots"]
    slots = alliance_slots(robots, alliance)
    if len(slots) != 2:
        raise ValueError(f"{alliance}: expected 2 robots, found {len(slots)}")
    i, j = slots
    keep = ("id", "team", "alliance")
    ri, rj = robots[i], robots[j]
    robots[i] = {**{k: v for k, v in rj.items() if k not in keep}, **{k: ri[k] for k in keep if k in ri}}
    robots[j] = {**{k: v for k, v in ri.items() if k not in keep}, **{k: rj[k] for k in keep if k in rj}}
    for s in states:
        rs = s.get("robots")
        if rs and len(rs) > j:
            rs[i], rs[j] = rs[j], rs[i]
    tr = tracks["meta"].get("tracking") or {}
    obj = tr.get("objects")
    if isinstance(obj, list) and len(obj) > j:
        obj[i], obj[j] = obj[j], obj[i]
    n = (tracks["meta"].get("names") or {}).get(alliance)
    if n and "agree" in n:                 # plate windows now count against the other naming
        n["agree"], n["disagree"] = n.get("disagree", 0), n["agree"]
        n["confirmed"] = n["agree"] >= 2 and n["agree"] >= 3 * n["disagree"]
    return i, j


def signature(robot: dict, step: float = SIG_STEP_S) -> list[list[float]]:
    """[t, x, y] about every `step` s along the displayed path."""
    out, last = [], -1e9
    for s in robot.get("samples", []):
        if s["t"] - last >= step - 1e-6:
            out.append([round(float(s["t"]), 2), int(s["x"]), int(s["y"])])
            last = s["t"]
    return out


def path_distance(robot: dict, sig: list[list[float]]) -> float:
    """Median distance (mm) between a path and a saved signature at the signature's times."""
    smp = robot.get("samples") or []
    if not smp or not sig:
        return float("inf")
    t = np.array([s["t"] for s in smp], float)
    x = np.array([s["x"] for s in smp], float)
    y = np.array([s["y"] for s in smp], float)
    st = np.array([p[0] for p in sig], float)
    inside = (st >= t[0] - 0.5) & (st <= t[-1] + 0.5)
    if not inside.any():
        return float("inf")
    st = st[inside]
    sx = np.array([p[1] for p in sig], float)[inside]
    sy = np.array([p[2] for p in sig], float)[inside]
    d = np.hypot(np.interp(st, t, x) - sx, np.interp(st, t, y) - sy)
    return float(np.median(d))


def apply_confirmed(tracks: dict, states: list[dict], record: dict) -> dict:
    """Make the names follow a saved confirmation; returns meta.confirmed (per confirmed alliance)."""
    robots, teams = tracks["robots"], tracks["meta"]["teams"]
    out = {}
    for ally in ("red", "blue"):
        rec = record.get(ally)
        if not rec:
            continue
        slots = alliance_slots(robots, ally)
        sig = rec.get("signature") or {}
        if len(slots) != 2 or not all(teams[k] in sig for k in slots):
            out[ally] = {**_shown(rec), "applied": False, "why": "no path signature for these teams"}
            continue
        i, j = slots
        keep = path_distance(robots[i], sig[teams[i]]) + path_distance(robots[j], sig[teams[j]])
        swap = path_distance(robots[j], sig[teams[i]]) + path_distance(robots[i], sig[teams[j]])
        if not np.isfinite(min(keep, swap)):
            out[ally] = {**_shown(rec), "applied": False, "why": "paths do not overlap the saved signature in time"}
            continue
        did = swap < keep
        if did:
            swap_alliance(tracks, states, ally)
        out[ally] = {**_shown(rec), "applied": True, "swapped_now": did,
                     "match_mm": round(min(keep, swap) / 2), "other_mm": round(max(keep, swap) / 2)}
    return out


def _shown(rec: dict) -> dict:
    return {"by": "you", "order": rec.get("order"), "swapped": rec.get("swapped"), "at": rec.get("at"),
            "run_id": rec.get("run_id")}


def load_record(d: Path) -> dict:
    p = d / FILE
    return json.loads(p.read_text()) if p.exists() else {}


def rederive(tracks: dict, states: list[dict]) -> None:
    from .rules import analyze_rules
    from .sanity import physics_report
    tracks["rules"] = analyze_rules(tracks["robots"], tracks["meta"])
    tracks["meta"]["sanity"] = physics_report(tracks, states)


LOCK_WAIT_S = 60.0


def confirm(m: str, alliance: str, swap: bool, run_id: str | None = None, stacks: bool = True,
            rev: str | None = None) -> dict:
    """rev = the alliance's previous confirmation stamp as the page saw it ("" = none): a second tab or a
    stale page must not swap an already swapped file again.

    One confirmation at a time per match folder, across processes (the worker, a re-analysis of the same
    match): jsonio.folder_lock, else jsonio.Busy."""
    if alliance not in ("red", "blue"):
        raise ValueError("alliance must be red or blue")
    with folder_lock(adir(m), wait_s=LOCK_WAIT_S):
        out = _confirm(m, alliance, swap, run_id, rev)
    if stacks:
        out["stacks"] = rescore_stacks(m)
    return out


def _confirm(m: str, alliance: str, swap: bool, run_id: str | None, rev: str | None) -> dict:
    d = adir(m)
    recover_commit(d)              # finish (or drop) a confirmation that crashed while writing its files
    tracks = json.loads((d / "tracks.json").read_text())
    states = json.loads((d / "states.json").read_text())
    meta = tracks["meta"]
    cur = (meta.get("tracking") or {}).get("run_id")
    if run_id is not None and run_id != (cur or "v0"):
        raise LookupError(f"tracking changed since the page loaded (run {cur}, page had {run_id}): reload first")
    seen = ((meta.get("confirmed") or {}).get(alliance) or {}).get("at") or ""
    rec = load_record(d)
    prior = rec.get(alliance) or {}
    replay = False
    if rev is not None and rev != seen:
        # A retry of this same confirmation: the first attempt wrote tracks/states/names_confirmed (and this
        # stamp), but a later step failed, so the site still holds the old files and sends the old stamp again.
        # Reloading cannot produce the new stamp, so the retry must be recognised here or it is refused forever;
        # and because swap_alliance is an involution, applying it a second time would undo the names.
        # Only the SAME request is a retry: same swap choice, same tracking run. A different request from the same
        # stale page (keep, then swap before reloading; a second tab) must not be "replayed" and reported as
        # done without swapping anything.
        if (prior.get("rev_from") == rev and prior.get("at") == seen and bool(prior.get("swapped")) == bool(swap)
                and prior.get("run_id") == cur):
            replay = True
        else:
            raise LookupError(f"{alliance} names were saved again since the page loaded ({seen or 'none'}): reload first")
    swapped_now = bool(swap) and not replay
    if swapped_now:
        swap_alliance(tracks, states, alliance)
    robots, slots = tracks["robots"], alliance_slots(tracks["robots"], alliance)
    objs = (meta.get("tracking") or {}).get("objects")
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    rec["match"] = m
    rec[alliance] = {"order": [meta["teams"][k] for k in slots], "swapped": bool(prior.get("swapped")) if replay else bool(swap),
                     "rev_from": rev or "", "at": stamp, "run_id": cur,
                     "objects": {meta["teams"][k]: (objs[k] if isinstance(objs, list) and k < len(objs) else None) for k in slots},
                     "signature": {meta["teams"][k]: signature(robots[k]) for k in slots}}
    meta.setdefault("confirmed", {})[alliance] = {**_shown(rec[alliance]), "applied": True}
    rederive(tracks, states)
    # The three files change together or not at all: a crash after states.json but before tracks.json would
    # leave the old stamp in tracks.json, so the retry would swap states.json a second time.
    # states.json only changes when paths were swapped now (the large file is not rewritten for "keep").
    files = {FILE: (rec, False), "tracks.json": (tracks, True)}
    if swapped_now:
        files["states.json"] = (states, True)
    commit_files(d, files)
    return {"match": m, "alliance": alliance, "swapped": rec[alliance]["swapped"], "order": rec[alliance]["order"],
            "at": stamp}


def rescore_stacks(m: str) -> str:
    """Stack credit + team stack points follow the new robot order (ml4v5.stacks --rescore, seconds)."""
    d = adir(m)
    if not (d / "stacks_raw.json.gz").exists():
        return "skipped: no stacks_raw.json.gz"
    r = subprocess.run([sys.executable, "-m", "ml4v5.stacks", m, "--rescore"], cwd=str(ROOT),
                       capture_output=True, text=True, timeout=300)
    if r.returncode:
        return "failed: " + (r.stderr.strip().splitlines() or ["?"])[-1]
    return (r.stdout.strip().splitlines() or ["ok"])[-1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("match")
    ap.add_argument("--alliance", required=True, choices=["red", "blue"])
    ap.add_argument("--swap", action="store_true", help="the two partners' names are the other way round")
    ap.add_argument("--run-id", help="refuse if tracks.json is from another tracking run")
    ap.add_argument("--rev", help="previous confirmation stamp the page saw ('' = none); refuse if it changed")
    ap.add_argument("--no-stacks", action="store_true")
    a = ap.parse_args()
    try:
        safe_name(a.match)          # a folder name, never a path
        res = confirm(a.match, a.alliance, a.swap, a.run_id, stacks=not a.no_stacks, rev=a.rev)
    except Busy:
        print(json.dumps({"error": "This match is being updated by another run right now. Try again in a minute."}))
        sys.exit(3)
    except LookupError as e:
        print(json.dumps({"error": str(e)}))
        sys.exit(3)
    except (ValueError, FileNotFoundError) as e:
        print(json.dumps({"error": str(e)}))
        sys.exit(2)
    print(json.dumps(res))
    # A failed stack rescore (gzip.BadGzipFile, a stack model error) exits non-zero: otherwise the site would be
    # told the confirmation succeeded while the robot order, the names and the per-team points disagree.
    # Names are saved either way; the caller must know the points did not follow.
    if str(res.get("stacks", "")).startswith("failed:"):
        sys.exit(4)


if __name__ == "__main__":
    main()
