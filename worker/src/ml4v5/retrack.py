"""Re-track a match from its cached detections (no video decoding, no GPU) in seconds.

  python -m ml4v5.retrack <match>                 # two-way tracking (default)
  python -m ml4v5.retrack <match> --forward-only  # single-pass forward tracker, for comparison

analyze.py writes data/analysis/<name>/dets.json.gz once (every processed frame: shot score,
alignment warp and every robot detection with field position, plate colour and appearance).
Everything after detection - forward + backward tracking, fusion, identity repair, gap filling,
smoothing - runs from that cache, so tracking ideas can be tried without re-running the model.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from pathlib import Path

import numpy as np

from .bidir import forward_only, track_two_way
from .field import in_midfield, side_of_auto_line
from .jsonio import write_json
from .postprocess import build_robots
from .rules import analyze_rules
from .samlink import link_sam2

ROOT = Path(__file__).resolve().parents[2]
AUTO_S = 15.0
PLATE_NEAR_S = float(os.environ.get("VEX_PLATE_NEAR_S", 1.5))   # see fill_alliance_from_fingerprints


def save_cache(path: Path, frames: list[dict]) -> None:
    # written atomically (tmp + os.replace, so a killed write can't leave a truncated cache that makes the match
    # unretryable) at gzip level 6 (much faster than the default 9, slightly larger). The JSON inside is unchanged.
    from .jsonio import write_json_gz
    write_json_gz(path, frames)


def load_cache(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def build_states(frames: list[dict], assign: list) -> list[dict]:
    states = []
    for f, got in zip(frames, assign):
        rec = {"i": f["i"], "t": f["t"], "shot": f["shot"], "w": f["w"], "robots": [],
               "dets": [d["xy"] for d in (f["dets"] or [])]}
        for k in range(4):
            j = None if got is None else got.get(k)
            if j is None:
                rec["robots"].append({"x": None, "y": None, "obs": False, "on": True})
            else:
                x, y = f["dets"][j]["xy"]
                rec["robots"].append({"x": round(x), "y": round(y), "obs": True, "on": True})
        states.append(rec)
    return states


def fill_alliance_from_fingerprints(frames: list[dict], k: int = 9, sure: float = 0.85,
                                    min_dt: float = 0.5) -> dict:
    """Plates are read on only part of the robot sightings; the rest have no alliance, so any track may
    take them (a red track grabbing a blue robot). Give each unread sighting the colour of its K
    nearest plate-read fingerprints (only when at least `sure` of the neighbours agree), and
    pass it on to fingerprint-less sightings in neighbouring frames at the same spot."""
    rows = [(fi, j, d) for fi, f in enumerate(frames) for j, d in enumerate(f["dets"] or []) if d.get("emb") is not None]
    if len(rows) < 50:
        return {"alliance_from_fingerprints": 0}
    E = np.asarray([d["emb"] for _, _, d in rows], np.float32)
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
    T = np.array([frames[fi]["t"] for fi, _, _ in rows])
    plate = np.array([d.get("ally") or "" for _, _, d in rows])
    known = plate != ""
    if known.sum() < 2 * k or len(set(plate[known])) < 2:
        return {"alliance_from_fingerprints": 0}
    unk = np.flatnonzero(~known)
    S = E[unk] @ E[known].T
    S[np.abs(T[unk][:, None] - T[known][None, :]) < min_dt] = -9
    nn = np.argpartition(-S, k, axis=1)[:, :k]
    p_red = (plate[known][nn] == "red").mean(1)
    # plate reads of (probably) the same robot close by in space and time outrank a fingerprint:
    # a robot read red 0.5 s ago 20 cm away is red, whatever it looks like now
    reads = [(frames[fi]["t"], d["xy"][0], d["xy"][1], d["ally"], fi) for fi, f in enumerate(frames)
             for d in (f["dets"] or []) if d.get("ally") and d.get("ally_src") is None]
    RT = np.array([r[0] for r in reads]); RX = np.array([[r[1], r[2]] for r in reads]); RA = np.array([r[3] for r in reads])
    RF = np.array([r[4] for r in reads])

    def nearby_plate(t: float, xy) -> str | None:
        lo, hi = np.searchsorted(RT, t - PLATE_NEAR_S), np.searchsorted(RT, t + PLATE_NEAR_S)
        if hi <= lo:
            return None
        dt = np.abs(RT[lo:hi] - t)
        dist = np.linalg.norm(RX[lo:hi] - np.asarray(xy), axis=1)
        ok = dist <= 150.0 + 800.0 * dt
        cols = set()
        for q in np.flatnonzero(ok):
            # only if the read robot was the closest robot to this spot in its own frame, so it is
            # most likely the same robot (crowded corners otherwise veto the right answer)
            others = [np.hypot(o["xy"][0] - xy[0], o["xy"][1] - xy[1]) for o in frames[RF[lo + q]]["dets"] or []]
            if others and min(others) >= dist[q] - 1e-6:
                cols.add(RA[lo + q])
        if not cols:
            return None
        return cols.pop() if len(cols) == 1 else "mixed"

    n, vetoed = 0, 0
    got: dict[int, list] = {}
    for u, p in zip(unk, p_red):
        if p >= sure or p <= 1 - sure:
            fi, j, d = rows[u]
            col = "red" if p >= sure else "blue"
            near = nearby_plate(frames[fi]["t"], d["xy"])
            if near is not None and near != col:
                vetoed += 1
                continue
            d["ally"], d["ally_src"] = col, "fingerprint"
            n += 1
            got.setdefault(fi, []).append(d)
    # sightings without a fingerprint (fingerprints are taken at ~10 Hz): copy from the nearest
    # fingerprinted frame within 0.15 s if a coloured sighting is within 25 cm
    src = sorted(got)
    times = np.array([frames[fi]["t"] for fi in src]) if src else np.zeros(0)
    for fi, f in enumerate(frames):
        if not f["dets"] or not len(times):
            continue
        for d in f["dets"]:
            if d.get("ally") or d.get("emb") is not None:
                continue
            q = int(np.argmin(np.abs(times - f["t"])))
            if abs(times[q] - f["t"]) > 0.15:
                continue
            for o in got[src[q]]:
                if np.hypot(o["xy"][0] - d["xy"][0], o["xy"][1] - d["xy"][1]) < 250:
                    d["ally"], d["ally_src"] = o["ally"], "fingerprint"
                    n += 1
                    break
    return {"alliance_from_fingerprints": n, "fingerprint_colour_vetoed_by_nearby_plate": vetoed}


def retrack(name: str, forward: bool = False) -> dict:
    adir = ROOT / "data" / "analysis" / name
    t0 = time.perf_counter()
    frames = load_cache(adir / "dets.json.gz")
    tracks = json.loads((adir / "tracks.json").read_text())
    m = tracks["meta"]
    sam_stats = {} if forward or os.environ.get("VEX_SAM2", "0") == "0" else link_sam2(frames, adir, np.array(m["field_H"]))
    fp_stats = {} if forward or os.environ.get("VEX_FP_ALLY", "0") == "0" else fill_alliance_from_fingerprints(frames)
    fp_stats.update(sam_stats)
    for f in frames:
        # before the match and through auto every robot is on its own side of the Autonomous Line
        # (red at x + y < 0). Without this the
        # pre-auto frames, which have few plate reads, could hand a red track a blue robot.
        f["auto"] = f["t"] < m["start"] + AUTO_S
        if f["auto"] and f["dets"]:
            # the line is certain, a fingerprint colour is a guess: the line wins in auto
            for d in f["dets"]:
                if d.get("ally_src") == "fingerprint" and not in_midfield(*d["xy"]):
                    s = side_of_auto_line(*d["xy"])
                    if s is not None and s.value != d["ally"]:
                        d["ally"], d["ally_src"] = None, None
    if forward:
        assign, stats = forward_only(frames, m["teams"]), {"mode": "forward-only"}
    else:
        assign, stats = track_two_way(frames, m["teams"])
        stats["mode"] = "two-way"
        stats.update(fp_stats)
    states = build_states(frames, assign)
    roster = [(team, a) for team, a in zip(m["teams"], ["red", "red", "blue", "blue"])]
    tracks["robots"] = build_robots(states, roster, m["t_begin"], m["t_end"], np.array(m["field_H"]),
                                    tuple(m["frame_size"]), mode="linear" if forward else "two-way")
    tracks["rules"] = analyze_rules(tracks["robots"], m)
    official = adir / "official.json"
    if official.exists():
        tracks["official"] = json.loads(official.read_text())
    stats["seconds"] = round(time.perf_counter() - t0, 1)
    m["tracking"] = stats
    write_json(adir / "tracks.json", tracks)
    write_json(adir / "states.json", states)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--forward-only", action="store_true")
    a = ap.parse_args()
    print(json.dumps(retrack(a.name, a.forward_only)))


if __name__ == "__main__":
    main()
