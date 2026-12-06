"""Analyze one match clip: calibrate -> classify shots -> detect -> map -> cache -> track -> tracks.json.

  python -m ml4v5.analyze data/samples/<match>.mp4 --name <match> \
      --teams <red1>,<red2>,<blue1>,<blue2> --start 9 --driver-start 35      (the analyze stage of the cloud run)

--teams is red1,red2,blue1,blue2. --start = second the autonomous period starts in the clip,
--driver-start = second driver control starts (there's a pause after auto). The field is calibrated
automatically from the detected goals (an existing calibration.json of the match is reused).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

from .autocal import KNOWN, GOAL_RADIUS_MM, auto_calibrate, consensus_calibrate, ground_center
from .calibrate import Calibration
from .detect import Detector
from .field import FIELD_HALF
from .parallel import ordered
from .plates import alliances
from .shots import OVERHEAD_MIN, ShotClassifier, small_gray, to_reference
from .jsonio import write_json
from .retrack import retrack, save_cache
from .track import ROBOT_HALF_MM, appearance

ROOT = Path(__file__).resolve().parents[2]
ROBOT_CONF, PLATE_CONF = 0.35, 0.30
AUTO_S, DRIVER_S = 15.0, 105.0
# YOLO looks at each frame on its own, so its CPU work (letterbox, NMS) runs on threads; reading and shot alignment
# (which starts from the previous frame's warp) stay in order on the main thread. Same results as 1 worker.
DET_WORKERS = max(1, min(6, (os.cpu_count() or 2) - 1))


def goal_list(det, names, xform=None):
    out = []
    for (x0, y0, x1, y1), c, s in zip(det.xyxy, det.cls, det.conf):
        n = names[int(c)]
        if n in KNOWN:
            px = np.array([[(x0 + x1) / 2, y1]])
            if xform is not None:
                px = xform(px)
            out.append((n, (float(px[0, 0]), float(px[0, 1])), float(s)))
    return out


def calibrate_auto(video: Path, det: Detector, every_s: float = 1.0, workers: int = 1):
    """Sample frames, propose fits per frame, pick the reference frame, then consensus-fit."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps * every_s))
    samples = []   # (frame idx, small gray, goals in that frame's px)
    size = None

    def sampled():
        idx = 0
        while True:
            if idx % step == 0:
                ok, frame = cap.read()
                if not ok:
                    return
                yield idx, frame
            elif not cap.grab():
                return
            idx += 1

    for (idx, frame), goals in ordered(lambda s: goal_list(det(s[1]), det.names), sampled(), workers):
        size = (frame.shape[1], frame.shape[0])
        samples.append((idx, small_gray(frame), goals))
    cap.release()
    # choose the reference: the dominant camera view (most samples ECC-align to it), among frames
    # that produce a valid goal fit; tie-break on how many goals that fit explains
    cands = []
    for i, (_, sm, goals) in enumerate(samples):
        a = auto_calibrate(goals, size)
        if a is not None:
            cands.append((i, a))
    if not cands:
        raise RuntimeError("automatic calibration failed: not enough goals detected")
    step_c = max(1, len(cands) // 25)      # cap the work: ~25 candidates
    best = None

    def n_aligned(cand):
        shot = ShotClassifier(ref_small=samples[cand[0]][1], frame_size=size)      # its own, so each candidate is independent
        return sum(shot.align_small(sm)[0] >= OVERHEAD_MIN for _, sm, _ in samples)

    for (i, a), aligned in ordered(n_aligned, cands[::step_c], workers):
        key = (aligned, a.n_goals, -a.rms_mm)
        if best is None or key > best[0]:
            best = (key, i)
    ref_idx, ref_small, _ = samples[best[1]]
    shot = ShotClassifier(ref_small=ref_small, frame_size=size)
    frames_goals = []
    for _, sm, goals in samples:
        s, warp = shot.align_small(sm)
        if s >= OVERHEAD_MIN and goals:
            frames_goals.append([(n, tuple(to_reference(warp, np.array([px]))[0]), c) for n, px, c in goals])
    a = consensus_calibrate(frames_goals, size)
    return a, ref_idx, len(frames_goals), len(samples)


def read_frame(video: Path, idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read frame {idx}")
    return f


def field_to_px(H: np.ndarray, warp: np.ndarray, xy: np.ndarray) -> np.ndarray:
    ref = cv2.perspectiveTransform(np.asarray(xy, np.float64).reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
    return ref @ warp[:, :2].T + warp[:, 2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--teams", required=True, help="red1,red2,blue1,blue2")
    ap.add_argument("--start", type=float, required=True)
    ap.add_argument("--driver-start", type=float)
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "v6_sam.onnx")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--workers", type=int, default=DET_WORKERS, help="detection threads (1 = none; same results)")
    args = ap.parse_args()

    out = ROOT / "data" / "analysis" / args.name
    out.mkdir(parents=True, exist_ok=True)
    teams = args.teams.split(",")
    det = Detector(args.model)
    t0 = time.perf_counter()

    cal_file = out / "calibration.json"
    if cal_file.exists() and json.loads(cal_file.read_text()).get("method") == "clicks":
        cj = json.loads(cal_file.read_text())
        cal, ref_idx = Calibration.from_json(cj), int(cj["ref_frame"])
        cal_info = {"method": "clicks", "rms_mm": cal.reproj_mm}
    else:
        a, ref_idx, n_used, n_samples = calibrate_auto(args.video, det, workers=args.workers)
        cal = a.cal
        cal_info = {"method": "auto-goals", "rms_mm": round(a.rms_mm, 1), "loo_mm": round(a.loo_mm, 1),
                    "goals_used": a.n_goals, "frames_used": n_used, "frames_sampled": n_samples}
        # atomic write: a truncated calibration.json would make every retry fail reading it
        write_json(cal_file, {**cal.to_json(), **cal_info, "ref_frame": ref_idx}, compact=False, indent=2)
    print(f"calibration: {cal_info}  ({time.perf_counter() - t0:.0f}s)", flush=True)

    ref = read_frame(args.video, ref_idx)
    cv2.imwrite(str(out / "reference.jpg"), ref)
    shot = ShotClassifier(ref)
    H = cal.H
    driver_start = args.driver_start if args.driver_start is not None else args.start + AUTO_S
    t_begin = max(0.0, args.start - 1.0)
    t_end = driver_start + DRIVER_S + 2.0

    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, Hh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames, goal_errs = [], {}
    n_det = 0

    def aligned():
        idx = 0
        while True:
            t = idx / fps
            if t > t_end:
                return
            if idx % args.stride or t < t_begin:
                if not cap.grab():
                    return
                idx += 1
                continue
            ok, frame = cap.read()
            if not ok:
                return
            yield idx, t, frame, *shot.align(frame)
            idx += 1

    def detect(item):
        return det(item[2]) if item[3] >= OVERHEAD_MIN else None

    for (idx, t, frame, score, warp), d in ordered(detect, aligned(), args.workers):
        overhead = score >= OVERHEAD_MIN
        # robots start, and stay through auto, on their own side of the Autonomous Line
        auto = t < args.start + AUTO_S
        rdets = pdets = None
        if overhead:
            rdets = []
            n_det += 1
            plates = [(det.names[int(c)], b, s) for b, c, s in zip(d.xyxy, d.cls, d.conf)
                      if det.names[int(c)].startswith("plate") and s >= PLATE_CONF]
            robots = [(b, s) for b, c, s in zip(d.xyxy, d.cls, d.conf) if det.names[int(c)] == "robot" and s >= ROBOT_CONF]
            ally_of = alliances([(n, b) for n, b, _ in plates], [b for b, _ in robots])
            pdets = [{"c": n, "conf": round(float(s), 3), "box": [round(float(v), 1) for v in b]} for n, b, s in plates]
            for (b, s), ally in zip(robots, ally_of):
                foot = np.array([[(b[0] + b[2]) / 2, b[3]]])
                xy = ground_center(H, to_reference(warp, foot), ROBOT_HALF_MM)[0]
                if np.abs(xy).max() > FIELD_HALF + 300:
                    continue
                h = appearance(frame, b)
                rdets.append({"xy": [round(float(xy[0]), 1), round(float(xy[1]), 1)], "conf": round(float(s), 3),
                              "box": [round(float(v), 1) for v in b],
                              "ally": ally, "hist": None if h is None else [round(float(v), 4) for v in h],
                              "px": [round(float(foot[0, 0]), 1), round(float(foot[0, 1]), 1)]})
            if idx % (args.stride * 15) == 0:  # calibration check every ~1 s
                for n, px, _ in goal_list(d, det.names, lambda p: to_reference(warp, p)):
                    c = ground_center(H, np.array([px]), GOAL_RADIUS_MM)[0]
                    k = min(KNOWN[n], key=lambda f: (f[0] - c[0]) ** 2 + (f[1] - c[1]) ** 2)
                    e = float(np.hypot(c[0] - k[0], c[1] - k[1]))
                    if e < 400:
                        goal_errs.setdefault(f"{n}@{k[0]:.0f},{k[1]:.0f}", []).append(e)
        frames.append({"i": idx, "t": round(t, 3), "shot": round(score, 3), "auto": auto, "dets": rdets, "plates": pdets,
                       "w": [round(float(v), 4) for v in warp.flatten()] if overhead else None})
    cap.release()

    save_cache(out / "dets.json.gz", frames)
    states = frames
    shots, cur = [], None
    for s in states:
        o = s["shot"] >= OVERHEAD_MIN
        if cur is None or cur["overhead"] != o:
            cur = {"t0": s["t"], "t1": s["t"], "overhead": o}
            shots.append(cur)
        cur["t1"] = s["t"]
    overhead_pct = 100 * sum(s["shot"] >= OVERHEAD_MIN for s in states) / max(1, len(states))
    goal_check = {k: round(float(np.median(v))) for k, v in sorted(goal_errs.items())}
    meta = {
        "name": args.name, "video": Path(os.path.abspath(args.video)).relative_to(ROOT).as_posix(),
        "fps": fps, "frame_size": [W, Hh], "teams": teams,
        "start": args.start, "driver_start": driver_start, "t_begin": t_begin, "t_end": t_end,
        "calibration": {**cal_info, "goal_check_median_mm": goal_check}, "overhead_pct": round(overhead_pct, 1),
        "frames_processed": len(states), "frames_detected": n_det, "seconds": round(time.perf_counter() - t0, 1),
        "field_H": cal.H.tolist(),
    }
    write_json(out / "tracks.json", {"meta": meta, "shots": shots, "robots": []})   # atomic write
    stats = retrack(args.name)          # two-way tracking + gap filling from the cache just written
    print(json.dumps({k: meta[k] for k in ("overhead_pct", "frames_processed", "frames_detected", "seconds")}), stats)
    for r in json.loads((out / "tracks.json").read_text())["robots"]:
        print(f"  {r['alliance']:<4} {r['team']:<7} observed {r['observed_pct']}% of samples")


if __name__ == "__main__":
    main()
