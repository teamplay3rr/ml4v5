"""Turn raw per-frame tracker states into smooth 10 Hz robot paths for the replay on the site.

Per robot:
  1. resample to 10 Hz, keeping only frames where the robot was actually seen
  2. spike removal (Hampel filter): single-frame jumps from bad detections are replaced by the local median
  3. Gaussian smoothing (sigma 0.25 s) over the sightings only
  4. gaps (camera cuts / occlusion) filled from both ends with paths.fill_gap: forward + backward
     motion blended, or a drivable route around goals for long gaps; each filled sample gets a confidence
  5. heading from the smoothed velocity. Tank drives go backwards too, so the heading only ever turns
     by < 90 deg per step (front/back ambiguity), and it holds while the robot is stopped
  6. the robot's 18" footprint, rotated by heading, projected back into the video for the overlay

  python -m ml4v5.postprocess <match>     # rebuild tracks.json from states.json (no re-detection)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .shots import OVERHEAD_MIN
from .field import FIELD_HALF
from .paths import CONF_TAU_S, fill_gap, gap_confidence
from .track import MAX_SPEED, ROBOT_HALF_MM

HZ = 10.0
SMOOTH_SIGMA_S = 0.25
SPIKE_MM = 250.0
MOVING_MM_S = 150.0


def despike(xy: np.ndarray, observed: np.ndarray, half: int = 3) -> np.ndarray:
    """Hampel filter over real sightings only (unseen samples hold no position)."""
    out = xy.copy()
    for i in np.flatnonzero(observed):
        lo, hi = max(0, i - half), min(len(xy), i + half + 1)
        win = xy[lo:hi][observed[lo:hi]]
        if len(win) < 3:               # too few neighbours to call it a spike
            continue
        med = np.median(win, axis=0)
        if np.linalg.norm(xy[i] - med) > SPIKE_MM:
            out[i] = med
    return out


def smooth(xy: np.ndarray, hz: float = HZ, sigma_s: float = SMOOTH_SIGMA_S) -> np.ndarray:
    if len(xy) < 3:
        return xy.copy()
    s = sigma_s * hz
    return np.stack([gaussian_filter1d(xy[:, 0], s, mode="nearest"),
                     gaussian_filter1d(xy[:, 1], s, mode="nearest")], 1)


HEADING_SIGMA_S = 0.4        # heading comes from a smoother copy of the path than the position
HEADING_MOVING_MM_S = 150.0  # position noise on the smoothed chord reads as slow motion: hold below this
HEADING_CHORD_S = 0.3        # direction of travel over +-0.3 s, not sample to sample
MAX_TURN_DEG_S = 540.0       # a V5 drivetrain turns ~1.5 rev/s flat out


def headings(xy: np.ndarray, hz: float = HZ) -> np.ndarray:
    """Heading (rad, field frame) that follows travel direction, allowing reverse driving.
    Robust to position noise: chord direction on a smoothed path, held while (nearly) stopped,
    turn rate capped - so a parked robot's box doesn't spin and a jittery one doesn't flip."""
    sm = smooth(xy, hz, HEADING_SIGMA_S)
    k = max(1, int(round(HEADING_CHORD_S * hz)))
    n = len(xy)
    a_i, b_i = np.clip(np.arange(n) - k, 0, n - 1), np.clip(np.arange(n) + k, 0, n - 1)
    v = (sm[b_i] - sm[a_i]) / np.maximum((b_i - a_i) / hz, 1e-9)[:, None]
    speed = np.linalg.norm(v, axis=1)
    h = np.zeros(n)
    first = np.flatnonzero(speed > HEADING_MOVING_MM_S)
    cur = math.atan2(v[first[0], 1], v[first[0], 0]) if len(first) else math.pi / 2
    max_step = math.radians(MAX_TURN_DEG_S) / hz
    for i in range(n):
        if speed[i] > HEADING_MOVING_MM_S:
            a = math.atan2(v[i, 1], v[i, 0])
            d = (a - cur + math.pi) % (2 * math.pi) - math.pi
            if abs(d) > math.pi / 2:           # driving backwards: keep the same "front"
                d = d - math.copysign(math.pi, d)
            # trust the direction more the faster the robot is clearly moving
            gain = min(1.0, (speed[i] - HEADING_MOVING_MM_S) / HEADING_MOVING_MM_S)
            cur = cur + float(np.clip(d * gain, -max_step, max_step))
        h[i] = cur
    return gaussian_filter1d(h, 0.15 * hz, mode="nearest")


def footprint_px(H: np.ndarray, warp: np.ndarray, x: float, y: float, heading: float) -> np.ndarray:
    c, s = math.cos(heading), math.sin(heading)
    r = ROBOT_HALF_MM
    corners = np.array([[x + c * dx - s * dy, y + s * dx + c * dy] for dx, dy in ((r, r), (r, -r), (-r, -r), (-r, r))])
    ref = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
    return ref @ warp[:, :2].T + warp[:, 2]


def smooth_observed(xy: np.ndarray, obs: np.ndarray, hz: float = HZ, sigma_s: float = SMOOTH_SIGMA_S) -> np.ndarray:
    """Gaussian smoothing that only averages real sightings (gaps don't drag the path)."""
    s = sigma_s * hz
    m = obs.astype(float)
    filled = np.where(obs[:, None], xy, 0.0)
    num = np.stack([gaussian_filter1d(filled[:, 0], s, mode="nearest"), gaussian_filter1d(filled[:, 1], s, mode="nearest")], 1)
    den = gaussian_filter1d(m, s, mode="nearest")[:, None]
    out = xy.copy()
    ok = obs & (den[:, 0] > 1e-6)
    out[ok] = num[ok] / den[ok]
    return out


def drop_impossible_runs(xy: np.ndarray, obs: np.ndarray, hz: float = HZ, slack_mm: float = 400.0) -> np.ndarray:
    """Un-see runs of sightings that the robot couldn't have driven to/from (another robot's or a
    false detection). Between two consecutive runs, if the link needs more than 1.3 x MAX_SPEED,
    the shorter run is dropped; repeat until every link is drivable. Returns the new obs mask."""
    obs = obs.copy()
    while True:
        idx = np.flatnonzero(obs)
        if len(idx) < 2:
            return obs
        cuts = np.flatnonzero(np.diff(idx) > 1)
        starts = np.r_[idx[0], idx[cuts + 1]]
        ends = np.r_[idx[cuts], idx[-1]]
        bad = None
        for r in range(len(starts) - 1):
            a, b = ends[r], starts[r + 1]
            need = np.linalg.norm(xy[b] - xy[a]) - slack_mm
            if need > 1.3 * MAX_SPEED * (b - a) / hz:
                la, lb = ends[r] - starts[r] + 1, ends[r + 1] - starts[r + 1] + 1
                bad = (starts[r], ends[r]) if la <= lb else (starts[r + 1], ends[r + 1])
                break
        if bad is None:
            return obs
        obs[bad[0]:bad[1] + 1] = False


def edge_velocity(xy: np.ndarray, idx: list[int], hz: float = HZ) -> np.ndarray:
    """Least-squares velocity (mm/s) over a few observed samples at a gap edge."""
    if len(idx) < 2:
        return np.zeros(2)
    t = np.array(idx, float) / hz
    A = np.c_[t - t.mean(), np.ones(len(t))]
    sol, *_ = np.linalg.lstsq(A, xy[idx], rcond=None)
    v = sol[0]
    sp = np.linalg.norm(v)
    return v * (MAX_SPEED / sp) if sp > MAX_SPEED else v


def fill_all_gaps(xy: np.ndarray, obs: np.ndarray, hz: float = HZ, mode: str = "two-way"):
    """Fill every unobserved stretch. mode 'two-way' (paths.fill_gap) or 'linear' (straight lines).
    Returns (xy, confidence, method per sample)."""
    xy = xy.copy()
    conf = np.where(obs, 1.0, 0.0)
    how = np.array(["observed" if o else "" for o in obs], object)
    o = np.flatnonzero(obs)
    if not len(o):
        return xy, conf, how
    first, last = o[0], o[-1]
    xy[:first] = xy[first]; xy[last + 1:] = xy[last]          # before first / after last sighting: hold
    conf[:first] = np.exp(-(first - np.arange(first)) / hz / CONF_TAU_S)
    conf[last + 1:] = np.exp(-(np.arange(last + 1, len(xy)) - last) / hz / CONF_TAU_S)
    how[:first] = how[last + 1:] = "hold"
    for a, b in zip(o[:-1], o[1:]):
        if b - a <= 1:
            continue
        T = (b - a) / hz
        tau = (np.arange(a + 1, b) - a) / hz
        if mode == "linear":
            f = tau / T
            xy[a + 1:b] = xy[a] + f[:, None] * (xy[b] - xy[a]); kind = "linear"
        else:
            before = [i for i in range(a, max(-1, a - 5), -1) if obs[i]][::-1]
            after = [i for i in range(b, min(len(xy), b + 5)) if obs[i]]
            v0, v1 = edge_velocity(xy, before, hz), edge_velocity(xy, after, hz)
            xy[a + 1:b], kind = fill_gap(xy[a], v0, xy[b], v1, T, tau)
        conf[a + 1:b] = gap_confidence(tau, T)
        how[a + 1:b] = kind
    return xy, conf, how


WALL_MARGIN_MM = 206.0        # robot centre stays >= 0.9 x half of an 18" robot from the walls (S4/SG1)
GOAL_KEEPOUT_MM = 120.0       # robots wrap intakes round goals, so seen centres get close; 120 = through the goal
ROBOT_GAP_MM = 400.0          # two 18" robots can't have centres closer than this
VMAX_MM_S = float(__import__("os").environ.get("VEX_VMAX", 2300.0))   # fastest common V5 drives: 450-600 rpm on
                              # 2.75-3.25" wheels = 1.6-2.6 m/s
AMAX_MM_S2 = float(__import__("os").environ.get("VEX_AMAX", 8000.0))  # ~0 -> 2 m/s in 0.25 s


def _speed_clamp(p: np.ndarray, vmax_step: float) -> np.ndarray:
    out = p.copy()
    for i in range(1, len(out)):
        d = out[i] - out[i - 1]
        n = np.linalg.norm(d)
        if n > vmax_step:
            out[i] = out[i - 1] + d * (vmax_step / n)
    return out


def _accel_clamp(p: np.ndarray, dv_step: float) -> np.ndarray:
    """Limit the change of per-sample displacement (= acceleration) - removes lurches."""
    out = p.copy()
    for i in range(2, len(out)):
        v_prev = out[i - 1] - out[i - 2]
        v = out[i] - out[i - 1]
        dv = v - v_prev
        n = np.linalg.norm(dv)
        if n > dv_step:
            out[i] = out[i - 1] + v_prev + dv * (dv_step / n)
    return out


def enforce_physics(XY: np.ndarray, conf: np.ndarray, present: np.ndarray, hz: float = HZ, iters: int = 6) -> np.ndarray:
    """Make every path physically possible, for all robots together.

    XY [robots, samples, 2] mm, conf [robots, samples] 0..1 (1 = seen), present [robots, samples] bool.
    Repeats: keep inside the walls, out of the goals, robots from overlapping (the less certain robot
    moves more), and under the top speed (applied forward and backward in time, then averaged, so
    neither direction of travel is favoured). Seen positions are only nudged when they break a rule.
    """
    from .field import GOALS
    XY = XY.copy()
    R = len(XY)
    lim = FIELD_HALF - WALL_MARGIN_MM
    gxy = np.array([[g.x, g.y] for g in GOALS], float)
    step = VMAX_MM_S / hz
    dv = AMAX_MM_S2 / hz / hz
    def geometry():
        for a in range(R):                                # robots don't overlap
            for b in range(a + 1, R):
                both = present[a] & present[b]
                d = XY[b] - XY[a]
                n = np.linalg.norm(d, axis=1)
                bad = both & (n < ROBOT_GAP_MM)
                if not bad.any():
                    continue
                u = d[bad] / np.maximum(n[bad], 1e-6)[:, None]
                push = (ROBOT_GAP_MM - n[bad])[:, None]
                wa, wb = 1.05 - conf[a, bad], 1.05 - conf[b, bad]
                XY[a, bad] -= u * push * (wa / (wa + wb))[:, None]
                XY[b, bad] += u * push * (wb / (wa + wb))[:, None]
        N = XY.shape[1]
        for g in gxy:                                     # out of goals - on the side the path came from
            d = XY - g
            n = np.linalg.norm(d, axis=2)
            for r, i in zip(*np.nonzero(n < GOAL_KEEPOUT_MM)):
                lo, hi = max(0, i - 3), min(N - 1, i + 3)
                ref = 0.5 * (XY[r, lo] + XY[r, hi]) - g     # neighbours say which side it's passing on
                v = ref if np.linalg.norm(ref) > 30 else d[r, i]
                if np.linalg.norm(v) < 1e-3:
                    v = np.array([1.0, 0.0])
                XY[r, i] = g + v / np.linalg.norm(v) * GOAL_KEEPOUT_MM
        np.clip(XY, -lim, lim, out=XY)

    def kinematics():
        for r in range(R):                                # acceleration + top speed, both directions of time
            f = _accel_clamp(XY[r], dv)
            bk = _accel_clamp(XY[r][::-1], dv)[::-1]
            XY[r] = (f + bk) / 2
            f = _speed_clamp(XY[r], step)
            bk = _speed_clamp(XY[r][::-1], step)[::-1]
            XY[r] = (f + bk) / 2

    # geometry (walls, goals, no overlap) is the hard rule and goes last; speed/acceleration are
    # re-applied every round so what's left over after the final geometry pass is small
    for it in range(iters):
        geometry()
        kinematics()
    geometry()
    np.clip(XY, -lim, lim, out=XY)
    return XY


def time_grid(states: list[dict], t_begin: float, t_end: float):
    times = np.array([s["t"] for s in states])
    grid = np.round(np.arange(t_begin, min(t_end, times[-1]) + 1e-9, 1 / HZ), 2)
    return grid, [int(np.argmin(np.abs(times - g))) for g in grid]


def observed_series(states: list[dict], k: int, grid, near):
    """10 Hz raw positions of robot k and whether it was really seen at each sample."""
    xy = np.zeros((len(grid), 2)); obs = np.zeros(len(grid), bool)
    for gi, (g, j) in enumerate(zip(grid, near)):
        seen = [s for s in states[max(0, j - 3):j + 4]
                if abs(s["t"] - g) <= 0.07 and s["robots"][k]["obs"] and s["robots"][k]["x"] is not None]
        if seen:
            r = min(seen, key=lambda s: abs(s["t"] - g))["robots"][k]
            xy[gi] = (r["x"], r["y"]); obs[gi] = True
    return xy, obs


def build_robots(states: list[dict], roster: list[tuple[str, str]], t_begin: float, t_end: float,
                 H: np.ndarray, frame_size: tuple[int, int], mode: str = "two-way") -> list[dict]:
    W, Hh = frame_size
    grid, near = time_grid(states, t_begin, t_end)
    R, N = len(roster), len(grid)
    XY = np.zeros((R, N, 2)); CONF = np.zeros((R, N)); HOW = np.full((R, N), "", object)
    OBS = np.zeros((R, N), bool); PRESENT = np.zeros((R, N), bool)
    for k in range(R):
        xy, obs = observed_series(states, k, grid, near)
        if not obs.any():
            continue
        if mode != "linear":
            obs = drop_impossible_runs(xy, obs)
        xy = smooth_observed(despike(xy, obs), obs)
        xy, conf, how = fill_all_gaps(xy, obs, mode=mode)
        XY[k] = smooth(xy, sigma_s=0.1)                   # soften the joins between seen and filled
        CONF[k], HOW[k], OBS[k], PRESENT[k] = conf, how, obs, True
    if mode != "linear":
        XY = enforce_physics(XY, CONF, PRESENT)
    out = []
    for k, (team, alliance) in enumerate(roster):
        if not PRESENT[k].any():
            out.append({"id": k, "team": team, "alliance": alliance, "observed_pct": 0.0, "samples": []})
            continue
        xy = XY[k]
        hd = headings(xy)
        final = []
        for g, p, h, c, w, j in zip(grid, xy, hd, CONF[k], HOW[k], near):
            st = states[j]
            rec = {"t": float(g), "x": round(float(p[0])), "y": round(float(p[1])), "h": round(math.degrees(h), 1),
                   "status": "observed" if w == "observed" else "predicted", "c": round(float(c), 2),
                   "fill": None if w == "observed" else w, "fp": None}
            if st["shot"] >= OVERHEAD_MIN and st.get("w"):
                fp = footprint_px(H, np.array(st["w"]).reshape(2, 3), p[0], p[1], h)
                rec["fp"] = [round(float(v), 4) for q in fp for v in (q[0] / W, q[1] / Hh)]
            final.append(rec)
        out.append({"id": k, "team": team, "alliance": alliance,
                    "observed_pct": round(100 * float(OBS[k].mean()), 1), "samples": final})
    return out


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    adir = root / "data" / "analysis" / sys.argv[1]
    tracks = json.loads((adir / "tracks.json").read_text())
    states = json.loads((adir / "states.json").read_text())
    m = tracks["meta"]
    roster = [(r["team"], r["alliance"]) for r in tracks["robots"]]
    tracks["robots"] = build_robots(states, roster, m["t_begin"], m["t_end"], np.array(m["field_H"]),
                                    tuple(m["frame_size"]))
    (adir / "tracks.json").write_text(json.dumps(tracks, separators=(",", ":")))
    print("rebuilt", adir / "tracks.json")


if __name__ == "__main__":
    main()
