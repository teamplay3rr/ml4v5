"""Goal stacks over a match: read, filter, check, credit, score.

  python -m ml4v5.stacks <match> [--pins stacks_s5h] [--toggle-every 15]

Reads data/analysis/<match>/{dets.json.gz, calibration.json, tracks.json, official.json} and the video,
writes data/analysis/<match>/stacks.json. One pass over the cached (overhead) frames:

1. Goal boxes come from ONE detector pass on the calibration reference frame (goals don't move),
   moved into every frame with that frame's alignment warp. Each Goal gets its window (pins.crop_windows);
   the stack model (4 classes) reads every window, detections of overlapping windows are merged and
   assigned to the Goal whose stack column contains them.
2. A Goal is "clear" when no robot box covers its stack column. Per Goal, the state (visible red /
   blue / yellow Pin halves, Cups) is the rolling median of the last 1 s of clear readings; a new state
   is accepted only after it holds for 1 s of clear readings. Blocked stretches keep the last
   state and are reported as gaps.
3. Game-logic check: a change of more than 2 halves of one colour or 1 Cup at once is
   flagged ("multi") - one Pin is 2 halves, so bigger jumps mean several placements merged or a misread.
4. Credit: every change is credited to the robot with the best weighted score of distance to
   the Goal around the change, approach in the 2 s before, and a visit to its own Load Zone in the 8 s
   before; SG9: only the owning alliance may touch an alliance Goal. Confidence = margin to the runner-up.
5. Toggles are read every --toggle-every cached frames (~1 s) by the full detector (toggles the camera sees
   from behind, decided from the camera pose by camview.py, decoded with toggles.py), giving yellow-half
   ownership per Quadrant (SC5a); Midfield Goal yellow ownership from robots in the Midfield at 0:00 (SC5b, from
   tracks.json rules).
6. Score over time and at the end, compared with the official RobotEvents score; team stats.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import statistics
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

from .cache import load_cache, overhead_min
from .detect import Detector
from .field import GOALS, LOAD_ZONE_X, LOAD_ZONE_Y, QUADRANT_COLOR, TOGGLES, GoalKind, midfield_gap
from .jsonio import write_json, write_json_gz
from .pins import CROP, _overlap, crop_windows, merge
from .rules import period_of
from .toggles import PRE_START_S, START_WINDOW_S, ToggleView, back_view

ROOT = Path(__file__).resolve().parents[2]
KEYS = ("red", "blue", "yellow", "cups")
GOAL_NAMES = ("goal_center", "goal_neutral", "goal_red", "goal_blue")
PTS_HALF, PTS_YELLOW, PTS_MID, PTS_AUTO = 5, 10, 8, 12
STABLE_S = 1.0           # a new reading must hold this long (clear frames) to count
MEDIAN_S = 1.0           # rolling median window over clear readings
MIN_CLEAR = 4            # readings needed inside the median window
LZ_RECENT_S = 8.0
APPROACH_S = 2.0
CREDIT_WIN = (-3.0, 0.7)  # robots considered from 3 s before to 0.7 s after the change


# ----------------------------------------------------------------------------- geometry
def field_to_ref(H: np.ndarray, xy) -> np.ndarray:
    p = np.linalg.inv(H) @ np.array([xy[0], xy[1], 1.0])
    return p[:2] / p[2]


def warp_box(w6, box) -> np.ndarray:
    """Reference-frame box -> current frame (affine warp ref->cur from the cache)."""
    A = np.array(w6, float).reshape(2, 3)
    pts = np.array([[box[0], box[1]], [box[2], box[1]], [box[0], box[3]], [box[2], box[3]]])
    q = pts @ A[:, :2].T + A[:, 2]
    return np.array([q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()])


def column(box, win) -> np.ndarray:
    """Stack column of a Goal: a bit wider than its base, from the window top down to the base bottom."""
    w = box[2] - box[0]
    return np.array([box[0] - 0.3 * w, win[1], box[2] + 0.3 * w, box[3] + 0.08 * (box[3] - box[1])])


CHAIN_DX = 0.75      # a piece may sit this many goal-widths sideways from the one below it (leaning stacks)
CHAIN_GAP = 1.6      # ... and at most this many piece heights above it
CHAIN_SPACE = 1.0     # ... with at most one piece height of empty space between (one missed detection)
CHAIN_WIDTH = (0.75, 1.33)   # ... and about as wide (a piece of a stack further back looks smaller)


TALL_UP = 0.75          # a second window per Goal, this many window heights higher: tall stacks (6+ Pins) reach
                        # past the Goal window
PIN_CONF = float(os.environ.get("VEX_PIN_CONF", "0.3"))   # stack model score cut-off
MASK_SIDES = os.environ.get("VEX_MASK_SIDES", "0") == "1"   # grey everything sideways of the Goal's column (as trained)
MASK_MARGIN = float(os.environ.get("VEX_MASK_MARGIN", "0.12"))  # of the window width beside the column
MASK_UPPER = os.environ.get("VEX_MASK_UPPER", "1") == "1"       # also grey the tall-stack (upper) window
MASK_ONLY_UPPER = os.environ.get("VEX_MASK_ONLY_UPPER", "0") == "1"   # grey only the upper window


def stack_members(goal_boxes: dict, cols: dict, boxes: np.ndarray, tops: dict | None = None,
                  upper_only: np.ndarray | None = None) -> dict:
    """Which detected pieces belong to which Goal's stack -> {goal id: [box index]}.

    Start: the pieces in the Goal's straight stack column (`column`). Then the stack is followed upwards piece by
    piece: a piece counts when it sits above the top of the stack so far, close to it sideways (CHAIN_DX goal
    widths), touching it (at most CHAIN_SPACE piece heights of empty space: one missed detection) and about as wide.
    That keeps the top of a stack that leans in the image (goals near the edge of a wide-angle view look tilted) and
    of a stack taller than the Goal window (`tops`: how high, from the second window; else half a column height).
    `upper_only` marks pieces only the second, higher window found: they count only through the chain, never just
    for being in the column, so a piece lying on the floor behind the Goal is not taken.
    A piece reachable from two Goals goes to the one whose stack it continues most closely."""
    if not len(boxes):
        return {g: [] for g in goal_boxes}
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    bh = np.maximum(1e-6, boxes[:, 3] - boxes[:, 1])
    bw = np.maximum(1e-6, boxes[:, 2] - boxes[:, 0])
    up = upper_only if upper_only is not None else np.zeros(len(boxes), bool)
    claim: dict[int, tuple[float, str]] = {}            # piece -> (how far off its stack line, goal)
    cands: dict[int, dict[str, float]] = {}             # piece -> every Goal that has it in its stack (one_per_rung)
    for g, gb in goal_boxes.items():
        col = cols[g]
        gw = max(1e-6, gb[2] - gb[0])
        base = [i for i in range(len(boxes)) if not up[i] and col[0] <= cx[i] <= col[2] and col[1] <= cy[i] <= col[3]]
        members = {i: abs(cx[i] - (gb[0] + gb[2]) / 2) / gw for i in base}
        if members:
            top = min(members, key=lambda i: cy[i])
            limit = tops[g] if tops and g in tops else col[1] - 0.5 * (col[3] - col[1])
            for i in sorted(range(len(boxes)), key=lambda k: -cy[k]):
                if i in members or cy[i] >= cy[top] or cy[i] < limit:
                    continue
                off = abs(cx[i] - cx[top]) / gw
                h = max(bh[top], bh[i])
                touching = boxes[top, 1] - boxes[i, 3] <= CHAIN_SPACE * h
                same_size = CHAIN_WIDTH[0] <= bw[i] / bw[top] <= CHAIN_WIDTH[1]
                if off <= CHAIN_DX and touching and same_size and cy[top] - cy[i] <= CHAIN_GAP * h:
                    members[i] = off
                    top = i
        for i, off in members.items():
            cands.setdefault(i, {})[g] = off
            if i not in claim or off < claim[i][0]:
                claim[i] = (off, g)
    out = {g: [] for g in goal_boxes}
    for i, (_, g) in claim.items():
        out[g].append(i)
    if ONE_PER_RUNG:
        out = one_per_rung(out, cands, boxes)
    return out


ONE_PER_RUNG = os.environ.get("VEX_ONE_PER_RUNG", "1") == "1"
RUNG_OVERLAP = 0.5      # two pieces whose heights overlap this much (of the shorter) are at the same height ...
RUNG_APART = 0.6        # ... and side by side when their centres are this many piece widths apart


def one_per_rung(out: dict, cands: dict, boxes: np.ndarray) -> dict:
    """A stack has one piece per height. Two pieces of one Goal side by side at the same height mean a second stack
    behind it lines up with it in the picture (low far-side cameras: a Goal standing right behind another puts its
    Pin halves beside the front Goal's on the same rows, and both would be given to the front Goal). The piece
    farther from the Goal's own stack line goes to the next Goal that also had it in its stack (`cands`), else it
    is dropped. Stack line: a straight line x = a + b*y through the Goal's pieces that have no side-by-side partner
    (fewer than 2 of them: the median x of all its pieces)."""
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    bw = np.maximum(1e-6, boxes[:, 2] - boxes[:, 0])
    bh = np.maximum(1e-6, boxes[:, 3] - boxes[:, 1])

    def pairs(idx):
        p = []
        for a_ in range(len(idx)):
            for b_ in range(a_ + 1, len(idx)):
                i, j = idx[a_], idx[b_]
                ov = min(boxes[i, 3], boxes[j, 3]) - max(boxes[i, 1], boxes[j, 1])
                if ov >= RUNG_OVERLAP * min(bh[i], bh[j]) and abs(cx[i] - cx[j]) >= RUNG_APART * (bw[i] + bw[j]) / 2:
                    p.append((i, j))
        return p

    out = {g: list(v) for g, v in out.items()}
    for _ in range(3):                                   # a moved piece can make a new pair on its next Goal
        moved = False
        for g in list(out):
            pr = pairs(out[g])
            if not pr:
                continue
            paired = {k for p in pr for k in p}
            solo = [k for k in out[g] if k not in paired]
            if len(solo) >= 2 and np.ptp(cy[solo]) > 1.0:
                b, a = np.polyfit(cy[solo], cx[solo], 1)
                line = lambda k, a=a, b=b: a + b * cy[k]
            else:
                mx = float(np.median(cx[out[g]]))
                line = lambda k, mx=mx: mx
            for i, j in pr:
                if i not in out[g] or j not in out[g]:
                    continue
                far = i if abs(cx[i] - line(i)) / bw[i] > abs(cx[j] - line(j)) / bw[j] else j
                out[g].remove(far)
                alt = sorted((off, g2) for g2, off in cands.get(far, {}).items() if g2 != g)
                if alt:
                    out[alt[0][1]].append(far)
                moved = True
        if not moved:
            break
    return out


def column_members(goal_boxes: dict, cols: dict, boxes: np.ndarray) -> dict:
    """The simpler rule (straight column + following a leaning stack upwards, no connection to the Goal needed),
    used for counting the labelled crops: inside a crop the Goal's box is only
    estimated, so requiring each stack to connect to it would drop labelled pieces. -> {goal id: [box index]}.

    Start: the pieces in the Goal's straight stack column (`column`). Then the stack is followed upwards piece by
    piece: a piece counts when it sits above the top of the stack so far, close to it sideways (CHAIN_DX goal
    widths) and without a gap (CHAIN_GAP piece heights). That keeps the top of a stack that leans in the image
    (goals near the edge of a wide-angle view look tilted), which the straight column cut off. A piece reachable
    from two Goals goes to the one whose stack it continues most closely."""
    if not len(boxes):
        return {g: [] for g in goal_boxes}
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    bh = np.maximum(1e-6, boxes[:, 3] - boxes[:, 1])
    claim: dict[int, tuple[float, str]] = {}            # piece -> (how far off its stack line, goal)
    for g, gb in goal_boxes.items():
        col = cols[g]
        gw = max(1e-6, gb[2] - gb[0])
        base = [i for i in range(len(boxes)) if col[0] <= cx[i] <= col[2] and col[1] <= cy[i] <= col[3]]
        members = {i: abs(cx[i] - (gb[0] + gb[2]) / 2) / gw for i in base}
        if members:
            top = min(members, key=lambda i: cy[i])
            for i in sorted(range(len(boxes)), key=lambda k: -cy[k]):
                if i in members or cy[i] >= cy[top] or cy[i] < col[1] - 0.5 * (col[3] - col[1]):
                    continue
                off = abs(cx[i] - cx[top]) / gw
                if off <= CHAIN_DX and cy[top] - cy[i] <= CHAIN_GAP * max(bh[top], bh[i]):
                    members[i] = off
                    top = i
        for i, off in members.items():
            if i not in claim or off < claim[i][0]:
                claim[i] = (off, g)
    out = {g: [] for g in goal_boxes}
    for i, (_, g) in claim.items():
        out[g].append(i)
    return out

def overlap_frac(a, b) -> float:
    """Share of rectangle a covered by rectangle b."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return iw * ih / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))


# ----------------------------------------------------------------------------- reading
def reference_goals(det: Detector, frame, H) -> dict[str, np.ndarray]:
    """Goal boxes on the reference frame, matched to Goal ids by their projected base position."""
    d = det(frame)
    boxes = [(det.names[int(c)], b) for b, c, s in zip(d.xyxy, d.cls, d.conf) if det.names[int(c)] in GOAL_NAMES and s > 0.3]
    out, sizes = {}, []
    for g in GOALS:
        p = field_to_ref(H, (g.x, g.y))
        best = min(boxes, key=lambda nb: math.hypot((nb[1][0] + nb[1][2]) / 2 - p[0], nb[1][3] - p[1]), default=None)
        if best is not None:
            b = best[1]; dist = math.hypot((b[0] + b[2]) / 2 - p[0], b[3] - p[1])
            if dist < 1.5 * max(b[2] - b[0], b[3] - b[1]):
                out[g.id] = np.array(b, float); sizes.append((b[2] - b[0], b[3] - b[1]))
    if sizes:                                   # a goal the detector missed: projected base + median size
        mw, mh = np.median(np.array(sizes), 0)
        for g in GOALS:
            if g.id not in out:
                p = field_to_ref(H, (g.x, g.y))
                out[g.id] = np.array([p[0] - mw / 2, p[1] - mh, p[0] + mw / 2, p[1]])
    return out


def read_frame(pins: Detector, frame, goal_boxes: dict[str, np.ndarray], robots: list) -> dict[str, dict]:
    """Per Goal: counts of the 4 classes in its stack column (or None if a robot blocks it)."""
    Hh, W = frame.shape[:2]
    ids = list(goal_boxes)
    wins = crop_windows([("goal_neutral", tuple(goal_boxes[i])) for i in ids], W, Hh)
    upper = [(x0, max(0.0, y0 - TALL_UP * s_), s_) for x0, y0, s_ in wins if y0 > 1.0] if TALL_UP > 0 else []
    B, S, C, X, U = [], [], [], [], []
    wl = wins + upper
    win_goal = ids + [i for i, (x0, y0, s_) in zip(ids, wins) if y0 > 1.0] if TALL_UP > 0 else list(ids)
    crops = []
    for (x0, y0, s), gid in zip(wl, win_goal):
        sq = frame[int(y0):int(y0 + s), int(x0):int(x0 + s)]
        is_base = len(crops) < len(wins)
        if MASK_SIDES and (MASK_UPPER or is_base) and not (MASK_ONLY_UPPER and is_base):
            # the training crops have everything sideways of the labelled stack painted grey; a full window can
            # make the model see Pin halves in an empty clear Cup top
            sq = sq.copy()
            gb = goal_boxes[gid]; gw = gb[2] - gb[0]
            a = int(max(0, gb[0] - 0.3 * gw - MASK_MARGIN * s - x0)); b = int(min(sq.shape[1], gb[2] + 0.3 * gw + MASK_MARGIN * s - x0))
            sq[:, :max(0, a)] = 114
            sq[:, max(0, b):] = 114
        crops.append(cv2.resize(sq, (CROP, CROP), interpolation=cv2.INTER_CUBIC))
    # all windows of the frame in one call when the model takes a batch (a batch-1 model and a
    # plain callable run crop by crop)
    dets = pins.batch(crops) if hasattr(pins, "batch") else [pins(c) for c in crops]
    for n_win, ((x0, y0, s), d) in enumerate(zip(wl, dets)):
        if not len(d):
            continue
        bc = d.xyxy
        edge = 3.0
        cut = (((bc[:, 0] < edge) & (x0 > 0)) | ((bc[:, 1] < edge) & (y0 > 0))
               | ((bc[:, 2] > CROP - edge) & (x0 + s < W - 1)) | ((bc[:, 3] > CROP - edge) & (y0 + s < Hh - 1)))
        B.append(bc * (s / CROP) + [x0, y0, x0, y0]); S.append(d.conf); C.append(d.cls); X.append(cut)
        U.append(np.full(len(bc), n_win >= len(wins)))
    out = {}
    cols = {i: column(goal_boxes[i], (w[0], w[1], w[0] + w[2], w[1] + w[2])) for i, w in zip(ids, wins)}
    blocked = {i: any(overlap_frac(cols[i], r) > 0.25 or overlap_frac(goal_boxes[i], r) > 0.5 for r in robots) for i in ids}
    counts = {i: [0, 0, 0, 0] for i in ids}
    boxes = {i: [] for i in ids}
    if B:
        B, S, C, X, U = np.vstack(B), np.concatenate(S), np.concatenate(C), np.concatenate(X), np.concatenate(U)
        k = merge(B, S, C, X)
        Bk, Sk, Ck = B[k], S[k], C[k]
        # a kept box from the upper window that a Goal window also saw is an ordinary piece
        base_boxes = B[~U]
        upper_only = np.array([bool(U[j]) and not (len(base_boxes) and (_overlap(B[j], base_boxes)[1] >= 0.6).any()) for j in k], bool)
        tops = {i: max(0.0, w[1] - TALL_UP * w[2]) for i, w in zip(ids, wins)} if TALL_UP > 0 else None
        for g, idx in stack_members({i: goal_boxes[i] for i in ids}, cols, Bk, tops, upper_only).items():
            for j in sorted(idx):
                counts[g][int(Ck[j])] += 1
                boxes[g].append([round(float(v), 1) for v in Bk[j]] + [int(Ck[j]), round(float(Sk[j]), 2)])
    for i, (x0, y0, s_) in zip(ids, wins):
        area = (max(0.0, x0), max(0.0, y0 - TALL_UP * s_ if TALL_UP > 0 and y0 > 1.0 else y0), min(float(W), x0 + s_),
                min(float(Hh), y0 + s_))
        out[i] = {"counts": counts[i], "blocked": blocked[i], "boxes": boxes[i], "top_hidden": bool(top_hidden(boxes[i], area))}
    return out


def top_hidden(boxes: list, area: tuple[float, float, float, float]) -> bool:
    """Can the top of this stack be outside what the reader sees?
    area = the reader's window for this Goal plus the tall-stack window above it, inside the frame. True when the
    top piece touches the edge of that area, or the line of the stack (bottom piece -> top piece) leaves the area
    through its left or right side before reaching its top: a leaning stack runs out of the window and its upper
    pieces are not counted. Dark or flat areas above the top piece are not a sign:
    black curtains and plain carpet look like that."""
    if not boxes:
        return False
    ax0, ay0, ax1, ay1 = area
    b = np.array([x[:4] for x in boxes], float)
    top = b[int(np.argmin(b[:, 1]))]
    bot = b[int(np.argmax(b[:, 3]))]
    if top[0] <= ax0 + 2 or top[1] <= ay0 + 2 or top[2] >= ax1 - 3:
        return True
    wb = max(2.0, top[2] - top[0])
    cy_t, cy_b = (top[1] + top[3]) / 2, (bot[1] + bot[3]) / 2
    if len(b) < 2 or cy_b - cy_t < 1.0:
        return False
    slope = ((top[0] + top[2]) / 2 - (bot[0] + bot[2]) / 2) / (cy_b - cy_t)      # px sideways per px up
    x_at_top = (top[0] + top[2]) / 2 + slope * (cy_t - ay0)
    return bool(x_at_top - wb / 2 < ax0 or x_at_top + wb / 2 > ax1)


def hold_hidden_tops(rows: list, hidden: set) -> tuple[list, int]:
    """Readings taken while the top of the stack was cut off are a lower bound: one that shows fewer scoring
    halves than the last fully visible reading becomes "not seen" (None), so the filter keeps that count.
    -> (rows, how many were dropped)."""
    out, last, n = [], None, 0
    for t, c in rows:
        if c is not None and t in hidden:
            if last is not None and any(c[k] < last[k] for k in range(3)):
                out.append((t, None)); n += 1
                continue
        elif c is not None:
            last = c
        out.append((t, c))
    return out, n


def read_toggles(det: Detector, frame, toggle_px: dict[str, np.ndarray]) -> dict[str, str]:
    d = det(frame)
    seen = {}
    for b, c, s in zip(d.xyxy, d.cls, d.conf):
        n = det.names[int(c)]
        if not n.startswith("toggle") or s < 0.35:
            continue
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        tid = min(toggle_px, key=lambda k: math.hypot(cx - toggle_px[k][0], cy - toggle_px[k][1]))
        if math.hypot(cx - toggle_px[tid][0], cy - toggle_px[tid][1]) < 0.18 * frame.shape[1]:
            if tid not in seen or s > seen[tid][1]:
                seen[tid] = (n.split("_")[1], float(s))
    return {k: v[0] for k, v in seen.items()}


# ----------------------------------------------------------------------------- filtering
def filter_goal(readings: list[tuple[float, list | None]]) -> tuple[list[dict], list[list[float]]]:
    """readings: [(t, counts or None when blocked)] -> stable states [{t, red, blue, yellow, cups}] + gaps."""
    # Readings come in time order, so a deque that drops what fell out of the window and one np.median over axis 0
    # give the states and gaps without rebuilding the window from every clear reading (O(n^2)).
    states, gaps = [], []
    win: deque = deque()
    cand, cand_t, gap0 = None, 0.0, None
    cur = None
    for t, c in readings:
        if c is None:
            gap0 = t if gap0 is None else gap0
            continue
        if gap0 is not None:
            if t - float(gap0) > 0.4:
                gaps.append([round(float(gap0), 2), round(t, 2)])
            gap0 = None
        win.append((t, c))
        while win[0][0] < t - MEDIAN_S:
            win.popleft()
        if len(win) < MIN_CLEAR:
            continue
        med = tuple(int(round(float(v))) for v in np.median(np.array([cc for _, cc in win], float), axis=0))
        if cur is None:
            cur = med
            states.append({"t": round(t, 2), **dict(zip(KEYS, med))})
            continue
        if med == cur:
            cand = None
            continue
        if cand != med:
            cand, cand_t = med, t
            continue
        if t - cand_t >= STABLE_S:
            cur = med
            states.append({"t": round(cand_t, 2), **dict(zip(KEYS, med))})
            cand = None
    if gap0 is not None and readings and readings[-1][0] - float(gap0) > 0.4:
        gaps.append([round(gap0, 2), round(readings[-1][0], 2)])
    return states, gaps


RECOVER_S = 8.0          # a drop that comes back within this long was a missed piece, not a removal


def drop_dips(states: list[dict], recover_s: float = RECOVER_S) -> tuple[list[dict], int]:
    """Removes dips: a colour/cup count that drops and is back (>= before) within `recover_s` was a piece the
    reader missed for a moment (hidden by a robot arm, blur), not a removal and re-add. The match is processed
    after the fact, so the reader can look ahead. Other changes during the dip are kept. -> (states, dips removed)."""
    st = [dict(x) for x in states]
    n = 0
    i = 1
    while i < len(st):
        prev, cur = st[i - 1], st[i]
        dipped = [k for k in KEYS if cur[k] < prev[k]]
        back = next((j for j in range(i, len(st)) if st[j]["t"] - cur["t"] <= recover_s
                     and all(st[j][k] >= prev[k] for k in dipped)), None) if dipped else None
        if back is None:
            i += 1
            continue
        for j in range(i, back):
            for k in dipped:
                st[j][k] = max(st[j][k], prev[k])
        n += 1
        out = [st[0]]                                   # drop states that became equal to the one before
        for x in st[1:]:
            if any(x[k] != out[-1][k] for k in KEYS):
                out.append(x)
        st = out
        i = max(1, i - 1)
    return st, n


START_GRACE_S = 1.5     # a goal first read later than this after the start was hidden at the start
# What a Goal holds at 0:00 (field setup as seen on video): Neutral Goals 1 yellow, Alliance Goals empty
# (teams' preloads can add a yellow before the start), the Center Goal varies.
SETUP = {GoalKind.NEUTRAL: {"red": 0, "blue": 0, "yellow": 1, "cups": 0},
         GoalKind.ALLIANCE: {"red": 0, "blue": 0, "yellow": 0, "cups": 0},
         GoalKind.CENTER: {"red": 0, "blue": 0, "yellow": 1, "cups": 0}}


def hidden_start(states: list[dict], kind, t_start: float) -> tuple[list[dict], bool]:
    """A Goal hidden at the start (first clear reading seconds into auto) shows its auto scoring as if it were the
    field setup. Then the setup state is put at the start, so what is beyond it becomes a normal change event at
    the first reading, credited to the robot that was at the Goal. -> (states, True if a setup state was added)."""
    if not states or states[0]["t"] <= t_start + START_GRACE_S:
        return states, False
    first, base = states[0], SETUP[kind]
    setup = {k: min(base[k], first[k]) for k in KEYS}
    if all(setup[k] == first[k] for k in KEYS):
        return states, False
    return [{"t": round(t_start, 2), **setup}] + states, True


# Field setup lock: every match starts from SETUP (Neutral + Center Goals one yellow, Alliance Goals empty: no
# preloads on Goals). The reader's first readings used to be taken as the start (24 of 72 Goals wrong 1 s in on 8
# test matches: phantom red + blue Pins on the Center Goal, a phantom Cup, missing setup yellows).
SETUP_LOCK = os.environ.get("VEX_SETUP_LOCK", "1") != "0"
SETUP_SETTLE_S = 1.0    # nothing can be scored this soon after the start: readings before it are the setup
AT_GOAL_MM = 600        # a robot centre this close to the Goal (around the change, CREDIT_WIN) = a robot at the Goal.
                        # On 8 test matches real auto scores came at 124-470 mm, phantoms at 614-1165 mm.


def nearest_robot_mm(t: float, gaps: list, goal, robots: list) -> float:
    """Closest any robot centre came to the Goal around a change at t (same window as credit())."""
    gp = [g for g in gaps if g[1] <= t + 0.2 and g[1] >= t - 3.5]
    t_ref = gp[-1][0] + 0.5 * (gp[-1][1] - gp[-1][0]) if gp else t
    best = math.inf
    for r in robots:
        for s in track_at(r["samples"], t_ref + CREDIT_WIN[0], t + CREDIT_WIN[1]):
            best = min(best, math.hypot(s["x"] - goal.x, s["y"] - goal.y))
    return best


def lock_setup(states: list[dict], gaps: list, goal, robots: list, t_start: float, t_auto_end: float,
               t_begin: float | None = None) -> tuple[list[dict], bool, list[dict]]:
    """Start every Goal from the field setup and keep the reader's misreads out of it.
      - the state before the start and in the first SETUP_SETTLE_S s is SETUP, whatever was read;
      - during auto a change counts only with a robot at the Goal (nearest_robot_mm <= AT_GOAL_MM);
      - all match long, taking a setup yellow off needs a robot at the Goal (legal but very rare).
    A rejected change is dropped; later readings are compared with the last kept state.
    -> (states, hidden at the start, rejected changes [{t, state, nearest_mm}])."""
    base = SETUP[goal.kind]
    hid = not states or states[0]["t"] > t_start + START_GRACE_S
    t0 = min([t_start] + ([states[0]["t"]] if states else []) + ([t_begin] if t_begin is not None else []))
    out, rejected = [{"t": round(t0, 2), **base}], []
    for i, s in enumerate(states):
        if s["t"] < t_start + SETUP_SETTLE_S:
            continue
        cur = out[-1]
        if all(s[k] == cur[k] for k in KEYS):
            continue
        took = [k for k in KEYS if s[k] < cur[k] and s[k] < base[k]]
        if took and any(all(x[k] >= base[k] for k in took) for x in states[i + 1:]):
            # a setup piece "taken off" that is back later was hidden, not removed (removing one is very rare;
            # moa_q62 left neutral read empty 4.7-27.6 s behind a robot)
            s = {**s, **{k: base[k] for k in took}}
            if all(s[k] == cur[k] for k in KEYS):
                continue
            took = []
        if s["t"] <= t_auto_end or took:
            near = nearest_robot_mm(s["t"], gaps, goal, robots)
            if near > AT_GOAL_MM:
                rejected.append({"t": s["t"], "state": {k: s[k] for k in KEYS},
                                 "nearest_mm": None if math.isinf(near) else round(near)})
                continue
        out.append(dict(s))
    return out, hid, rejected


def state_at(states: list[dict], t: float) -> dict:
    s = {k: 0 for k in KEYS}
    for st in states:
        if st["t"] <= t:
            s = st
        else:
            break
    return {k: s[k] for k in KEYS}


# ----------------------------------------------------------------------------- credit
def in_own_lz(x, y, alliance) -> bool:
    return abs(x) >= LOAD_ZONE_X - 229 and abs(y) >= LOAD_ZONE_Y - 229 and ((x < 0) == (alliance == "red"))


def track_at(samples, t0, t1):
    return [s for s in samples if t0 <= s["t"] <= t1]


def credit(event, goal, robots, names_at) -> dict:
    t = event["t"]
    gaps = [g for g in event.get("_gaps", []) if g[1] <= t + 0.2 and g[1] >= t - 3.5]
    t_ref = gaps[-1][0] + 0.5 * (gaps[-1][1] - gaps[-1][0]) if gaps else t   # the robot was in front of the goal
    cands = []
    for ri, r in enumerate(robots):
        win = track_at(r["samples"], t_ref + CREDIT_WIN[0], t + CREDIT_WIN[1])
        if not win:
            continue
        d = [math.hypot(s["x"] - goal.x, s["y"] - goal.y) for s in win]
        k = int(np.argmin(d)); dmin = d[k]
        s_dist = float(np.clip(1 - (dmin - 450) / 600, 0, 1))          # touching the goal ~ 330-450 mm centre distance
        before = track_at(r["samples"], win[k]["t"] - APPROACH_S, win[k]["t"])
        s_app = float(np.clip((math.hypot(before[0]["x"] - goal.x, before[0]["y"] - goal.y) - dmin) / 400, 0, 1)) if before else 0.0
        lz = track_at(r["samples"], t - LZ_RECENT_S, t)
        s_lz = 1.0 if any(in_own_lz(s["x"], s["y"], r["alliance"]) for s in lz) else 0.0
        score = 0.6 * s_dist + 0.25 * s_app + 0.15 * s_lz
        if goal.kind is GoalKind.ALLIANCE and goal.color.value != r["alliance"]:
            score *= 0.15                                                  # SG9: may not touch the other alliance's goal
        d_ = event["delta"]
        own = d_["red"] if r["alliance"] == "red" else d_["blue"]
        other = d_["blue"] if r["alliance"] == "red" else d_["red"]
        if other > 0 and own <= 0:
            score *= 0.5                                                   # adding the opponent's colour is unusual
        cands.append({"robot": ri, "team": names_at(ri, t), "score": round(score, 3), "dist_mm": round(dmin),
                      "approach": round(s_app, 2), "load_zone": bool(s_lz)})
    cands.sort(key=lambda c: -c["score"])
    if not cands or cands[0]["score"] < 0.15:
        return {"robot": None, "team": None, "conf": 0.0, "cands": cands[:3], "low": True}
    best = cands[0]; second = cands[1]["score"] if len(cands) > 1 else 0.0
    conf = round((best["score"] - second) / max(best["score"], 1e-9), 2)
    return {"robot": best["robot"], "team": best["team"], "conf": conf, "cands": cands[:3],
            "low": conf < 0.3 or best["score"] < 0.35}


# ----------------------------------------------------------------------------- scoring
def owner_of(goal, toggles_at_t: dict[str, str], midfield: dict[str, int], end: bool) -> str | None:
    if goal.kind is GoalKind.CENTER:
        if not end:
            return None
        r, b = midfield.get("red", 0), midfield.get("blue", 0)
        return None if r == b else ("red" if r > b else "blue")
    st = toggles_at_t.get(goal.quadrant, "yellow")
    return st if st in ("red", "blue") else None


def score_state(goal_states: dict[str, dict], toggles: dict[str, str], midfield: dict[str, int], end: bool) -> dict:
    out = {"red": {"halves": 0, "yellow": 0, "midfield": 0}, "blue": {"halves": 0, "yellow": 0, "midfield": 0}}
    for g in GOALS:
        s = goal_states[g.id]
        out["red"]["halves"] += PTS_HALF * s["red"]
        out["blue"]["halves"] += PTS_HALF * s["blue"]
        o = owner_of(g, toggles, midfield, end)
        if o:
            out[o]["yellow"] += PTS_YELLOW * s["yellow"]
    if end:
        for a in ("red", "blue"):
            out[a]["midfield"] = PTS_MID * midfield.get(a, 0)
    return out


def auto_bonus_of(red: int, blue: int) -> dict[str, int]:
    """Autonomous Bonus: 12 to the alliance ahead after auto, 6 each on a tie."""
    if red == blue:
        return {"red": PTS_AUTO // 2, "blue": PTS_AUTO // 2}
    return {"red": PTS_AUTO if red > blue else 0, "blue": PTS_AUTO if blue > red else 0}


def toggle_state_at(series: dict[str, list], t: float, window: float = 2.0) -> dict[str, str]:
    """Majority decoded state per toggle over the readings in [t - window, t] (yellow if none)."""
    out = {}
    for q, rows in series.items():
        votes = [s for tt, s in rows if t - window <= tt <= t]
        if not votes:
            earlier = [s for tt, s in rows if tt <= t]
            votes = earlier[-1:]
        out[q] = Counter(votes).most_common(1)[0][0] if votes else "yellow"
    return out


PAUSE_MIN_S = 3.0       # a pause between auto and driver control at least this long is read for the auto result
PAUSE_MIN_READS = 5
AFTER_PAUSE_S = 2.0     # a goal hidden all pause: its first clear view this soon after driver control starts


def pause_state(readings: list, t_auto: float, t_driver: float, fallback: dict) -> tuple[dict, str]:
    """A Goal's count at the end of autonomous, read in the pause before driver control.

    Robots are disabled in the pause, so nothing changes: the most common clear reading over the pause is the
    auto result, including pieces placed in the last second of auto (which the 1 s filter puts after 0:15) and
    pieces a robot hid at 0:15 and then the view of them cleared. Without a pause (or too few clear readings, a robot
    parked in front for the whole pause) the filtered state at 0:15 is used. -> (counts, how)."""
    if t_driver - t_auto < PAUSE_MIN_S:
        return fallback, "no pause in the video: state at 0:15"
    clear = [tuple(c) for t, c in readings if t_auto + 0.5 <= t <= t_driver - 0.3 and c is not None]
    if len(clear) >= PAUSE_MIN_READS:
        best = Counter(clear).most_common(1)[0]
        return dict(zip(KEYS, best[0])), f"pause: {best[1]} of {len(clear)} readings"
    # a robot parked in front all pause (usually the one that scored there in auto): it drives off when driver
    # control starts and the goal shows its auto result before anyone can add to it
    after = [tuple(c) for t, c in readings if t_driver <= t <= t_driver + AFTER_PAUSE_S and c is not None]
    if len(after) >= 3:
        best = Counter(after).most_common(1)[0]
        return dict(zip(KEYS, best[0])), f"hidden in the pause; first {AFTER_PAUSE_S:.0f} s of driver control: {best[1]} of {len(after)} readings"
    return fallback, f"hidden in the pause and after ({len(clear)} + {len(after)} clear readings): state at 0:15"


SETTLE_S = 3.0           # toggles are read on every frame this long either side of the end of auto / the match
SETTLE_RUN = 3          # ... and the state is the last one read this many times in a row


def settled_toggles(series: dict[str, list], t: float, until: float | None = None) -> tuple[dict[str, str], dict[str, dict]]:
    """The toggle states that count at a period end `t` (end of auto, end of the match) -> (states, how).

    The referees score the field after the buzzer, so a toggle flipped in the last moment counts. Around `t` the
    toggles are read on every frame (run()), and the state is the last one read SETTLE_RUN times in a row in
    [t - SETTLE_S, until] (until = the start of driver control after auto, or t + SETTLE_S), which includes the
    frames after the buzzer when the video has them. Single misreads (a robot passing in front) never win.
    Falls back to the 2 s majority before `t` when there are not enough readings."""
    end = until if until is not None else t + SETTLE_S
    fallback = toggle_state_at(series, t)
    earlier = toggle_state_at(series, t - SETTLE_S)      # what it was before the last seconds (for changed_at_end)
    out, how = {}, {}
    for q, rows in series.items():
        win = [(tt, c) for tt, c in rows if t - SETTLE_S <= tt <= end]
        state, at, run_n, best = None, None, 0, None
        for i, (tt, c) in enumerate(win):
            run_n = run_n + 1 if i and c == win[i - 1][1] else 1
            if run_n >= SETTLE_RUN:
                best = (c, win[i - run_n + 1][0])
        if win and best and win[-1][1] != best[0] and run_n < SETTLE_RUN:
            # the video stops right after a different colour appeared: maybe a last-moment flip, maybe a robot in
            # front. Take the new state and flag it (referees can score a flip that the video shows only in its
            # last frame).
            how[q] = {"unconfirmed_at_video_end": f"{best[0]} -> {win[-1][1]} in the last {run_n} frame(s)",
                      "taken_from_video_end": True}
            best = (win[-1][1], win[len(win) - run_n][0])
        if best:
            state, at = best
            out[q] = state
            before = earlier.get(q)
            how[q] = {**how.get(q, {}), "state": state, "since": round(at, 2), "reads": len(win),
                      **({"changed_at_end": f"{before} -> {state}"} if before and before != state else {})}
        else:
            out[q] = fallback.get(q, "yellow")
            how[q] = {"state": out[q], "reads": len(win), "fallback": "2 s majority"}
    return out, how


# ----------------------------------------------------------------------------- end of the match
FLIP_S = 2.0            # a Toggle whose final state began this close to the buzzer (or after it) was a late flip
TOGGLE_FLAG_MM = 600    # robot centre this close to a Toggle after the buzzer: it may be touching it (SC4b), flagged


def uncertain_items(final_states, final_toggles, final_how, mid, auto_bonus, robots, t_end, video_end) -> list[dict]:
    """What the video cannot settle about the final score, with how many points each would swing. The score keeps
    the reading; the replay lists these.

    toggle_flip:  the Toggle's final state began in the last FLIP_S s or after the buzzer (the referees may score
                  the state before it).
    toggle_touch: a robot's centre stays within TOGGLE_FLAG_MM of a set Toggle after the buzzer; if it touches the
                  Toggle, the Toggle is neutral (SC4b).
    """
    def total(tg):
        sc = score_state(final_states, tg, mid, end=True)
        return {a: sum(sc[a].values()) + auto_bonus[a] for a in ("red", "blue")}

    base = total(final_toggles)
    out = []
    for q, how in final_how.items():
        st, since = how.get("state"), how.get("since")
        before = (how.get("changed_at_end") or "").split(" -> ")[0] or None
        if how.get("taken_from_video_end"):
            before = how["unconfirmed_at_video_end"].split(" -> ")[0]
        if not before or before == st or since is None or since < t_end - FLIP_S:
            continue
        alt = total({**final_toggles, q: before})
        out.append({"kind": "toggle_flip", "toggle": q, "from": before, "to": st, "at": round(since - t_end, 1),
                    "frames_only_at_video_end": bool(how.get("taken_from_video_end")),
                    "if_not": alt, "swing": {a: alt[a] - base[a] for a in alt}})
    t1 = min(t_end + 2.0, max(video_end, t_end))
    for tg in TOGGLES:
        if final_toggles.get(tg.quadrant) not in ("red", "blue"):
            continue
        near = []
        for r in robots:
            pts = [s_ for s_ in r["samples"] if t_end - 0.5 <= s_["t"] <= t1]
            if not pts:
                continue
            d = statistics.median(math.hypot(s_["x"] - tg.x, s_["y"] - tg.y) for s_ in pts)
            if d <= TOGGLE_FLAG_MM:
                near.append((d, r["team"], r["alliance"]))
        if near:
            d, team, ally = min(near)
            alt = total({**final_toggles, tg.quadrant: "yellow"})
            out.append({"kind": "toggle_touch", "toggle": tg.quadrant, "team": team, "alliance": ally,
                        "distance_mm": round(d), "if_not": alt, "swing": {a: alt[a] - base[a] for a in alt}})
    return out


# Colour flicker = a Cup sitting opaque half DOWN on a Goal (over the setup Pin: SC3, that Pin half is hidden and
# scores 0). The model has only been trained on Cups the other way up and reads the empty clear top as a Pin half,
# switching between colours. A real Pin keeps its colour, so: among the clear readings with the same number of
# halves as the reader's state, the share that also has the same colours. Below FLICKER_AGREE the goal is flagged
# only: the score keeps the reading; the replay lists it.
FLICKER_AGREE = 0.65
FLICKER_EVENT_S = 10.0
FLICKER_END_S = 15.0
FLICKER_MIN_N = 8


def colour_agreement(readings: list, t0: float, t1: float, comp: tuple) -> tuple[float | None, int, tuple | None]:
    """Share of clear readings in [t0, t1] with as many Pin halves as `comp` (red, blue, yellow) that also have its
    colours -> (share or None when fewer than FLICKER_MIN_N, n, the most read other composition)."""
    tot = sum(comp)
    same = [tuple(int(x) for x in c[:3]) for t, c in readings if t0 <= t <= t1 and c is not None and sum(c[:3]) == tot]
    if len(same) < FLICKER_MIN_N:
        return None, len(same), None
    other = Counter(r for r in same if r != comp).most_common(1)
    return sum(r == comp for r in same) / len(same), len(same), (other[0][0] if other else None)


def flicker_items(final_states: dict, readings: dict, t_end: float, final_toggles, mid, auto_bonus) -> list[dict]:
    """uncertain kind "pin_flicker": a Goal whose final halves keep changing colour in the last FLICKER_END_S s,
    with the score if only the halves both colours agree on are there."""
    def total(st):
        sc = score_state(st, final_toggles, mid, end=True)
        return {a: sum(sc[a].values()) + auto_bonus[a] for a in ("red", "blue")}

    base, out = total(final_states), []
    for gid, st in final_states.items():
        comp = (st["red"], st["blue"], st["yellow"])
        if not sum(comp):
            continue
        agree, n, other = colour_agreement(readings[gid], t_end - FLICKER_END_S, t_end + 2.0, comp)
        if agree is None or agree >= FLICKER_AGREE or other is None:
            continue
        alt_st = {**st, **{k: min(st[k], other[i]) for i, k in enumerate(("red", "blue", "yellow"))}}
        alt = total({**final_states, gid: alt_st})
        out.append({"kind": "pin_flicker", "goal": gid, "agree": round(agree, 2), "readings": n,
                    "read": dict(zip(("red", "blue", "yellow"), comp)), "also_read": dict(zip(("red", "blue", "yellow"), other)),
                    "if_not": alt, "swing": {a: alt[a] - base[a] for a in alt}})
    return out


HIDDEN_END_S = 1.0      # a goal with no clear reading from this long before the buzzer to the end of the video
MID_BORDER_MM = 150     # robots this close to the Midfield line may be in or out (tracking error)
MAX_HIDDEN_PIECES = 3   # per goal hidden at the end
MAX_COST = 4
# The reconciliation below tries what the video leaves open. Its search grows very fast with the number of goals
# hidden at the buzzer, and it runs inside finish() - so on every stacks run, every rescore and every confirm.
# Past this many hidden goals it reports that it could not check instead.
MAX_HIDDEN_GOALS = 6


def _piece_combos(opts_by_goal: list[list[tuple]], max_pieces: int):
    """Every choice of one option per goal whose total length stays within the budget.

    Depth-first with the budget subtracted BEFORE recursing, so nothing over budget is ever built (a plain
    itertools.product would walk the whole cartesian product before the cost check could reject a tuple).
    """
    def walk(i: int, left: int, acc: list):
        if i == len(opts_by_goal):
            yield tuple(acc)
            return
        for opt in opts_by_goal[i]:
            if len(opt) <= left:
                acc.append(opt)
                yield from walk(i + 1, left - len(opt), acc)
                acc.pop()

    yield from walk(0, max_pieces, [])
END_MIN_READS = 5


def after_buzzer(states: list[dict], readings: list, t_end: float, video_end: float) -> tuple[list[dict], bool]:
    """Robots are disabled after the buzzer and the referees score what is there then: when the video shows the
    goal clearly after the buzzer, its most common reading there is the final state. A
    difference to the filtered state becomes a change at the buzzer (credited like any other). -> (states, changed)."""
    clear = [tuple(c) for t, c in readings if t_end + 0.2 <= t <= video_end and c is not None]
    if len(clear) < END_MIN_READS:
        return states, False
    seen = dict(zip(KEYS, Counter(clear).most_common(1)[0][0]))
    now = state_at(states, t_end + 1.0)
    if all(seen[k] == now[k] for k in KEYS):
        return states, False
    kept = [x for x in states if x["t"] <= t_end]
    if kept and all(kept[-1][k] == seen[k] for k in KEYS):
        # the filter accepted a change in (t_end, t_end + 1] that the clear post-buzzer view does not confirm: the
        # state before the buzzer stands. Appending `seen` here would make a zero-delta event typed "cup".
        return kept, True
    return kept + [{"t": round(t_end + 0.05, 2), **seen}], True


def hidden_at_end(readings: list, t_end: float, robots: list, goal) -> dict | None:
    """None when the goal is seen around the buzzer; else when it was last seen and which robot hides it."""
    if any(c is not None for t, c in readings if t >= t_end - HIDDEN_END_S):
        return None
    last = max((t for t, c in readings if c is not None and t < t_end), default=None)
    near = []
    for r in robots:
        smp = [x for x in r["samples"] if abs(x["t"] - t_end) <= 0.6]
        if smp:
            x = min(smp, key=lambda q: abs(q["t"] - t_end))
            near.append((math.hypot(x["x"] - goal.x, x["y"] - goal.y), r["team"], r["alliance"]))
    d, team, ally = min(near) if near else (None, None, None)
    return {"last_seen": round(last, 2) if last is not None else None,
            "robot": team if d is not None and d < 700 else None, "alliance": ally if d is not None and d < 700 else None}


FLICKER_S = 10.0       # a touched toggle whose reading changed this often in the last FLICKER_S s before the buzzer
FLICKER_CHANGES = 2    # ... is counted neutral
TOUCH_NEUTRAL_MM = 400


def touch_neutral_by_flicker(uncertain: list, series: dict[str, list], t_end: float) -> list[str]:
    """A robot within TOUCH_NEUTRAL_MM of a set toggle at the buzzer AND the toggle's reading changing at least
    FLICKER_CHANGES times in [t_end - FLICKER_S, t_end + 2] -> the toggle counts neutral (SC4b: robots pushing on it,
    so it is touched / not seated). A flagged toggle with a steady reading stays set. The item gets counted_neutral
    "flicker"; the replay still lists it as not certain."""
    out = []
    for u in uncertain:
        if u["kind"] != "toggle_touch" or u.get("distance_mm", 1e9) > TOUCH_NEUTRAL_MM:
            continue
        rows = [c for t, c in series.get(u["toggle"], []) if t_end - FLICKER_S <= t <= t_end + 2.0]
        changes = sum(1 for a, b in zip(rows, rows[1:]) if a != b)
        u["reading_changes"] = changes
        if changes >= FLICKER_CHANGES:
            u["counted_neutral"] = "flicker"
            out.append(u["toggle"])
    return out


STEADY_HOLD_S = 1.5    # live score: a new toggle colour counts once it is read for this long with nothing else between


def steady_toggles(series: dict[str, list]) -> dict[str, list[tuple[float, str]]]:
    """Per toggle the changes [(t, colour)] of a debounced reading: a colour replaces the current one
    (from its first reading) once it is still the only colour read STEADY_HOLD_S later. A blip, or a toggle
    fought over (yellow / blue / red / blue within seconds), keeps the last steady colour."""
    out = {}
    for q, rows in series.items():
        ch, cur, cand, since = [], None, None, None
        for t, c in rows:
            if cur is None:
                cur = c; ch.append((t, c)); continue
            if c == cur:
                cand = None; continue
            if c != cand:
                cand, since = c, t
            if t - since >= STEADY_HOLD_S:
                cur = c; ch.append((since, c)); cand = None
        out[q] = ch
    return out


def steady_state_at(steady: dict[str, list[tuple[float, str]]], t: float) -> dict[str, str]:
    out = {}
    for q, ch in steady.items():
        s_ = "yellow"
        for tt, c in ch:
            if tt > t:
                break
            s_ = c
        out[q] = s_
    return out


def touch_neutral_by_official(final_states, final_toggles, mid, auto_bonus, uncertain, official) -> list[str]:
    """Toggles a robot may be touching at the buzzer (uncertain kind "toggle_touch") counted as neutral (SC4b), but
    only when that makes the estimate equal the official RobotEvents score for BOTH alliances exactly (otherwise
    they stay set and only warned about). Fewest toggles first; a tie between two different
    sets of the same size changes nothing. Marks the chosen items counted_neutral. -> quadrants made neutral."""
    import itertools
    if not official or official.get("red") is None or official.get("blue") is None:
        return []
    want = {"red": int(official["red"]), "blue": int(official["blue"])}
    touch = [u for u in uncertain if u["kind"] == "toggle_touch" and not u.get("counted_neutral")]

    def total(tg):
        sc = score_state(final_states, tg, mid, end=True)
        return {a: sum(sc[a].values()) + auto_bonus[a] for a in ("red", "blue")}

    if not touch or total(final_toggles) == want:
        return []
    for n in range(1, len(touch) + 1):
        hits = [c for c in itertools.combinations(touch, n)
                if total({**final_toggles, **{u["toggle"]: "yellow" for u in c}}) == want]
        if len(hits) == 1:
            for u in hits[0]:
                u["counted_neutral"] = True
            return [u["toggle"] for u in hits[0]]
        if hits:
            return []
    return []


TOGGLE_TOUCH_MM = 400   # robot centre this close to a toggle at the end: it may be touching it (SC4b -> neutral)
EXPANDED_HALF = 304.8   # SG2: robots may expand to 24" x 24" during the match


def end_positions(robots: list, t_end: float) -> list[tuple[str, str, float, float, float | None]]:
    out = []
    for r in robots:
        smp = [x for x in r["samples"] if abs(x["t"] - t_end) <= 0.6]
        if smp:
            x = min(smp, key=lambda q: abs(q["t"] - t_end))
            out.append((r["team"], r["alliance"], x["x"], x["y"], x.get("h")))
    return out


def reconcile(final_states: dict, toggles: dict, toggle_how: dict, mid: dict, mid_border: list, auto: dict,
              auto_unsure: bool, hidden: dict, official: dict | None, touching: dict | None = None) -> dict:
    """Smallest change to the end-of-match reading that gives the official RobotEvents score.

    Changes considered, each only where the video or the manual leaves room for it (cost 1 each): a toggle that
    flipped in the last seconds (its state before), a colour seen only in the last frame(s) of the video, a toggle with
    too few readings (any colour), a toggle a robot may be touching at the end (SC4: then it is not "set" = neutral);
    the auto bonus when the auto result was close or a goal was hidden through the pause (cost 1), else (a violation in
    auto gives it to the other alliance, both violating = nobody, SC7) cost 2; a robot within MID_BORDER_MM of the
    Midfield line, or out at 18" but in if expanded to 24" (SG2); up to MAX_HIDDEN_PIECES halves on each goal hidden
    at the end (own colour or yellow on an Alliance Goal). Counts seen clearly are never changed. Results that score
    the same and differ only
    in which hidden goal of one quadrant got a piece are the same answer. status: exact (the reading already
    matches), reconciled (one smallest answer), ambiguous (several), no fit, no official score."""
    import itertools
    if not official or official.get("red") is None or official.get("blue") is None:
        return {"status": "no official score"}
    off = {"red": int(official["red"]), "blue": int(official["blue"])}
    if len(hidden) > MAX_HIDDEN_GOALS:
        # A wide shot at the buzzer can hide most of the field. Say it could not be checked rather than spend
        # the next several minutes (or hours) enumerating it inside finish().
        return {"status": "too many hidden", "official": off, "hidden": len(hidden)}
    goal_by_id = {g.id: g for g in GOALS}
    t_opts = {}
    for q, st in toggles.items():
        h = toggle_how.get(q) or {}
        alts = {st}
        if "changed_at_end" in h:
            alts.add(h["changed_at_end"].split(" -> ")[0])
        if "unconfirmed_at_video_end" in h:      # both: the colour before and the one in the last frame(s)
            alts.add(h["unconfirmed_at_video_end"].split(" -> ")[1].split(" ")[0])
            alts.add(h["unconfirmed_at_video_end"].split(" -> ")[0])
        if h.get("fallback"):
            alts |= {"red", "blue", "yellow"}
        if (touching or {}).get(q):
            alts.add("yellow")
        t_opts[q] = sorted(alts, key=lambda c: c != st)
    b_now = (auto["bonus"]["red"], auto["bonus"]["blue"])
    b_opts = [b_now] + [b for b in ((12, 0), (0, 12), (6, 6), (0, 0)) if b != b_now]
    b_cost = {b: 0 if b == b_now else 1 if auto_unsure and b != (0, 0) else 2 for b in b_opts}
    m_opts = [[(0, None)]]
    for team, ally, inside, *rest in mid_border:
        m_opts.append([(0, None), ((-1 if inside else 1), (team, ally, inside, bool(rest and rest[0])))])
    piece_opts = {}
    for gid in hidden:
        g = goal_by_id[gid]
        cols = ("red", "yellow") if g.color is not None and g.color.value == "red" else ("blue", "yellow") if g.color is not None else ("red", "blue", "yellow")
        opts = []
        for n in range(MAX_HIDDEN_PIECES + 1):
            for combo in itertools.combinations_with_replacement(cols, n):
                opts.append(tuple(sorted(combo)))
        piece_opts[gid] = sorted(set(opts), key=len)
    found = []
    hid_ids = list(piece_opts)
    for tg in itertools.product(*[t_opts[q] for q in toggles]):
        tgs = dict(zip(toggles, tg))
        t_cost = sum(1 for q in toggles if tgs[q] != toggles[q])
        if t_cost > MAX_COST:
            continue
        for mids in itertools.product(*m_opts):
            m_cost = sum(1 for d, _ in mids if d)
            mm = dict(mid)
            for d, who in mids:
                if d:
                    mm[who[1]] = mm.get(who[1], 0) + d
            for pieces in _piece_combos([piece_opts[g] for g in hid_ids], MAX_COST - t_cost - m_cost):
                p_cost = sum(len(x) for x in pieces)
                stt = {k: dict(v) for k, v in final_states.items()}
                for gid, add in zip(hid_ids, pieces):
                    for c in add:
                        stt[gid][c] += 1
                sc = score_state(stt, tgs, mm, end=True)
                base = {a: sum(sc[a].values()) for a in ("red", "blue")}
                for b in b_opts:
                    tot = {"red": base["red"] + b[0], "blue": base["blue"] + b[1]}
                    if tot == off and t_cost + m_cost + p_cost + b_cost[b] <= MAX_COST:
                        cost = t_cost + m_cost + p_cost + b_cost[b]
                        # same answer = same toggles, bonus, Midfield and pieces per (quadrant, colour)
                        sig_p = Counter()
                        for gid, add in zip(hid_ids, pieces):
                            for c in add:
                                sig_p[(goal_by_id[gid].quadrant or "center", c)] += 1
                        sig = (tuple(sorted(tgs.items())), b, tuple(sorted((w for d, w in mids if d), key=str)), tuple(sorted(sig_p.items())))
                        found.append((cost, sig, tgs, b, mids, dict(zip(hid_ids, pieces))))
    if not found:
        return {"status": "no fit", "official": off}
    best = min(f[0] for f in found)
    if best == 0:
        return {"status": "exact", "official": off}
    top = {}
    for f in found:
        if f[0] == best:
            top.setdefault(f[1], f)
    def describe(f):
        _, _, tgs, b, mids, pieces = f
        def why(q):
            h, w = toggle_how.get(q) or {}, []
            if "changed_at_end" in h and tgs[q] == h["changed_at_end"].split(" -> ")[0]:
                w.append("flipped in the last seconds")
            if "unconfirmed_at_video_end" in h:
                was, now = h["unconfirmed_at_video_end"].split(" -> ")[0], h["unconfirmed_at_video_end"].split(" -> ")[1].split(" ")[0]
                if tgs[q] == now:
                    w.append("seen in the last frame of the video")
                elif tgs[q] == was:
                    w.append("as before the last frame of the video")
            if tgs[q] == "yellow" and (touching or {}).get(q):
                w.append(f"{touching[q]} may be touching it, which leaves it unset")
            if h.get("fallback"):
                w.append("few readings")
            return " or ".join(w) or "?"
        out = [f"{q} toggle: {toggles[q]} -> {tgs[q]} ({why(q)})" for q in toggles if tgs[q] != toggles[q]]
        if b != b_now:
            out.append("auto bonus: " + ("red" if b[0] == 12 else "blue" if b[1] == 12 else "tie" if b == (6, 6) else "nobody")
                       + ("" if b_cost[b] == 1 else " (only through a violation in auto)"))
        for d, who in mids:
            if d:
                out.append(f"{who[0]} {'in' if d > 0 else 'not in'} the Midfield at the end"
                           + (" (expanded past 18\")" if d > 0 and len(who) > 3 and who[3] else ""))
        per = Counter()
        for gid, add in pieces.items():
            for c in add:
                per[(goal_by_id[gid].quadrant or "center", c)] += 1
        for (q, c), n in sorted(per.items()):
            out.append(f"+{n} {c} {'halves' if n > 1 else 'half'} on the {q} goal(s) hidden at the end")
        return out
    options = [describe(f) for f in top.values()]
    return {"status": "reconciled" if len(options) == 1 else "ambiguous", "official": off, "changes": best,
            "options": options[:4], "n_options": len(options)}


# ----------------------------------------------------------------------------- main
# stacks_raw.json.gz goes through jsonio.write_json_gz (temp file + os.replace), so a crash mid-write cannot leave a
# truncated file that makes every later confirm rescore fail


def run(match: str, pins_model: str, toggle_every: int, toggle_views: str | None = None) -> dict:
    if toggle_every < 1:
        raise ValueError(f"toggle_every must be >= 1 (got {toggle_every})")
    an = ROOT / "data" / "analysis" / match
    tr = json.loads((an / "tracks.json").read_text())
    meta = tr["meta"]
    cal = json.loads((an / "calibration.json").read_text())
    H = np.array(cal["H"], float)
    ohm = overhead_min(an)
    frames = load_cache(an / "dets.json.gz")
    det = Detector(ROOT / "models" / "v6_sam.onnx", conf=0.3)
    # <name>_dyn.onnx (the stack model exported with a dynamic batch size) runs every goal window
    # of a frame in one GPU call; without it the batch-1 model reads them one by one
    dyn = ROOT / "models" / f"{pins_model}_dyn.onnx"
    pins = Detector(dyn if dyn.exists() else ROOT / "models" / f"{pins_model}.onnx", conf=PIN_CONF)
    cap = cv2.VideoCapture(str(ROOT / meta["video"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, cal["ref_frame"]); ok, ref = cap.read()
    if not ok or ref is None:
        raise SystemExit(f"stacks: cannot read reference frame {cal['ref_frame']} of {meta['video']}")
    ref_goals = reference_goals(det, ref, H)
    toggle_ref = {t.quadrant: field_to_ref(H, (t.x, t.y)) for t in TOGGLES}
    t_auto, t_end = meta["start"] + 15.0, meta["driver_start"] + 105.0
    dense = lambda t: abs(t - t_end) <= SETTLE_S or t_auto - SETTLE_S <= t <= max(meta["driver_start"], t_auto + SETTLE_S)  # noqa: E731

    readings = {g.id: [] for g in GOALS}
    tops = {g.id: [] for g in GOALS}  # times of readings whose stack top was cut off (top_hidden)
    toggle_seen = {q: [] for q in toggle_ref}
    samples = []                      # a few raw readings kept for debugging
    cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0]["i"]); pos = frames[0]["i"]
    for n, fr in enumerate(frames):
        while pos < fr["i"]:
            cap.grab(); pos += 1
        ok, frame = cap.read(); pos += 1
        if not ok:
            break
        t = fr["t"]
        if fr.get("dets") is None or fr.get("shot", 0) < ohm or len(fr.get("w") or []) != 6:
            continue
        A = np.array(fr["w"], float).reshape(2, 3)
        gb = {gid: warp_box(fr["w"], b) for gid, b in ref_goals.items()}
        rob = [d["box"] for d in fr["dets"]]
        res = read_frame(pins, frame, gb, rob)
        for gid, r in res.items():
            readings[gid].append((t, None if r["blocked"] else r["counts"]))
            if r["top_hidden"] and not r["blocked"]:
                tops[gid].append(t)
        if n % 30 == 0:
            samples.append({"t": t, "goals": {gid: r for gid, r in res.items()}})
        if n % toggle_every == 0 or dense(t):
            tp = {q: (np.array([*p, 1.0]) @ np.vstack([A, [0, 0, 1]]).T)[:2] for q, p in toggle_ref.items()}
            for q, c in read_toggles(det, frame, tp).items():
                toggle_seen[q].append((t, c))

    raw = {"readings": readings, "toggle_seen": toggle_seen, "samples": samples, "top_hidden": tops}
    write_json_gz(an / "stacks_raw.json.gz", raw)
    return finish(match, pins_model, raw, toggle_views=toggle_views, write_view=True)


PINS_MODEL = "stacks_s5h"     # default stack model (trained on labelled goal crops and reader windows)
TOGGLE_VIEWS = "camera"      # "camera" (camview.py rule "outer"), "camera-start" (rule geom+frame+start) or "literal"
TOGGLE_MODES = {"camera": "outer", "camera-start": "geom+frame+start"}


def _read_view(path: Path) -> dict | None:
    """A toggle_view*.json, or None when missing or unreadable (a truncated file must not abort finish())."""
    if not path.exists():
        return None
    try:
        v = json.loads(path.read_text())
    except (ValueError, OSError) as e:
        print(f"stacks: ignoring unreadable {path.name} ({type(e).__name__}: {e})")
        return None
    return v if isinstance(v, dict) else None


def _toggle_views(an: Path, starts: dict, mode: str, write: bool, pre: dict | None = None) -> tuple[dict, dict | None]:
    """{quadrant: ("back" | "field", how)} for this match + the camera decision record (None when literal).
    toggle_view.json is the camera's decision, rewritten on every run (write=True); a hand-made toggle_view.json
    found there (no "_auto" key) is moved to toggle_view_manual.json first so it is never lost.
    starts: reads in the first START_WINDOW_S after the start (rule geom+frame+start); pre: reads up to PRE_START_S
    after it."""
    vf, mf = an / "toggle_view.json", an / "toggle_view_manual.json"
    view = _read_view(vf)
    if view is not None and "_auto" not in view:                 # hand-made: keep it as the manual file
        if write:                                                # a rescore with write=False changes no files
            dst, k = mf, 1
            while dst.exists() and _read_view(dst) != view:
                dst, k = an / f"toggle_view_manual_{k}.json", k + 1
            if not dst.exists():
                write_json(dst, view, compact=False)
    manual = _read_view(mf) or {}
    if view is not None and "_auto" not in view:
        manual = {**view, **manual}
    out, auto = {}, None
    if mode in TOGGLE_MODES and (an / "calibration.json").exists():
        from .camview import match_views
        auto = match_views(an, {q: dict(v) for q, v in starts.items()}, TOGGLE_MODES[mode],
                           pre_votes={q: dict(v) for q, v in (pre or {}).items()})
        out = {q: (v, f"camera ({auto['detail'][q]['why']})") for q, v in auto["views"].items()}
        if write:
            write_json(vf, {**auto["views"], "_auto": {k: auto[k] for k in ("rule", "camera", "detail")}}, compact=False)
    elif mode not in (*TOGGLE_MODES, "literal"):
        raise ValueError(f"toggle views mode {mode!r}")
    for q, v in manual.items():
        if v in ("back", "field"):
            out[q] = (v, "toggle_view_manual.json")
    return out, auto


def event_kind(delta: dict) -> str | None:
    """Kind of a stack change from its delta (counts after - before):
      add    more Pin halves (whatever the Cups did)
      remove fewer halves and no more Cups
      cover  fewer halves but more Cups (a Cup put over the top hides a half)
      cup    Cups added (or one colour swapped for another with no net change in halves)
      uncup  only Cups taken off - a removal, not a scoring change (so scouting does not list it as a score or let
             it close a loader-cycle lap)
      None   nothing changed"""
    halves = delta["red"] + delta["blue"] + delta["yellow"]
    if halves > 0:
        return "add"
    if halves < 0:
        return "remove" if delta["cups"] <= 0 else "cover"
    same_halves = all(delta[k] == 0 for k in ("red", "blue", "yellow"))
    if same_halves and delta["cups"] < 0:
        return "uncup"
    if same_halves and delta["cups"] == 0:
        return None
    return "cup"            # Cups added, or one colour swapped for another


def finish(match: str, pins_model: str, raw: dict, views: dict | None = None, toggle_views: str | None = None,
           write_view: bool = False) -> dict:
    """Everything after the video pass (filter, events, credit, toggles, score, stats): re-runs in seconds
    from stacks_raw.json.gz with --rescore. toggle_views: "camera" | "literal" (default TOGGLE_VIEWS);
    write_view: (re)write the camera's toggle_view.json."""
    an = ROOT / "data" / "analysis" / match
    tr = json.loads((an / "tracks.json").read_text())
    meta, robots = tr["meta"], tr["robots"]
    readings = {g: [(t, c) for t, c in rows] for g, rows in raw["readings"].items()}
    held = {}
    for g, ts in (raw.get("top_hidden") or {}).items():     # older stacks_raw files have no top_hidden
        readings[g], held[g] = hold_hidden_tops(readings[g], set(ts))
    toggle_seen = {q: [(t, c) for t, c in rows] for q, rows in raw["toggle_seen"].items()}
    samples = raw.get("samples", [])

    # toggles: which face does the camera see? Default ("camera", camview rule "outer"):
    # camera outside a toggle's wall, toggle in the frame, camera below 45 deg and pre-start reads not mostly yellow ->
    # back (outer) face, decoded from the quadrant owner's colour (the outer face starts in the owner's
    # colour). Written to toggle_view.json automatically. "camera-start": rule geom+frame+start; "literal": every
    # toggle read as seen. Either way toggle_view_manual.json ({"bottom": "back"}) wins.
    starts = {q: Counter(c for tt, c in rows if meta["start"] <= tt <= meta["start"] + START_WINDOW_S)
              for q, rows in toggle_seen.items()}
    pre = {q: Counter(c for tt, c in rows if tt <= meta["start"] + PRE_START_S) for q, rows in toggle_seen.items()}
    mode = toggle_views or TOGGLE_VIEWS
    decided, auto = _toggle_views(an, starts, mode, write_view, pre)
    toggle_series, toggle_info = {}, {}
    for q, rows in toggle_seen.items():
        start_votes = starts[q]
        if views and q in views:
            view, how = views[q], "given"
        elif decided.get(q, ("field", ""))[0] == "back":
            start_col = ((auto or {}).get("detail", {}).get(q) or {}).get("start_color")
            if start_col is None and mode == "camera-start":       # geom+frame+start: majority non-yellow start colour
                non_y = [c for c, _ in start_votes.most_common() if c != "yellow"]
                start_col = non_y[0] if non_y else "red"
            start_col = start_col or QUADRANT_COLOR[q].value      # manual "back": the owner's colour
            view = back_view(start_col)
            how = decided[q][1] + f": back (outer face starts {start_col})"
        else:
            view, how = ToggleView.from_start_color("yellow"), decided.get(q, ("field", "literal"))[1]
        toggle_info[q] = {"readings": len(rows), "direct": view.direct, "how": how, "start_seen": dict(start_votes),
                          "pre_start_seen": dict(pre[q])}
        toggle_series[q] = [(tt, view.state(c)) for tt, c in rows]

    # goals: stable states + gaps, then change events
    goals_out, events = [], []
    for g in GOALS:
        states, gaps = filter_goal(readings[g.id])
        states, dips = drop_dips(states)
        rejected = []
        if SETUP_LOCK:
            states, hid, rejected = lock_setup(states, gaps, g, robots, meta["start"], meta["start"] + 15.0,
                                               meta.get("t_begin"))
        else:
            states, hid = hidden_start(states, g.kind, meta["start"])
        states, post = after_buzzer(states, readings[g.id], meta["driver_start"] + 105.0, meta["t_end"])
        goals_out.append({"id": g.id, "kind": g.kind.value, "color": g.color.value if g.color else None, "quadrant": g.quadrant,
                          "x": g.x, "y": g.y, "states": states, "gaps": gaps, "dips_removed": dips, "hidden_at_start": hid, "changed_after_buzzer": post,
                          "setup_rejected": rejected,
                          "top_cut_readings_held": held.get(g.id, 0),
                          "clear_pct": round(100 * sum(c is not None for _, c in readings[g.id]) / max(1, len(readings[g.id])), 1)})
        for a, b in zip(states, states[1:]):
            delta = {k: b[k] - a[k] for k in KEYS}
            kind = event_kind(delta)
            if kind is None:                    # nothing changed (guard)
                continue
            flags = []
            if any(abs(delta[k]) > 2 for k in ("red", "blue", "yellow")) or abs(delta["cups"]) > 1:
                flags.append("multi")
            if hid and a is states[0]:
                flags.append("hidden at start")
            if post and b is states[-1] and b["t"] > meta["driver_start"] + 105.0:
                flags.append("seen after the buzzer")
            if any(delta[k] > 0 for k in ("red", "blue", "yellow")):       # a Cup upside down? (FLICKER_AGREE)
                agree, _, _ = colour_agreement(readings[g.id], b["t"] - FLICKER_EVENT_S, b["t"] + FLICKER_EVENT_S,
                                               (b["red"], b["blue"], b["yellow"]))
                if agree is not None and agree < FLICKER_AGREE:
                    flags.append("colour flicker")
            events.append({"t": b["t"], "goal": g.id, "delta": delta, "kind": kind, "flags": flags, "_gaps": gaps})
    events.sort(key=lambda e: e["t"])

    swapsafe = lambda ri, t: robots[ri]["team"]   # noqa: E731 (names as tracked; the site applies manual swaps)
    for e in events:
        g = next(x for x in GOALS if x.id == e["goal"])
        e["credit"] = credit(e, g, robots, swapsafe)
        # nothing can be scored in the pause after auto, so a change seen then belongs to auto
        e["period"] = period_of(e["t"], meta["start"], meta["driver_start"])
        if e["kind"] == "remove" and g.kind is GoalKind.NEUTRAL or (e["kind"] == "remove" and g.kind is GoalKind.CENTER):
            e["flags"].append("SG10?")
        e.pop("_gaps", None)

    # score over time + final
    mid = (tr.get("rules") or {}).get("endgame", {}).get("midfield_robots", {"red": 0, "blue": 0})
    t_auto, t_end = meta["start"] + 15.0, meta["driver_start"] + 105.0
    live = []
    steady = steady_toggles(toggle_series)          # the live line: a colour counts once it holds
    for t in np.arange(meta["t_begin"], meta["t_end"] + 0.01, 0.5):
        st = {g["id"]: state_at(g["states"], t) for g in goals_out}
        sc = score_state(st, steady_state_at(steady, t), mid, end=t >= t_end)
        live.append([round(float(t), 1), sum(sc["red"].values()), sum(sc["blue"].values())])
    auto_toggles, auto_how = settled_toggles(toggle_series, t_auto, until=max(meta["driver_start"], t_auto + SETTLE_S))
    auto_states, auto_src = {}, {}
    for g in goals_out:
        auto_states[g["id"]], auto_src[g["id"]] = pause_state(readings[g["id"]], t_auto, meta["driver_start"],
                                                               state_at(g["states"], t_auto))
        at15 = state_at(g["states"], t_auto)
        if SETUP_LOCK and auto_states[g["id"]] != at15:
            # the pause reading may differ from the locked state only by a piece placed at the very end of auto,
            # i.e. with a robot at the Goal then; otherwise it is the same misread the lock kept out
            gobj = next(x for x in GOALS if x.id == g["id"])
            if nearest_robot_mm(t_auto, g["gaps"], gobj, robots) > AT_GOAL_MM:
                auto_states[g["id"]] = at15
                auto_src[g["id"]] += "; differs from the setup-locked state with no robot at the Goal: state at 0:15"
    auto_sc = score_state(auto_states, auto_toggles, mid, end=False)
    ar, ab = sum(auto_sc["red"].values()), sum(auto_sc["blue"].values())
    auto_bonus = auto_bonus_of(ar, ab)
    estimated_bonus, bonus_source = dict(auto_bonus), "estimate"
    from .overlay import load as load_overlay
    ov = load_overlay(an)
    if ov and ov.get("bonus"):                            # the broadcast's BONUS panel (ml4v5.overlay)
        auto_bonus, bonus_source = {a: int(ov["bonus"][a]) for a in ("red", "blue")}, "broadcast"
    t_final = min(t_end + 1.0, meta["t_end"])
    final_toggles, final_how = settled_toggles(toggle_series, t_end)
    hidden_end = {}
    for g in GOALS:
        h = hidden_at_end(readings[g.id], t_end, robots, g)
        if h:
            hidden_end[g.id] = h
    for g in goals_out:
        g["hidden_at_end"] = hidden_end.get(g["id"])
    for q in toggle_info:
        toggle_info[q]["at_auto_end"] = auto_how.get(q)
        toggle_info[q]["at_match_end"] = final_how.get(q)
    final_states = {g["id"]: state_at(g["states"], t_final) for g in goals_out}
    uncertain = uncertain_items(final_states, final_toggles, final_how, mid, auto_bonus, robots, t_end, meta["t_end"])
    off = tr.get("official") or {}
    official = {"red": off.get("red_score"), "blue": off.get("blue_score")} if off else None
    flicker = touch_neutral_by_flicker(uncertain, toggle_series, t_end)
    final_toggles = {**final_toggles, **{q: "yellow" for q in flicker}}
    neutral = touch_neutral_by_official(final_states, final_toggles, mid, auto_bonus, uncertain, official)
    final_toggles = {**final_toggles, **{q: "yellow" for q in neutral}}
    uncertain += flicker_items(final_states, readings, t_end, final_toggles, mid, auto_bonus)
    for row in live:                                       # from the buzzer on, the live score IS the final reading
        if row[0] >= t_end:
            st = {g["id"]: state_at(g["states"], row[0]) for g in goals_out}
            sc = score_state(st, final_toggles, mid, end=True)
            row[1], row[2] = sum(sc["red"].values()), sum(sc["blue"].values())
    fin = score_state(final_states, final_toggles, mid, end=True)
    for a in ("red", "blue"):
        fin[a]["auto_bonus"] = auto_bonus[a]
    total = {a: sum(fin[a].values()) for a in ("red", "blue")}
    # live score gets the auto bonus after auto
    for row in live:
        if row[0] >= t_auto:
            row[1] += auto_bonus["red"]; row[2] += auto_bonus["blue"]
    err = None
    if official and official["red"] is not None and official["blue"] is not None:
        err = {a: round(100 * (total[a] - int(official[a])) / max(1, int(official[a])), 1) for a in ("red", "blue")}

    # team stats
    border = [(s_["team"], s_["alliance"], s_["ended_in_midfield"], False) for s_ in (tr.get("rules") or {}).get("stats", [])
              if s_.get("midfield_gap_mm") is not None and abs(s_["midfield_gap_mm"]) <= MID_BORDER_MM]
    ends = end_positions(robots, t_end)
    named = {b[0] for b in border}
    for team, ally, x, y, h in ends:                 # out at 18" but in if expanded to 24" (SG2)
        if team not in named and midfield_gap(x, y, h) > 0 and midfield_gap(x, y, h, half=EXPANDED_HALF) <= 0:
            border.append((team, ally, False, True))
    touching = {}
    for tg in TOGGLES:
        near = sorted((math.hypot(x - tg.x, y - tg.y), team) for team, ally, x, y, h in ends
                      if math.hypot(x - tg.x, y - tg.y) <= TOGGLE_TOUCH_MM)
        if near:
            touching[tg.quadrant] = near[0][1]            # the nearest robot, not the first listed
    auto_unsure = bonus_source != "broadcast" and (abs(ar - ab) <= 10 or any("state at 0:15" in v and "no pause" not in v
                                                                            for v in auto_src.values()))
    reconciled = reconcile(final_states, final_toggles, final_how, mid, border,
                           {"bonus": auto_bonus}, auto_unsure, hidden_end, official, touching)
    stats, unattributed, for_other = team_stats([e for e in events if e["t"] <= t_final], robots, final_toggles, mid, meta, goals_out)
    credited = {a: sum(v["points"] for v in stats.values() if v["alliance"] == a) for a in ("red", "blue")}
    stack_pts = {a: fin[a]["halves"] + fin[a]["yellow"] for a in ("red", "blue")}
    other = {"red": "blue", "blue": "red"}
    attribution = {"credited": credited, "placed_for_other_alliance": for_other, "unattributed": unattributed,
                   "stack_points": stack_pts,
                   "adds_up": all(credited[a] - for_other[a] + for_other[other[a]] + unattributed[a] == stack_pts[a]
                                  for a in ("red", "blue"))}
    return {"meta": {"match": match, "pins_model": pins_model, "t_auto": t_auto, "t_end": t_end,
                     "stable_s": STABLE_S, "toggles": toggle_info,
                     "toggle_camera": ({"rule": auto["rule"], **auto["camera"]} if auto else None)},
            "goals": goals_out, "events": events,
            "toggles": {q: [[round(t, 2), s] for t, s in rows] for q, rows in toggle_series.items()},
            "score": {"live": live, "final": {"total": total, "breakdown": fin, "toggles": final_toggles, "uncertain": uncertain,
                                              "auto": {"red": ar, "blue": ab, "bonus": auto_bonus, "bonus_source": bonus_source,
                                                       "estimated_bonus": estimated_bonus,
                                                       "awp": (ov or {}).get("awp"),
                                                       "goals": {k: {**auto_states[k], "how": auto_src[k]} for k in auto_states}}},
                      "official": official, "error_pct": err, "attribution": attribution, "reconciled": reconciled},
            "stats": stats, "samples": samples}


def team_stats(events, robots, final_toggles, mid, meta, goals_out) -> tuple[dict, dict]:
    """Points per team = the stack points its scoring added, minus the ones later removed again.

    Every Goal keeps a ledger of its pieces (who added each, which period, how many points). An add pushes entries;
    a removal pops the newest entries of that colour (pieces come off the top) and takes their points back from
    whoever got them. Pieces already there at the first reading and adds no robot could be credited with are kept
    as "unattributed" per alliance. A yellow half counts for the robot that placed it even when the other alliance
    owns it at the end ("for_other"), so per alliance
      sum(team points) - for_other[own] + for_other[other] + unattributed = the stack points (halves + owned yellow)
    of the final state (score.attribution.adds_up). -> (per-team stats, unattributed, for_other) per alliance."""
    goal_by_id = {g.id: g for g in GOALS}
    out = {r["team"]: {"alliance": r["alliance"], "points": 0, "alliance_halves_pts": 0, "yellow_pts": 0,
                       "auto_pts": 0, "driver_pts": 0, "halves_by_goal": {"neutral": 0, "center": 0, "alliance": 0},
                       "events": 0, "low_conf": 0, "removals": 0, "sg10": 0, "cycles": []} for r in robots}
    unattributed = {"red": 0, "blue": 0}
    for_other = {"red": 0, "blue": 0}        # points a robot is credited with that count for the other alliance
    ledger: dict[str, list[dict]] = {g["id"]: [] for g in goals_out}

    def value(g, colour: str) -> tuple[str | None, str, int]:
        """(alliance that gets the piece, kind, points) for one half of `colour` on Goal g."""
        if colour == "yellow":
            own = owner_of(g, final_toggles, mid, end=True)
            return own, "yellow", PTS_YELLOW if own else 0
        if colour in ("red", "blue"):
            return colour, "halves", PTS_HALF
        return None, "cups", 0

    def book(entry: dict, sign: int) -> None:
        pts = sign * entry["value"]
        if entry["team"] is None:
            if entry["alliance"]:
                unattributed[entry["alliance"]] += pts
            return
        s = out[entry["team"]]
        if entry["alliance"] and entry["alliance"] != s["alliance"]:
            for_other[s["alliance"]] += pts
        s["points"] += pts
        s["alliance_halves_pts" if entry["kind"] == "halves" else "yellow_pts"] += pts if entry["kind"] != "cups" else 0
        s["auto_pts" if entry["period"] == "auto" else "driver_pts"] += pts

    for g in goals_out:                                  # pieces there at the first reading (preloads)
        first = g["states"][0] if g["states"] else None
        for k in ("red", "blue", "yellow", "cups") if first else ():
            for _ in range(first[k]):
                a, kind, v = value(goal_by_id[g["id"]], k)
                entry = {"team": None, "alliance": a, "kind": kind, "colour": k, "value": v, "period": "auto"}
                ledger[g["id"]].append(entry); book(entry, +1)

    for e in events:
        c = e["credit"]; g = goal_by_id[e["goal"]]; d = e["delta"]
        r = robots[c["robot"]] if c["robot"] is not None else None
        added = 0          # credited to the placing robot (team stats)
        live = 0           # what the change is worth to that robot's alliance on the score (live sheet "+N")
        for k in ("red", "blue", "yellow", "cups"):
            for _ in range(max(0, -d[k])):                 # removed: take the newest piece of that colour back
                pile = ledger[g.id]
                idx = next((n for n in range(len(pile) - 1, -1, -1) if pile[n]["colour"] == k), None)
                if idx is not None:
                    book(pile.pop(idx), -1)
            for _ in range(max(0, d[k])):
                a, kind, v = value(g, k)
                # a yellow half counts for the robot that placed it, whichever alliance's toggle owns it at the end
                # (the placing team's scoring must not go to whoever flipped the toggle; flips
                # are counted separately in scouting). Coloured halves only for their own alliance's robots.
                mine = r is not None and (a == r["alliance"] or kind in ("cups", "yellow"))
                entry = {"team": r["team"] if mine else None, "alliance": a, "kind": kind, "colour": k, "value": v,
                         "period": e["period"]}
                ledger[g.id].append(entry); book(entry, +1)
                added += v if mine else 0
                live += v if r is not None and a == r["alliance"] else 0
        # value = the score view (toggle ownership, as on the live tally); credited = the team-stats rule (the
        # placer rule is only for teams' stack points, never for the live score tally)
        e["points"] = {"team": r["team"] if r is not None else None, "value": live, "credited": added}
        if r is None:
            continue
        s = out[r["team"]]
        s["events"] += 1; s["low_conf"] += int(c["low"])
        if e["kind"] in ("remove", "uncup"):              # uncup: a Cup taken off
            s["removals"] += 1; s["sg10"] += int("SG10?" in e["flags"])
        if e["kind"] in ("add", "cover", "cup"):
            s["halves_by_goal"][g.kind.value] += max(0, d["red"] + d["blue"] + d["yellow"])
            # scoring cycle: last exit from the own Load Zone before this score (within 25 s)
            smp = [x for x in r["samples"] if e["t"] - 25 <= x["t"] <= e["t"]]
            exit_t = None
            for a, b in zip(smp, smp[1:]):
                if in_own_lz(a["x"], a["y"], r["alliance"]) and not in_own_lz(b["x"], b["y"], r["alliance"]):
                    exit_t = b["t"]
            if exit_t is not None and e["period"] == "driver" and added > 0:
                s["cycles"].append(round(e["t"] - exit_t, 1))
    out["_unattributed"] = unattributed
    out["_for_other"] = for_other
    unatt = out.pop("_unattributed")
    for_other = out.pop("_for_other")
    for a in ("red", "blue"):
        tot = sum(max(0, v["points"]) for v in out.values() if v["alliance"] == a)
        for v in out.values():
            if v["alliance"] == a:
                v["share_pct"] = round(100 * max(0, v["points"]) / tot) if tot else None
    for v in out.values():
        cy = sorted(v["cycles"])
        # statistics.median like scouting.cycle_card
        v["cycle"] = {"n": len(cy), "median_s": round(statistics.median(cy), 1) if cy else None,
                      "best_s": cy[0] if cy else None}
    return out, unatt, for_other


def _positive_int(v: str) -> int:
    n = int(v)
    if n < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("matches", nargs="+")
    ap.add_argument("--pins", default=PINS_MODEL)
    ap.add_argument("--toggle-every", type=_positive_int, default=15)
    ap.add_argument("--rescore", action="store_true", help="skip the video: redo filter/credit/toggles/score from stacks_raw.json.gz")
    ap.add_argument("--toggle-views", choices=("camera", "camera-start", "literal"), default=TOGGLE_VIEWS,
                    help="camera: back/field face per toggle from the calibrated camera pose, rule 'outer' (camera outside "
                         "the wall, below 45 deg; decoded from the owner's colour; writes toggle_view.json); camera-start: "
                         "reads in the first 6 s decide the start colours; literal: read every toggle as seen. "
                         "toggle_view_manual.json overrides any of them")
    a = ap.parse_args()
    for m in a.matches:
        if a.rescore:
            with gzip.open(ROOT / "data" / "analysis" / m / "stacks_raw.json.gz", "rt") as f:
                res = finish(m, a.pins, json.load(f), toggle_views=a.toggle_views, write_view=True)
        else:
            res = run(m, a.pins, a.toggle_every, a.toggle_views)
        write_json(ROOT / "data" / "analysis" / m / "stacks.json", res)
        f, o = res["score"]["final"]["total"], res["score"]["official"]
        print(f"{m}: {len(res['events'])} stack changes, estimated {f['red']}-{f['blue']}"
              f" vs official {o['red'] if o else '?'}-{o['blue'] if o else '?'}  error % {res['score']['error_pct']}"
              f"  toggles {res['score']['final']['toggles']}  views {[q + ':' + v['how'] for q, v in res['meta']['toggles'].items() if not v['direct']]}")


if __name__ == "__main__":
    main()
