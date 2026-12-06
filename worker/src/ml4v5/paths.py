"""Predict where a robot went while it couldn't be seen (camera cut, occlusion, bad angle).

Offline both ends of every gap are known, so the gap is filled from BOTH sides:
  * the last sighting gives a position + velocity going in (forward prediction)
  * the next sighting gives a position + velocity coming out (backward prediction)
  * short, clear gaps: a cubic Hermite curve between the two, which is exactly the forward
    and backward constant-velocity predictions blended smoothly across the gap
  * long gaps, or when that curve would drive through a goal or a wall: a shortest drivable
    route (A* on a 40 mm grid, goals and walls are soft obstacles), timed so the robot leaves
    and arrives at the observed speeds
Each filled sample carries a confidence that falls off with the distance (in time) to the
nearest real sighting.
"""
from __future__ import annotations

import heapq
import math

import numpy as np

from .field import FIELD_HALF, GOALS

CELL = 40.0
WALL_CLEAR = 200.0            # robot centre can't get closer than this to a wall (mm)
GOAL_CLEAR = 300.0            # ... or to a goal's centre
CLEAR_PENALTY = 25.0          # cost multiplier inside the clearance (soft: endpoints may lie there)
HERMITE_MAX_S = float(__import__("os").environ.get("VEX_HERMITE_MAX_S", 2.5))  # longer gaps: planner
CONF_TAU_S = 1.5

_N = int(2 * FIELD_HALF / CELL)
_cost = None


def _cost_grid() -> np.ndarray:
    global _cost
    if _cost is None:
        c = (np.arange(_N) + 0.5) * CELL - FIELD_HALF
        X, Y = np.meshgrid(c, c, indexing="ij")
        bad = (np.abs(X) > FIELD_HALF - WALL_CLEAR) | (np.abs(Y) > FIELD_HALF - WALL_CLEAR)
        for g in GOALS:
            bad |= np.hypot(X - g.x, Y - g.y) < GOAL_CLEAR
        _cost = np.where(bad, CLEAR_PENALTY, 1.0)
    return _cost


def _cell(p) -> tuple[int, int]:
    return tuple(int(np.clip((v + FIELD_HALF) // CELL, 0, _N - 1)) for v in p)


def _centre(c) -> np.ndarray:
    return np.array([(c[0] + 0.5) * CELL - FIELD_HALF, (c[1] + 0.5) * CELL - FIELD_HALF])


def segment_cost(a, b) -> float:
    """Path cost of a straight segment (1.0 per mm in the clear, penalised inside clearances)."""
    cost = _cost_grid()
    n = max(2, int(np.linalg.norm(np.subtract(b, a)) / (CELL / 2)))
    pts = np.linspace(a, b, n)
    idx = np.clip(((pts + FIELD_HALF) // CELL).astype(int), 0, _N - 1)
    return float(cost[idx[:, 0], idx[:, 1]].mean() * np.linalg.norm(np.subtract(b, a)))


def astar(p0, p1) -> np.ndarray:
    """Cheapest 8-connected grid route from p0 to p1 (mm), shortcut and smoothed."""
    cost = _cost_grid()
    s, g = _cell(p0), _cell(p1)
    if s == g:
        return np.array([p0, p1], float)
    gx = np.full((_N, _N), np.inf); gx[s] = 0
    prev = {}
    pq = [(0.0, s)]
    steps = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
    while pq:
        f, c = heapq.heappop(pq)
        if c == g:
            break
        base = gx[c]
        for dx, dy, w in steps:
            n = (c[0] + dx, c[1] + dy)
            if not (0 <= n[0] < _N and 0 <= n[1] < _N):
                continue
            ng = base + w * CELL * 0.5 * (cost[c] + cost[n])
            if ng < gx[n]:
                gx[n] = ng; prev[n] = c
                h = math.hypot(n[0] - g[0], n[1] - g[1]) * CELL
                heapq.heappush(pq, (ng + h, n))
    path, c = [g], g
    while c != s:
        c = prev[c]; path.append(c)
    pts = [np.asarray(p0, float)] + [_centre(c) for c in reversed(path[1:-1])] + [np.asarray(p1, float)]
    # string-pull: skip waypoints while the straight segment costs no more than the grid route
    cum = np.r_[0.0, np.cumsum([segment_cost(a, b) for a, b in zip(pts[:-1], pts[1:])])]
    out, i = [pts[0]], 0
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1:
            if segment_cost(pts[i], pts[j]) <= (cum[j] - cum[i]) * 1.01:
                break
            j -= 1
        out.append(pts[j]); i = j
    out = np.array(out)
    for _ in range(2):                 # Chaikin corner cutting, endpoints fixed
        if len(out) < 3:
            break
        q = [out[0]]
        for a, b in zip(out[:-1], out[1:]):
            q += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
        q.append(out[-1])
        out = np.array(q)
    return out


def _hermite(p0, v0, p1, v1, T, tau):
    s = tau / T
    h00, h10 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s
    h01, h11 = -2 * s**3 + 3 * s**2, s**3 - s**2
    return (h00[:, None] * p0 + h10[:, None] * T * v0 + h01[:, None] * p1 + h11[:, None] * T * v1)


def _along(poly: np.ndarray, d: np.ndarray) -> np.ndarray:
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    cum = np.r_[0, np.cumsum(seg)]
    return np.stack([np.interp(d, cum, poly[:, 0]), np.interp(d, cum, poly[:, 1])], 1)


def fill_gap(p0, v0, p1, v1, T: float, tau: np.ndarray) -> tuple[np.ndarray, str]:
    """Positions at times tau (0 < tau < T) between sightings p0 (t=0) and p1 (t=T)."""
    p0, v0, p1, v1 = (np.asarray(a, float) for a in (p0, v0, p1, v1))
    if T <= HERMITE_MAX_S:
        curve = _hermite(p0, v0, p1, v1, T, np.linspace(0, T, 12))
        clear = sum(segment_cost(a, b) for a, b in zip(curve[:-1], curve[1:]))
        length = np.linalg.norm(np.diff(curve, axis=0), axis=1).sum()
        # accept unless the curve cuts through a goal/wall more than driving straight would
        # (robots spend a lot of time right next to goals, so endpoints are often inside a clearance)
        straight = segment_cost(p0, p1) / max(np.linalg.norm(p1 - p0), 1.0)
        if clear <= 1.05 * length * max(1.0, straight) + 1:
            return _hermite(p0, v0, p1, v1, T, tau), "hermite"
    route = astar(p0, p1)
    seg = np.linalg.norm(np.diff(route, axis=0), axis=1)
    L = float(seg.sum())
    if L < 1:
        return np.repeat(p0[None], len(tau), 0), "hold"
    t0 = (route[1] - route[0]) / max(seg[0], 1e-9)
    t1 = (route[-1] - route[-2]) / max(seg[-1], 1e-9)
    # monotone cubic in arc length: leave/arrive at the observed along-route speeds
    m = L / T
    a = min(max(0.0, float(v0 @ t0)) / m, 3.0) if m > 0 else 0.0
    b = min(max(0.0, float(v1 @ t1)) / m, 3.0) if m > 0 else 0.0
    s = tau / T
    d = L * ((2 * s**3 - 3 * s**2 + 1) * 0 + (s**3 - 2 * s**2 + s) * a + (-2 * s**3 + 3 * s**2) + (s**3 - s**2) * b)
    return _along(route, np.clip(d, 0, L)), "route"


def gap_confidence(tau: np.ndarray, T: float) -> np.ndarray:
    return np.exp(-np.minimum(tau, T - tau) / CONF_TAU_S)
