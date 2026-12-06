"""Automatic field calibration from detected goals (no clicks needed when it works).

The 9 goals have known GPS positions and 4 distinguishable types (center, neutral, red, blue).
Every consistent assignment of detected goals to known goals gets a homography fit;
mirror-image solutions are rejected (a camera can't mirror the floor) and the best fit is kept.
The goal layout is mirror-symmetric about the y = x diagonal, so the orientation check is
what makes the answer unique.

A detected box's bottom-centre is the goal's NEAR edge on the floor, not its centre, so
points are pushed one goal radius away from the camera (see `ground_center`).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import cv2
import numpy as np

from .calibrate import Calibration
from .field import GOALS

GOAL_RADIUS_MM = 120.0
KNOWN: dict[str, list[tuple[float, float]]] = {
    "goal_center": [(g.x, g.y) for g in GOALS if g.kind.value == "center"],
    "goal_neutral": [(g.x, g.y) for g in GOALS if g.kind.value == "neutral"],
    "goal_red": [(g.x, g.y) for g in GOALS if g.color is not None and g.color.value == "red"],
    "goal_blue": [(g.x, g.y) for g in GOALS if g.color is not None and g.color.value == "blue"],
}


def toward_camera(H: np.ndarray, px: np.ndarray) -> np.ndarray:
    """Unit field-plane direction that points toward the camera at each image point (= image 'down')."""
    px = np.asarray(px, np.float64).reshape(-1, 2)
    a = cv2.perspectiveTransform(px.reshape(-1, 1, 2), H).reshape(-1, 2)
    b = cv2.perspectiveTransform((px + [0, 6.0]).reshape(-1, 1, 2), H).reshape(-1, 2)
    d = b - a
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)


def ground_center(H: np.ndarray, foot_px: np.ndarray, radius_mm: float) -> np.ndarray:
    """Field centre of an object of floor radius r whose nearest floor point appears at foot_px."""
    foot_px = np.asarray(foot_px, np.float64).reshape(-1, 2)
    foot = cv2.perspectiveTransform(foot_px.reshape(-1, 1, 2), H).reshape(-1, 2)
    return foot - radius_mm * toward_camera(H, foot_px)


def mirrored(H: np.ndarray, frame_size: tuple[int, int]) -> bool:
    """Image (y down) -> field (y up) without mirroring has a NEGATIVE Jacobian determinant."""
    w, h = frame_size
    p = np.array([[w / 2, h / 2], [w / 2 + 10, h / 2], [w / 2, h / 2 + 10]], np.float64)
    q = cv2.perspectiveTransform(p.reshape(-1, 1, 2), H).reshape(-1, 2)
    u, v = q[1] - q[0], q[2] - q[0]
    return float(u[0] * v[1] - u[1] * v[0]) > 0


def _fit(img: np.ndarray, fld: np.ndarray, iters: int = 3) -> tuple[np.ndarray | None, float]:
    H, _ = cv2.findHomography(img, fld, 0)
    if H is None:
        return None, 1e9
    for _ in range(iters):  # move near-edge points to centres, refit:
        # want ground_center(H, img) == fld  <=>  foot point == fld + r * toward_camera
        target = fld + GOAL_RADIUS_MM * toward_camera(H, img)
        H, _ = cv2.findHomography(img, target, 0)
        if H is None:
            return None, 1e9
    centers = ground_center(H, img, GOAL_RADIUS_MM)
    return H, float(np.sqrt(np.mean(np.sum((centers - fld) ** 2, 1))))


@dataclass
class AutoCal:
    cal: Calibration
    rms_mm: float
    loo_mm: float            # leave-one-out error: honest accuracy on a goal not used in the fit
    n_goals: int
    assignment: list[tuple[str, tuple[float, float], tuple[float, float]]]  # (type, image px, field mm)


def auto_calibrate(goals: list[tuple[str, tuple[float, float], float]],
                   frame_size: tuple[int, int], min_goals: int = 6) -> AutoCal | None:
    """goals: (class name, bottom-centre px, conf). Returns the best non-mirrored fit or None."""
    by_type: dict[str, list[tuple[float, float]]] = {}
    for name, px, conf in sorted(goals, key=lambda g: -g[2]):
        if name in KNOWN and len(by_type.setdefault(name, [])) < len(KNOWN[name]):
            by_type[name].append(px)
    if sum(map(len, by_type.values())) < min_goals or "goal_center" not in by_type:
        return None
    types = list(by_type)
    options = [list(itertools.permutations(KNOWN[t], len(by_type[t]))) for t in types]
    best: tuple[float, np.ndarray, list] | None = None
    for combo in itertools.product(*options):
        img, fld, pairs = [], [], []
        for t, targets in zip(types, combo):
            for px, f in zip(by_type[t], targets):
                img.append(px); fld.append(f); pairs.append((t, px, f))
        img_a, fld_a = np.array(img, np.float64), np.array(fld, np.float64)
        H, rms = _fit(img_a, fld_a, iters=1)
        if H is None or mirrored(H, frame_size):
            continue
        if best is None or rms < best[0]:
            best = (rms, img_a, pairs)
    if best is None:
        return None
    _, img_a, pairs = best
    fld_a = np.array([p[2] for p in pairs], np.float64)
    H, rms = _fit(img_a, fld_a)
    errs = []
    for i in range(len(img_a)):
        m = np.arange(len(img_a)) != i
        Hi, _ = _fit(img_a[m], fld_a[m])
        if Hi is not None:
            errs.append(float(np.linalg.norm(ground_center(Hi, img_a[i:i + 1], GOAL_RADIUS_MM)[0] - fld_a[i])))
    cal = Calibration(H, rms, frame_size)
    return AutoCal(cal, rms, float(np.median(errs)) if errs else float("nan"), len(img_a), pairs)


class GoalPoints:
    """All goal detections of many frames, matched to the known goals in one go per fit."""

    def __init__(self, frames_goals: list[list[tuple[str, tuple[float, float], float]]]):
        self.pts = [(name, px) for goals in frames_goals for name, px, _ in goals if name in KNOWN]
        self.px = np.array([px for _, px in self.pts], np.float64).reshape(-1, 2)
        self.rows = {n: np.array([i for i, (m, _) in enumerate(self.pts) if m == n], int) for n in KNOWN}

    def inliers(self, H: np.ndarray, inlier_mm: float) -> dict[tuple[float, float], list[tuple[float, float]]]:
        """known goal -> the detections (px) that land within inlier_mm of it, its type's nearest goal."""
        hits: dict[tuple[float, float], list[tuple[float, float]]] = {}
        if not self.pts:
            return hits
        c = ground_center(H, self.px, GOAL_RADIUS_MM)
        near: list = [None] * len(self.pts)
        for name, rows in self.rows.items():
            if not len(rows):
                continue
            d = np.array(KNOWN[name], np.float64)[None] - c[rows][:, None]
            j = np.argmin(d[..., 0] ** 2 + d[..., 1] ** 2, axis=1)
            dj = d[np.arange(len(rows)), j]
            for i, k, ok in zip(rows, j, np.hypot(dj[:, 0], dj[:, 1]) <= inlier_mm):
                if ok:
                    near[i] = KNOWN[name][k]
        for (_, px), k in zip(self.pts, near):
            if k is not None:
                hits.setdefault(k, []).append(px)
        return hits


def consensus_calibrate(frames_goals: list[list[tuple[str, tuple[float, float], float]]],
                        frame_size: tuple[int, int], inlier_mm: float = 250.0) -> AutoCal | None:
    """Calibrate from many frames of the same camera view.

    Each frame proposes a fit; each proposal is scored by how many goal detections in ALL frames
    land within `inlier_mm` of a known goal of the same type. The winner is refit on every inlier,
    using the per-goal median image position (robust to clutter and occlusion in single frames).
    """
    proposals = [a for a in (auto_calibrate(g, frame_size) for g in frames_goals) if a is not None]
    if not proposals:
        return None

    points = GoalPoints(frames_goals)

    def inliers(H):
        return points.inliers(H, inlier_mm)

    scored = sorted(((sum(map(len, h.values())), p, h) for p in proposals for h in [inliers(p.cal.H)]),
                    key=lambda s: -s[0])
    _, best, hits = scored[0]
    for _ in range(2):  # refit on medians, then re-collect inliers with the better fit
        keys = [k for k, v in hits.items() if len(v) >= 2]
        if len(keys) < 5:
            break
        img = np.array([np.median(np.array(hits[k]), 0) for k in keys], np.float64)
        fld = np.array(keys, np.float64)
        H, rms = _fit(img, fld)
        if H is None or mirrored(H, frame_size):
            break
        errs = []
        for i in range(len(img)):
            m = np.arange(len(img)) != i
            Hi, _ = _fit(img[m], fld[m])
            if Hi is not None:
                errs.append(float(np.linalg.norm(ground_center(Hi, img[i:i + 1], GOAL_RADIUS_MM)[0] - fld[i])))
        name_of = {f: t for t, fs in KNOWN.items() for f in fs}
        best = AutoCal(Calibration(H, rms, frame_size), rms, float(np.median(errs)), len(img),
                       [(name_of[k], tuple(p), k) for k, p in zip(keys, img)])
        hits = inliers(H)
    return best
