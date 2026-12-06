"""Tracker for exactly 4 robots (2 red, 2 blue) in field coordinates (mm).

Per robot: a constant-velocity Kalman filter. Each overhead frame, detections are assigned to
robots with the Hungarian algorithm using distance, alliance (license-plate colour inside the
robot box, or the side of the Autonomous Line during auto), and appearance (colour histogram)
when re-acquiring a robot that has been out of sight. Off-camera / occluded robots coast and are
flagged `predicted`; `fill_gaps` later replaces coasting with interpolation between sightings.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .field import FIELD_HALF, in_midfield, side_of_auto_line

ROBOT_HALF_MM = 229.0
MAX_SPEED = 2500.0      # mm/s, generous for a V5 drivetrain
BASE_GATE = 450.0       # mm
NO_MATCH_BASE = float(__import__("os").environ.get("VEX_NO_MATCH", 1.0))   # see Tracker.step
USE_NO_MATCH = __import__("os").environ.get("VEX_USE_NO_MATCH", "0") == "1"   # off by default
INF = 1e6


@dataclass
class RobotDet:
    xy: np.ndarray                  # field mm (robot centre)
    conf: float
    alliance: str | None            # from plates (or auto-line side), None if unknown
    hist: np.ndarray | None         # appearance
    px: tuple[float, float]         # current-frame image px (for the video overlay)
    emb: np.ndarray | None = None   # DINOv2 fingerprint (L2-normalised)
    ally_fp: str | None = None      # alliance guessed from the fingerprint (no plate read): soft
    sam: str | None = None          # SAM 2 tracklet id (samlink.py)


SAM_BONUS = float(__import__("os").environ.get("VEX_SAM_BONUS", 0.6))     # keep following the same SAM 2 robot
SAM_PENALTY = float(__import__("os").environ.get("VEX_SAM_PEN", 2.0))     # take another track's SAM 2 robot


FP_ALLY_PENALTY = float(__import__("os").environ.get("VEX_FP_PEN", 1.5))   # cost of overruling it (~1.5 m)


GALLERY = 120          # fingerprints kept per track
GALLERY_MIN = 8        # ... before the gallery is trusted
W_GALLERY_REACQ = float(__import__("os").environ.get("VEX_W_GAL", 6.0))   # re-acquiring after > 0.5 s unseen
W_GALLERY_STEADY = 1.0  # tracked continuously: distance dominates
USE_GALLERY = __import__("os").environ.get("VEX_GALLERY", "0") == "1"   # off by default


@dataclass
class Track:
    tid: int
    alliance: str
    team: str
    x: np.ndarray = field(default_factory=lambda: np.zeros(4))       # x, y, vx, vy
    P: np.ndarray = field(default_factory=lambda: np.diag([1e6, 1e6, 1e6, 1e6]))
    t: float = 0.0
    last_seen: float = -1e9
    started: bool = False
    hist: np.ndarray | None = None
    px: tuple[float, float] | None = None
    gallery: list = field(default_factory=list)
    sam: str | None = None

    def look_distance(self, emb: np.ndarray | None) -> float | None:
        """1 - mean of the 3 best cosine similarities to this track's recent fingerprints."""
        if emb is None or len(self.gallery) < GALLERY_MIN or not USE_GALLERY:
            return None
        sims = np.asarray(self.gallery) @ emb
        top = np.sort(sims)[-3:]
        return float(1.0 - top.mean())

    def predict(self, t: float) -> None:
        dt = max(0.0, t - self.t)
        if dt == 0 or not self.started:
            self.t = t
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = 1500.0 ** 2  # accel noise (mm/s^2)^2
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + G @ G.T * q
        unseen = t - self.last_seen
        if unseen > 0.3:  # coasting: let velocity die out so robots don't fly away
            self.x[2:] *= np.exp(-dt / 0.5)
        lim = FIELD_HALF - ROBOT_HALF_MM * 0.6
        self.x[:2] = np.clip(self.x[:2], -lim, lim)
        self.t = t

    def update(self, det: RobotDet, t: float) -> None:
        if not self.started:
            self.x = np.array([det.xy[0], det.xy[1], 0.0, 0.0])
            self.P = np.diag([80.0 ** 2, 80.0 ** 2, 1000.0 ** 2, 1000.0 ** 2])
            self.started = True
        else:
            Hm = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
            R = np.eye(2) * 70.0 ** 2
            S = Hm @ self.P @ Hm.T + R
            K = self.P @ Hm.T @ np.linalg.inv(S)
            self.x = self.x + K @ (det.xy - Hm @ self.x)
            self.P = (np.eye(4) - K @ Hm) @ self.P
        self.t = t
        self.last_seen = t
        self.px = det.px
        if det.hist is not None:
            self.hist = det.hist if self.hist is None else 0.9 * self.hist + 0.1 * det.hist
        if det.sam is not None:
            self.sam = det.sam
        if det.emb is not None:
            self.gallery.append(det.emb)
            if len(self.gallery) > GALLERY:
                del self.gallery[0]


def appearance(img_bgr: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    x0, y0, x1, y1 = [int(v) for v in box]
    crop = img_bgr[max(0, y0):y1, max(0, x0):x1]
    if crop.size < 100:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [16, 4], [0, 180, 0, 256]).flatten()
    return h / max(h.sum(), 1e-9)


def hist_distance(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.5
    return float(cv2.compareHist(a.astype(np.float32), b.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA))


class Tracker:
    def __init__(self, teams: list[str]):
        if len(teams) != 4:
            raise ValueError("need 4 teams: red1,red2,blue1,blue2")
        self.tracks = [Track(0, "red", teams[0]), Track(1, "red", teams[1]),
                       Track(2, "blue", teams[2]), Track(3, "blue", teams[3])]

    def predict(self, t: float) -> None:
        for tr in self.tracks:
            tr.predict(t)

    def step(self, t: float, dets: list[RobotDet], auto: bool) -> list[tuple[int, int]]:
        """Predict to t, assign detections, update. Returns (track id, det index) matches."""
        self.predict(t)
        if not dets:
            return []
        n, m = len(self.tracks), len(dets)
        C = np.full((n, m), INF)
        # detections already explained by a robot tracked right now are reserved for it: a robot
        # that has been out of sight must not steal them (the main cause of identity jumps)
        reserved = [any(tr.started and t - tr.last_seen < 0.4 and np.linalg.norm(d.xy - tr.x[:2]) < 500
                        for tr in self.tracks) for d in dets]
        for i, tr in enumerate(self.tracks):
            for j, d in enumerate(dets):
                if reserved[j] and tr.started and t - tr.last_seen >= 0.5:
                    continue
                ally = d.alliance
                if ally is None and auto and not in_midfield(*d.xy):
                    # SG1/SG7: robots start and stay on their side through auto; the Midfield and the
                    # Autonomous Line itself may be entered by both alliances (SG8)
                    s = side_of_auto_line(*d.xy)
                    ally = s.value if s else None
                if ally is not None and ally != tr.alliance:
                    continue
                fp_cost = FP_ALLY_PENALTY if (ally is None and d.ally_fp and d.ally_fp != tr.alliance) else 0.0
                if not tr.started:
                    C[i, j] = 3.0 + (0.0 if ally == tr.alliance else 0.5) + fp_cost
                    continue
                unseen = t - tr.last_seen
                gate = min(BASE_GATE + MAX_SPEED * unseen, 4000.0)
                dist = float(np.linalg.norm(d.xy - tr.x[:2]))
                if dist > gate:
                    continue
                c = dist / 1000.0 + (0.0 if ally else 0.3) + fp_cost
                look = tr.look_distance(d.emb)
                if look is not None:
                    # fingerprint vs this track's own recent sightings: the same robot scores lower than
                    # another robot. Re-acquisitions lean on it hard (the main source of
                    # identity errors), steady tracking only lightly.
                    c += (W_GALLERY_REACQ if unseen > 0.5 else W_GALLERY_STEADY) * look
                else:
                    c += (1.5 if unseen > 0.5 else 0.4) * hist_distance(tr.hist, d.hist)
                if d.sam is not None:
                    if tr.sam == d.sam:
                        c = max(0.0, c - SAM_BONUS)
                    elif any(o is not tr and o.sam == d.sam and t - o.last_seen < 1.0 for o in self.tracks):
                        c += SAM_PENALTY
                C[i, j] = c
        # every track may also stay unmatched this frame, at a price that grows with how far its
        # robot could have gone: a track whose robot is hidden must not take a poor match (another
        # alliance's robot, someone who looks different) just because nothing else is left
        U = np.full((n, n), INF)
        for i, tr in enumerate(self.tracks):
            unseen = t - tr.last_seen if tr.started else 0.0
            U[i, i] = NO_MATCH_BASE + min(BASE_GATE + MAX_SPEED * unseen, 4000.0) / 1000.0 if tr.started else 3.6
        rows, cols = linear_sum_assignment(np.hstack([C, U]) if USE_NO_MATCH else C)
        out = []
        for i, j in zip(rows, cols):
            if j >= m or C[i, j] >= INF:
                continue
            self.tracks[i].update(dets[j], t)
            out.append((i, j))
        return out


def fill_gaps(samples: list[dict], max_gap_s: float = 30.0) -> None:
    """Offline: replace coasted positions with straight-line interpolation between sightings.

    samples: time-ordered dicts with keys t, x, y, status for ONE robot. Modified in place.
    """
    obs = [i for i, s in enumerate(samples) if s["status"] == "observed"]
    for a, b in zip(obs, obs[1:]):
        ta, tb = samples[a]["t"], samples[b]["t"]
        if b - a <= 1 or tb - ta > max_gap_s:
            continue
        for k in range(a + 1, b):
            f = (samples[k]["t"] - ta) / (tb - ta)
            samples[k]["x"] = samples[a]["x"] + f * (samples[b]["x"] - samples[a]["x"])
            samples[k]["y"] = samples[a]["y"] + f * (samples[b]["y"] - samples[a]["y"])
