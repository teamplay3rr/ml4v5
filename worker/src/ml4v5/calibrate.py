"""Image <-> field mapping for a fixed camera.

The user clicks >= 4 known field points (see field.CALIBRATION_POINTS) in one frame.
A homography is fitted from image pixels to the GPS field plane (mm).

A homography maps the *floor plane* only. A robot's bounding box is projected using the
bottom-centre of the box (where it touches the floor), which is the standard trick for
ground-plane tracking from an elevated camera.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .field import CALIBRATION_POINTS


@dataclass
class Calibration:
    H: np.ndarray            # 3x3, image px -> field mm
    reproj_mm: float         # RMS error of the clicked points, in field mm
    frame_size: tuple[int, int]

    @classmethod
    def fit(cls, clicks: dict[str, tuple[float, float]], frame_size: tuple[int, int]) -> "Calibration":
        names = [n for n in clicks if n in CALIBRATION_POINTS]
        if len(names) < 4:
            raise ValueError(f"need at least 4 known points, got {len(names)}: {names}")
        img = np.array([clicks[n] for n in names], dtype=np.float64)
        fld = np.array([CALIBRATION_POINTS[n] for n in names], dtype=np.float64)
        method = cv2.RANSAC if len(names) >= 6 else 0
        H, _ = cv2.findHomography(img, fld, method, 80.0)
        if H is None:
            raise ValueError("homography fit failed (points collinear or duplicated?)")
        proj = cv2.perspectiveTransform(img.reshape(-1, 1, 2), H).reshape(-1, 2)
        rms = float(np.sqrt(np.mean(np.sum((proj - fld) ** 2, axis=1))))
        return cls(H, rms, frame_size)

    def to_field(self, pts_px: np.ndarray) -> np.ndarray:
        """(N,2) image pixels -> (N,2) field mm."""
        pts = np.asarray(pts_px, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)

    def to_image(self, pts_mm: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_mm, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, np.linalg.inv(self.H)).reshape(-1, 2)

    def box_to_field(self, xyxy: np.ndarray) -> np.ndarray:
        """Detection boxes (N,4 x1,y1,x2,y2) -> floor contact point in field mm."""
        b = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
        foot = np.stack([(b[:, 0] + b[:, 2]) / 2, b[:, 3]], axis=1)
        return self.to_field(foot)

    def to_json(self) -> dict:
        return {"H": self.H.tolist(), "reproj_mm": self.reproj_mm, "frame_size": list(self.frame_size)}

    @classmethod
    def from_json(cls, d: dict) -> "Calibration":
        return cls(np.array(d["H"], dtype=np.float64), float(d["reproj_mm"]), tuple(d["frame_size"]))

    def save(self, path: Path) -> None:
        from .jsonio import write_json
        write_json(path, self.to_json(), compact=False, indent=2)      # atomic write

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        return cls.from_json(json.loads(path.read_text()))


def draw_field_overlay(frame: np.ndarray, cal: Calibration) -> np.ndarray:
    """Project the field outline, goals and toggles back onto the frame to eyeball the fit."""
    from .field import FIELD_HALF, GOALS, MIDFIELD_R, TOGGLES

    out = frame.copy()
    h = FIELD_HALF
    m = MIDFIELD_R
    for poly, color in (
        ([(-h, -h), (h, -h), (h, h), (-h, h)], (255, 255, 255)),
        ([(m, 0), (0, m), (-m, 0), (0, -m)], (0, 220, 255)),
    ):
        px = cal.to_image(np.array(poly)).astype(np.int32)
        cv2.polylines(out, [px], True, color, 2)
    for a, b in (((-h, -h), (h, h)), ((-h, h), (h, -h))):
        p = cal.to_image(np.array([a, b])).astype(int)
        cv2.line(out, tuple(p[0]), tuple(p[1]), (200, 200, 200), 1)
    for g in GOALS:
        p = cal.to_image(np.array([[g.x, g.y]]))[0].astype(int)
        col = {"red": (0, 0, 255), "blue": (255, 0, 0)}.get(g.color.value if g.color else "", (0, 255, 0))
        cv2.circle(out, tuple(p), 9, col, 2)
    for t in TOGGLES:
        p = cal.to_image(np.array([[t.x, t.y]]))[0].astype(int)
        cv2.drawMarker(out, tuple(p), (255, 0, 255), cv2.MARKER_DIAMOND, 18, 2)
    return out
