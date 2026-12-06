"""Shot classification: is this frame the calibrated overhead view, and how far has it drifted?

ECC image alignment on small blurred grayscale frames. The same view scores close to 1,
broadcast cuts / zoomed operator shots score far lower.
The affine warp also corrects small camera drift, so positions stay accurate.
"""
from __future__ import annotations

import cv2
import numpy as np

SMALL = (160, 90)
OVERHEAD_MIN = float(__import__("os").environ.get("VEX_OVERHEAD_MIN", 0.85))


def small_gray(frame_bgr: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(cv2.resize(frame_bgr, SMALL, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)


class ShotClassifier:
    def __init__(self, reference_bgr: np.ndarray | None = None, *, ref_small: np.ndarray | None = None,
                 frame_size: tuple[int, int] | None = None):
        if reference_bgr is not None:
            self.ref = small_gray(reference_bgr)
            h, w = reference_bgr.shape[:2]
        else:
            self.ref = ref_small
            w, h = frame_size
        self.sx, self.sy = w / SMALL[0], h / SMALL[1]
        self.last = np.eye(2, 3, dtype=np.float32)

    def align(self, frame_bgr: np.ndarray) -> tuple[float, np.ndarray]:
        """Returns (score, 2x3 warp mapping REFERENCE px -> CURRENT px, full resolution)."""
        return self.align_small(small_gray(frame_bgr))

    def align_small(self, cur: np.ndarray) -> tuple[float, np.ndarray]:
        best = (0.0, None)
        for init in (self.last, np.eye(2, 3, dtype=np.float32)):
            try:
                s, w = cv2.findTransformECC(self.ref, cur, init.copy(), cv2.MOTION_AFFINE,
                                            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4), None, 5)
            except cv2.error:
                continue
            if s > best[0]:
                best = (float(s), w)
            if s >= OVERHEAD_MIN:
                break
        score, w = best
        if w is None:
            return 0.0, np.eye(2, 3)
        if score >= OVERHEAD_MIN:
            self.last = w
        full = w.astype(np.float64).copy()
        full[0, 2] *= self.sx
        full[1, 2] *= self.sy
        full[0, 1] *= self.sx / self.sy
        full[1, 0] *= self.sy / self.sx
        return score, full


def to_reference(warp_ref_to_cur: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Map current-frame px back into reference-frame px (where the homography lives)."""
    inv = cv2.invertAffineTransform(warp_ref_to_cur)
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    return pts @ inv[:, :2].T + inv[:, 2]
