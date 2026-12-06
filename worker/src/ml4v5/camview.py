"""Which face of each wall Toggle does the camera see? Decided from the calibrated camera pose.

A Toggle is a triangular prism lying along its wall: one face
looks into the field (= its state), one looks out of the field (the "back"), one looks down. A camera standing
outside the field behind a wall sees that wall's toggle from behind: the colour facing it is the back face, not
the state (toggles.py decodes it from the start colour). This module decides that per toggle and per match from
the homography in calibration.json, with no manual file and no confirm step.

Camera pose: a 1-D search over the focal length (principal point at the image centre, square pixels) with
cv2.solvePnP on floor points mapped through the homography (grid + golden-section refinement), keeping the f that
reproduces it best (the closed-form Zhang decomposition alone is much less accurate).
Camera centre C = -R^T t in field mm.

Face model: the field face normal points into the field and up by FACE_ELEV degrees, the back face normal out of
the field and up by the same angle (equilateral prism resting on its down face: 30 deg). The camera sees the face
whose normal points most toward it (largest projected area). With a symmetric prism this reduces to "is the
camera beyond the toggle, on the outside of its wall?"; MARGIN_MM keeps cameras level with the wall literal.

Two physical checks gate a "back" decision (rule "geom+frame+start"):
  * frame: the toggle must project inside the image (a toggle below the frame edge is not seen at all; what the
    reader finds near it is something else, so decoding it as a back face is meaningless),
  * start: every toggle starts yellow and its back face is then red or blue, so a toggle seen from behind must
    read non-yellow at the start (>= START_SHARE of the readings in the first 6 s); otherwise the camera is in
    fact seeing the field face (or nothing usable) and the toggle stays literal.
    (Flawed: robots flip toggles 1-2 s into auto, so the first 6 s mostly show flipped toggles.)

Rule "outer" (default, the start orientation in toggles.py): the prism starts yellow on its field/upper face and the
quadrant owner's colour on its outer face. Back view = camera outside the wall + toggle in the frame + camera
elevation below OUTER_ELEV_MAX (higher up the upper state face dominates) + the
pre-start reads (<= PRE_START_S after the start, before any robot moves) are not mostly yellow. Back views decode
with the owner colour (toggles.back_view); the reads after the start are not used to decide.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .field import TOGGLES

FACE_ELEV = 30.0        # deg above horizontal of the field / back face normals (equilateral prism)
TOGGLE_Z = 60.0         # mm, centre height of the prism above the floor (only shifts angles slightly)
MARGIN_MM = 150.0       # camera must be this far beyond the toggle (outward) before the back face is used
EDGE_PX = 4.0           # toggle centre must project at least this far inside the frame
START_SHARE = 0.7       # share of non-yellow start readings a back view needs (toggles.calibrate_from_votes)
OUTER_ELEV_MAX = 45.0   # deg; above this the upper (state) face dominates even from behind (rule "outer")
RULES = ("geom", "geom+frame", "geom+frame+start", "outer")
DEFAULT_RULE = "outer"


@dataclass
class CameraPose:
    f: float                    # focal length, px
    C: np.ndarray               # camera centre, field mm (x, y, z up)
    R: np.ndarray               # field -> camera rotation
    t: np.ndarray
    reproj_px: float = 0.0      # RMS px between the pose's projection and the homography's

    def tilt_deg(self) -> float:
        """Angle of the optical axis below horizontal (90 = straight down)."""
        axis = self.R[2]        # camera z axis expressed in field coords
        return math.degrees(math.asin(max(-1.0, min(1.0, -axis[2]))))

    def project(self, X, frame_size) -> np.ndarray:
        w, h = frame_size
        cam = self.R @ np.asarray(X, float) + self.t
        return np.array([self.f * cam[0] / cam[2] + w / 2, self.f * cam[1] / cam[2] + h / 2])


def camera_pose(H_img2field, frame_size) -> CameraPose:
    """Camera pose (focal length, rotation, centre) that best reproduces an image->field (mm) floor homography."""
    import cv2
    w, h = frame_size
    G = np.linalg.inv(np.asarray(H_img2field, float))
    g = np.linspace(-1800, 1800, 13)
    fld = np.array([[x, y, 0.0] for x in g for y in g])
    img = (G @ np.c_[fld[:, :2], np.ones(len(fld))].T).T
    ok = img[:, 2] > 0 if np.median(img[:, 2]) > 0 else img[:, 2] < 0
    img = img[:, :2] / img[:, 2:3]
    ok &= (img[:, 0] > -0.25 * w) & (img[:, 0] < 1.25 * w) & (img[:, 1] > -0.25 * h) & (img[:, 1] < 1.25 * h)
    fld, img = fld[ok], img[ok]
    if len(fld) < 6:
        raise ValueError("too few field points in the frame to solve the camera pose")
    best = None
    def fit(f):
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
        okp, rv, tv = cv2.solvePnP(fld, img, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not okp:
            return None
        pr, _ = cv2.projectPoints(fld, rv, tv, K, None)
        return float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - img) ** 2, axis=1)))), f, rv, tv

    grid = np.geomspace(0.3 * w, 6 * w, 80)
    for f in grid:
        r = fit(f)
        if r and (best is None or r[0] < best[0]):
            best = r
    if best is None:
        raise ValueError("solvePnP failed for every focal length")
    lo, hi = math.log(best[1] / (grid[1] / grid[0])), math.log(best[1] * (grid[1] / grid[0]))
    for _ in range(40):                                   # golden-section refinement in log f
        a, b = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        ra, rb = fit(math.exp(a)), fit(math.exp(b))
        ea, eb = ra[0] if ra else 1e18, rb[0] if rb else 1e18
        if ea < eb:
            hi = b
        else:
            lo = a
        for r in (ra, rb):
            if r and r[0] < best[0]:
                best = r
    e, f, rv, tv = best
    R = cv2.Rodrigues(rv)[0]
    t = tv.reshape(3)
    return CameraPose(float(f), -R.T @ t, R, t, e)


def _inward(tx: float, ty: float) -> np.ndarray:
    """Unit vector from a wall toggle into the field."""
    return -np.array([np.sign(tx) if abs(tx) > abs(ty) else 0.0, np.sign(ty) if abs(ty) >= abs(tx) else 0.0])


def face_scores(C, tx: float, ty: float, elev: float = FACE_ELEV, z: float = TOGGLE_Z) -> dict[str, float]:
    """cos(angle) between the camera direction and the field / back face normals of a toggle at (tx, ty)."""
    inward = _inward(tx, ty)
    v = np.asarray(C, float) - np.array([tx, ty, z])
    v /= np.linalg.norm(v)
    ce, se = math.cos(math.radians(elev)), math.sin(math.radians(elev))
    n_field = np.array([*(inward * ce), se])
    n_back = np.array([*(-inward * ce), se])
    return {"field": float(v @ n_field), "back": float(v @ n_back)}


def toggle_views(H_img2field, frame_size, start_votes: dict[str, dict] | None = None, rule: str = DEFAULT_RULE,
                 elev: float = FACE_ELEV, margin: float = MARGIN_MM, pre_votes: dict[str, dict] | None = None,
                 elev_max: float = OUTER_ELEV_MAX) -> dict:
    """{"views": {quadrant: "field" | "back"}, "detail": {...}, "camera": {...}} for every toggle.
    start_votes: colours read per toggle in the first seconds after the start (rule "geom+frame+start").
    pre_votes: colours read before any robot moved (rule "outer"); detail[q]["start_color"] = colour a back view
    shows while the toggle is yellow (the quadrant owner's colour, rule "outer")."""
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; one of {RULES}")
    from .field import QUADRANT_COLOR
    pose = camera_pose(H_img2field, frame_size)
    w, h = frame_size
    C = pose.C.copy()
    C[2] = abs(C[2])
    out = {"rule": rule, "views": {}, "detail": {},
           "camera": {"x": round(float(C[0])), "y": round(float(C[1])), "z": round(float(C[2])), "f_px": round(pose.f),
                      "tilt_deg": round(pose.tilt_deg(), 1), "reproj_px": round(pose.reproj_px, 1)}}
    for tg in TOGGLES:
        sc = face_scores(C, tg.x, tg.y, elev)
        beyond = float(-(C[:2] - [tg.x, tg.y]) @ _inward(tg.x, tg.y))     # mm the camera stands outside the toggle
        px = pose.project([tg.x, tg.y, TOGGLE_Z], frame_size)
        in_frame = bool(EDGE_PX <= px[0] <= w - EDGE_PX and EDGE_PX <= px[1] <= h - EDGE_PX)
        el = math.degrees(math.atan2(C[2] - TOGGLE_Z, math.hypot(C[0] - tg.x, C[1] - tg.y)))
        votes = Counter((start_votes or {}).get(tg.quadrant) or {})
        n = sum(votes.values())
        non_y = (n - votes.get("yellow", 0)) / n if n else 0.0
        pre = Counter((pre_votes or {}).get(tg.quadrant) or {})
        geom_back = sc["back"] > sc["field"] and beyond > margin
        back, why = geom_back, "camera outside this wall" if geom_back else "camera on the field side"
        if back and ("frame" in rule or rule == "outer") and not in_frame:
            back, why = False, "toggle outside the frame"
        if back and "start" in rule and non_y < START_SHARE:
            back, why = False, f"start reads {round(100 * non_y)}% non-yellow (< {round(100 * START_SHARE)}%)"
        if back and rule == "outer" and el >= elev_max:
            back, why = False, f"camera {el:.0f} deg up (>= {elev_max:.0f}): the upper state face dominates"
        if back and rule == "outer" and pre and pre.most_common(1)[0][0] == "yellow":
            back, why = False, f"pre-start reads mostly yellow {dict(pre)}: the camera sees the state face"
        out["views"][tg.quadrant] = "back" if back else "field"
        out["detail"][tg.quadrant] = {"beyond_mm": round(beyond), "field": round(sc["field"], 3), "back": round(sc["back"], 3),
                                      "px": [round(float(px[0])), round(float(px[1]))], "in_frame": in_frame,
                                      "elev_deg": round(el, 1), "start_non_yellow": round(non_y, 2),
                                      "pre_start": dict(pre), "why": why}
        if back and rule == "outer":
            out["detail"][tg.quadrant]["start_color"] = QUADRANT_COLOR[tg.quadrant].value
    return out


def match_views(an: Path, start_votes: dict[str, dict] | None = None, rule: str = DEFAULT_RULE,
                pre_votes: dict[str, dict] | None = None) -> dict:
    cal = json.loads((an / "calibration.json").read_text())
    return toggle_views(cal["H"], cal.get("frame_size", (1280, 720)), start_votes, rule, pre_votes=pre_votes)
