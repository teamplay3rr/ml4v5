"""V5RC Override field model.

Coordinates use the VEX GPS frame: millimetres, origin at field centre, +x toward the
blue alliance wall, +y toward the "top" wall (as drawn in VEXcode's Override playground).
Red alliance station = -x wall, blue = +x wall. The Autonomous Line runs diagonally,
red side is x + y < 0.

Element positions come from the VEXcode V5RC Override playground (api.vex.com).
Values marked APPROX are not published there and should be confirmed against
Appendix A of the game manual.
"""
from __future__ import annotations

import math

from dataclasses import dataclass
from enum import Enum

FIELD_HALF = 1800.0          # interior half-width of a 12' field in the GPS frame
MIDFIELD_R = 585.0           # Midfield = DIAMOND |x|+|y| <= 585: inner edge of the white tape square
                             # (manual: "bounded by the inner edges"), measured on the official field CAD
MIDFIELD_HALF = MIDFIELD_R   # kept for older callers
LOAD_ZONE_RADIUS = 350.0     # kept for older callers; prefer in_load_zone()
# Load Zone (manual: volume bounded by the perimeter and the OUTER edges of the tape), from the CAD:
LOAD_ZONE_X = 1495.0         # |x| >= 1495 (tape outer edge 314 mm in from the alliance wall) ...
LOAD_ZONE_Y = 1167.0         # ... and |y| >= 1167 (633 mm along the wall from each corner)
LOAD_ZONE_DEPTH = FIELD_HALF - LOAD_ZONE_X
LOAD_ZONE_LENGTH = FIELD_HALF - LOAD_ZONE_Y
AUTO_LINE_HALF = 32.0        # Autonomous Line = the pair of tapes + the gap: |x+y|/sqrt2 <= 32 mm (CAD)
ROBOT_START_MM = 457.2       # SG1: start inside 18" x 18" x 18"
ROBOT_MAX_MM = 609.6         # SG2: never larger than a 24" x 24" footprint
ENDGAME_S = 10.0             # Endgame = last 10 s of the match (SG12)


class Alliance(str, Enum):
    RED = "red"
    BLUE = "blue"


class GoalKind(str, Enum):
    CENTER = "center"        # tall neutral Midfield Goal (222.7 mm)
    NEUTRAL = "neutral"      # quadrant neutral Goal (146.5 mm)
    ALLIANCE = "alliance"    # alliance-colored Goal (82.5 mm)


@dataclass(frozen=True)
class Goal:
    id: str
    x: float
    y: float
    kind: GoalKind
    color: Alliance | None   # only for alliance Goals
    quadrant: str | None     # None for the center Goal (it is in the Midfield)


@dataclass(frozen=True)
class Toggle:
    id: str
    x: float
    y: float
    quadrant: str


@dataclass(frozen=True)
class Loader:
    id: str
    x: float
    y: float
    alliance: Alliance


# Quadrants are the four triangles between the diagonals; named by the wall they touch.
# Each holds one alliance Goal + one neutral Goal + one Toggle.
QUADRANT_COLOR = {"left": Alliance.RED, "bottom": Alliance.RED, "top": Alliance.BLUE, "right": Alliance.BLUE}

GOALS: tuple[Goal, ...] = (
    Goal("center", 0, 0, GoalKind.CENTER, None, None),
    Goal("left_red", -1200, -600, GoalKind.ALLIANCE, Alliance.RED, "left"),
    Goal("left_neutral", -1200, 600, GoalKind.NEUTRAL, None, "left"),
    Goal("bottom_red", -600, -1200, GoalKind.ALLIANCE, Alliance.RED, "bottom"),
    Goal("bottom_neutral", 600, -1200, GoalKind.NEUTRAL, None, "bottom"),
    Goal("right_blue", 1200, 600, GoalKind.ALLIANCE, Alliance.BLUE, "right"),
    Goal("right_neutral", 1200, -600, GoalKind.NEUTRAL, None, "right"),
    Goal("top_blue", 600, 1200, GoalKind.ALLIANCE, Alliance.BLUE, "top"),
    Goal("top_neutral", -600, 1200, GoalKind.NEUTRAL, None, "top"),
)

TOGGLES: tuple[Toggle, ...] = (
    Toggle("top", 0, 1780, "top"),
    Toggle("right", 1780, 0, "right"),
    Toggle("bottom", 0, -1780, "bottom"),
    Toggle("left", -1780, 0, "left"),
)

LOADERS: tuple[Loader, ...] = (
    Loader("red_top", -1754, 1493, Alliance.RED),          # positions from the official field CAD
    Loader("red_bottom", -1754, -1493, Alliance.RED),
    Loader("blue_top", 1754, 1493, Alliance.BLUE),
    Loader("blue_bottom", 1754, -1493, Alliance.BLUE),
)

GOALS_BY_ID = {g.id: g for g in GOALS}
TOGGLES_BY_QUADRANT = {t.quadrant: t for t in TOGGLES}

# Field points that are easy to click in a video frame, for homography calibration.
CALIBRATION_POINTS: dict[str, tuple[float, float]] = {
    "corner_top_left": (-FIELD_HALF, FIELD_HALF),
    "corner_top_right": (FIELD_HALF, FIELD_HALF),
    "corner_bottom_right": (FIELD_HALF, -FIELD_HALF),
    "corner_bottom_left": (-FIELD_HALF, -FIELD_HALF),
    **{f"goal_{g.id}": (g.x, g.y) for g in GOALS},
    **{f"toggle_{t.id}": (t.x, t.y) for t in TOGGLES},
}


def in_field(x: float, y: float, margin: float = 0.0) -> bool:
    return abs(x) <= FIELD_HALF + margin and abs(y) <= FIELD_HALF + margin


def in_midfield(x: float, y: float, pad: float = 0.0) -> bool:
    """True if a point (or a robot of radius `pad` centred there) is at least partly in the Midfield diamond."""
    return abs(x) + abs(y) <= MIDFIELD_R + pad * 2 ** 0.5


def midfield_gap(x: float, y: float, heading_deg: float | None, half: float = ROBOT_START_MM / 2) -> float:
    """How far (mm of |x|+|y|) the robot's footprint is from the Midfield diamond: <= 0 = at least partly in (SC6).

    The footprint is the 18" square (SG1) turned to the tracked heading, so a robot whose corner points at the
    diamond reaches 2 x half further than its centre, one square to it only half x sqrt2.
    Without a heading the smallest reach is used."""
    c = abs(x) + abs(y)
    if heading_deg is None:
        return c - MIDFIELD_R - half * 2 ** 0.5
    th = math.radians(heading_deg)
    ux, uy, vx, vy = math.cos(th), math.sin(th), -math.sin(th), math.cos(th)
    best = c
    n = 12                                      # points per side (exact at the corners, < 5 mm off between)
    for sa, sb, ta, tb in ((1, 1, 1, -1), (1, -1, -1, -1), (-1, -1, -1, 1), (-1, 1, 1, 1)):
        for i in range(n + 1):
            f = i / n
            a = sa + (ta - sa) * f
            b = sb + (tb - sb) * f
            px, py = x + half * (a * ux + b * vx), y + half * (a * uy + b * vy)
            best = min(best, abs(px) + abs(py))
    return best - MIDFIELD_R


def quadrant_of(x: float, y: float) -> str:
    """Which triangular quadrant a point is in (ignores the Midfield)."""
    if abs(x) >= abs(y):
        return "right" if x > 0 else "left"
    return "top" if y > 0 else "bottom"


def side_of_auto_line(x: float, y: float) -> Alliance | None:
    """Which alliance's side a point is on; None when it is on the Autonomous Line itself."""
    s = x + y
    if abs(s) / 2 ** 0.5 <= AUTO_LINE_HALF:
        return None
    return Alliance.RED if s < 0 else Alliance.BLUE


def in_load_zone(x: float, y: float, pad: float = 0.0) -> Alliance | None:
    """Alliance whose Load Zone contains the point (or a robot of half-size `pad` centred there)."""
    if abs(x) >= LOAD_ZONE_X - pad and abs(y) >= LOAD_ZONE_Y - pad:
        return Alliance.RED if x < 0 else Alliance.BLUE
    return None


def nearest_loader(x: float, y: float) -> tuple[Loader, float]:
    best = min(LOADERS, key=lambda l: (l.x - x) ** 2 + (l.y - y) ** 2)
    return best, ((best.x - x) ** 2 + (best.y - y) ** 2) ** 0.5


def zone_of(x: float, y: float) -> str:
    """Human-readable zone label used in reports, e.g. 'midfield', 'load_zone:red_top', 'quadrant:left'."""
    if in_load_zone(x, y):
        loader, _ = nearest_loader(x, y)
        return f"load_zone:{loader.id}"
    if in_midfield(x, y):
        return "midfield"
    return f"quadrant:{quadrant_of(x, y)}"
