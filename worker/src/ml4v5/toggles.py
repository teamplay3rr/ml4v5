"""Toggle state decoding for the near-wall toggle.

A Toggle is a triangular prism with red, blue and yellow faces: one faces the field (its state),
one faces back toward the camera/outside, one faces down. A low camera behind the near wall sees
the BACK face. Rotating the prism one step moves every face one position around the triangle
(field -> back -> down or the reverse), so the colors keep a fixed cyclic order and the back face
is always "the next color after the field color" in that order, whichever way it's flipped.

Every toggle starts the match yellow. So the back color seen on the first frame (X) plus the
rotation fully determines what the camera sees for each state, per toggle and per video:
    state yellow -> sees X,  state X -> sees Z,  state Z -> sees yellow   (Z = remaining color)
If the first frame shows yellow, the camera sees the field face directly (high/top-down view).

Low cameras can see the BACK face: the colour facing the camera is the wrong one, the real state
faces the field. Which toggles that applies to is set per match (ml4v5.stacks, toggle_view.json); the
other toggles are read literally.

Start colour of the back face (observed on video crops): every toggle starts with
yellow on its field/upper face and the QUADRANT OWNER's colour on the face pointing out of the field (the third,
the other alliance's colour, points down into the field). So a low camera behind a toggle's wall sees red on the red
quadrants and blue on the blue ones at the start; a near-top-down camera sees mostly the yellow upper face, and a
field-side camera sees the yellow state face. With succ = yellow -> owner -> other -> yellow the outer face is
always succ(state) (e.g. upper/outer yellow/red -> red/blue -> blue/yellow), so a back view decodes
with from_start_color(owner) and needs no start reading (back_view). Reading the start colour from the first
seconds AFTER the start is wrong: robots flip toggles within 1-2 s of auto (START_WINDOW_S reads are contaminated);
only reads up to PRE_START_S after the start show the start face.
"""
from __future__ import annotations

from dataclasses import dataclass

COLORS = ("red", "blue", "yellow")


@dataclass(frozen=True)
class ToggleView:
    direct: bool                       # camera sees the field-facing side
    seen_to_state: dict[str, str]      # visible color -> real state

    @classmethod
    def from_start_color(cls, seen_at_start: str) -> "ToggleView":
        """Calibrate from the color seen while the toggle is known to be yellow (match start)."""
        if seen_at_start not in COLORS:
            raise ValueError(f"unknown color {seen_at_start!r}")
        if seen_at_start == "yellow":
            return cls(True, {c: c for c in COLORS})
        x = seen_at_start
        z = next(c for c in COLORS if c not in ("yellow", x))
        # state -> seen:  yellow->x, x->z, z->yellow ; invert it
        return cls(False, {x: "yellow", z: x, "yellow": z})

    def state(self, seen: str) -> str:
        return self.seen_to_state[seen]


def calibrate_from_votes(colors_seen_at_start: list[str], min_share: float = 0.7) -> ToggleView | None:
    """Majority vote over the first ~2 s of detections; None if unclear (ask the user)."""
    votes = [c for c in colors_seen_at_start if c in COLORS]
    if not votes:
        return None
    best = max(COLORS, key=votes.count)
    if votes.count(best) / len(votes) < min_share:
        return None
    return ToggleView.from_start_color(best)


def back_view(owner: str) -> ToggleView:
    """Decoder for a toggle seen from outside its wall (the outer face): that face shows the quadrant owner's colour
    while the toggle is yellow (the start orientation), and rotating the prism keeps outer = succ(state)."""
    if owner not in ("red", "blue"):
        raise ValueError(f"owner must be red or blue, not {owner!r}")
    return ToggleView.from_start_color(owner)


START_WINDOW_S = 6.0      # "start" check window (camview rule geom+frame+start); robots flip toggles inside it
PRE_START_S = 0.5         # reads up to this long after the start still show the start orientation


