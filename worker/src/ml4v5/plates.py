"""Which robot box a number plate belongs to: one plate, one robot.

Counting a plate for every box that (padded) holds it leaks the other alliance's colour onto a robot that
is merely touching.
"""
from __future__ import annotations

import numpy as np

PAD = 0.1        # a plate may stick out of its robot's box by this share of the box
CLEARLY = 0.6    # in several boxes: the nearest centre wins only if its (box-relative) distance is < this x the next


def assign(plate, boxes) -> int | None:
    """Index of the one robot box the plate box belongs to; None when no box or no clear winner."""
    x, y = (plate[0] + plate[2]) / 2, (plate[1] + plate[3]) / 2

    def holding(pad: float) -> list[int]:
        out = []
        for j, b in enumerate(boxes):
            px, py = pad * (b[2] - b[0]), pad * (b[3] - b[1])
            if b[0] - px <= x <= b[2] + px and b[1] - py <= y <= b[3] + py:
                out.append(j)
        return out

    cand = holding(0.0) or holding(PAD)
    if len(cand) < 2:
        return cand[0] if cand else None
    d = sorted((float(np.hypot((x - (b[0] + b[2]) / 2) / max(b[2] - b[0], 1e-6), (y - (b[1] + b[3]) / 2) / max(b[3] - b[1], 1e-6))), j)
               for j in cand for b in [boxes[j]])
    return d[0][1] if d[0][0] < CLEARLY * d[1][0] else None


def alliances(plates: list[tuple[str, object]], boxes) -> list[str | None]:
    """Per robot box, the alliance most of its own plates show. plates: (class name, box)."""
    n = [{"plate_red": 0, "plate_blue": 0} for _ in boxes]
    for name, p in plates:
        j = assign(p, boxes)
        if j is not None and name in n[j]:
            n[j][name] += 1
    return ["red" if c["plate_red"] > c["plate_blue"] else "blue" if c["plate_blue"] > c["plate_red"] else None for c in n]
