"""Physics and rule sanity checks on a finished tracking result (stored in tracks.json meta["sanity"]).

  jumps          final-path moves > 40 cm in 0.1 s (a robot can't do that)
  too_fast_pct   final-path samples faster than VMAX (postprocess physics cap)
  wrong_side     samples on the other alliance's side of the Autonomous Line before driver control
                 (outside the shared Midfield, SG8)
  in_goal        samples with the robot centre within 10 cm of a goal centre
  overlap        sample pairs with two robot centres < 30 cm apart
  id_jumps       raw sightings of one robot that need impossible driving from its previous sighting
                 (the signature of an identity swap that the tracker did not catch)
  seen_pct       per robot, samples really observed
"""
from __future__ import annotations

import numpy as np

from .field import GOALS, in_midfield, side_of_auto_line
from .postprocess import VMAX_MM_S
from .track import MAX_SPEED


def physics_report(tracks: dict, states: list[dict]) -> dict:
    m = tracks["meta"]
    jumps = fast = n = wrong = in_goal = 0
    gx = np.array([[g.x, g.y] for g in GOALS])
    P = []
    for r in tracks["robots"]:
        xy = np.array([[s["x"], s["y"]] for s in r["samples"]], float)
        P.append(xy)
        if len(xy) < 2:
            continue
        step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        jumps += int((step > 400).sum())
        fast += int((step * 10 > VMAX_MM_S + 1).sum())
        n += len(step)
        in_goal += int((np.linalg.norm(xy[:, None] - gx[None], axis=2) < 100).any(1).sum())
        for s in r["samples"]:
            if s["t"] < m["driver_start"] and not in_midfield(s["x"], s["y"]):
                side = side_of_auto_line(s["x"], s["y"])
                wrong += side is not None and side.value != r["alliance"]
    L = min((len(p) for p in P), default=0)
    overlap = sum(int((np.linalg.norm(P[a][:L] - P[b][:L], axis=1) < 300).sum())
                  for a in range(len(P)) for b in range(a + 1, len(P))) if L else 0
    # one slot per robot in the state rows (not a fixed 4, so an extra robot row can't raise IndexError)
    idj, last = 0, [None] * max((len(s["robots"]) for s in states), default=0)
    for s in states:
        for k, r in enumerate(s["robots"]):
            if not r["obs"] or r["x"] is None:
                continue
            p = np.array([r["x"], r["y"]], float)
            if last[k] is not None:
                dt = s["t"] - last[k][0]
                idj += bool(dt <= 3 and np.linalg.norm(p - last[k][1]) > 1.3 * MAX_SPEED * dt + 400)
            last[k] = (s["t"], p)
    return {"jumps": jumps, "too_fast_pct": round(100 * fast / max(n, 1), 2), "wrong_side": int(wrong),
            "in_goal": in_goal, "overlap": overlap, "id_jumps": idj,
            "seen_pct": [r.get("observed_pct") for r in tracks["robots"]]}
