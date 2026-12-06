"""Scouting stats and rule checks from the robot paths, using the Override game manual (v2.1).

All checks are on the robot CENTRE from video, so they're flagged as "possible" for a human to
confirm - a robot's frame can cross a line while its centre hasn't, and vice versa.

  SG7   Autonomous Period: no contact with tiles on the opponents' side of the Autonomous Line.
        Flagged when a robot's whole footprint is past the line (centre > half a robot beyond the
        tape) for >= 0.5 s and it isn't in the Midfield (SG8 lets both alliances use it).
  SG13  Driver Control: robots may only *momentarily* enter an opposing Load Zone.
        Flagged when a robot stays >= 3 s in an opposing Load Zone.
  SC6   End of match: each robot at least partially in the Midfield earns 8 points (Endgame =
        last 10 s, SG12).
Stats (driver control only): own side / Midfield / their side %,
distance driven, top speed (2 s window), time in own Load Zones.
"""
from __future__ import annotations

import math

import numpy as np

from .field import (AUTO_LINE_HALF, ENDGAME_S, ROBOT_START_MM, in_load_zone, in_midfield, midfield_gap,
                    side_of_auto_line)

AUTO_S, DRIVER_S = 15.0, 105.0
SG7_MIN_S, SG13_MIN_S = 0.5, 3.0


def period_of(t: float, start: float, driver_start: float) -> str:
    """"auto" or "driver" for a moment of the match, ONE rule for stacks.json and scouting.json.
    Auto is half-open [start, start + 15 s); the pause before driver control belongs to auto (nothing can be
    scored in it, so a change seen then was made in auto)."""
    return "auto" if t < max(start + AUTO_S, driver_start) else "driver"


def _runs(mask: np.ndarray, t: np.ndarray, min_s: float):
    out, start = [], None
    for i, m in enumerate(np.r_[mask, False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            if t[i - 1] - t[start] >= min_s:
                out.append((float(t[start]), float(t[i - 1])))
            start = None
    return out


def analyze_rules(robots: list[dict], meta: dict) -> dict:
    a0, d0 = meta["start"], meta["driver_start"]
    end = d0 + DRIVER_S
    flags, stats = [], []
    mid_end = {"red": 0, "blue": 0}
    for r in robots:
        s = r["samples"]
        if not s:
            stats.append({"team": r["team"]}); continue
        t = np.array([q["t"] for q in s]); xy = np.array([[q["x"], q["y"]] for q in s], float)
        conf = np.array([q.get("c", 1.0) for q in s])
        ally = r["alliance"]
        # SG7: whole robot past the Autonomous Line during auto, outside the Midfield
        auto = (t >= a0) & (t < a0 + AUTO_S)
        beyond = np.array([(x + y) / math.sqrt(2) * (1 if ally == "red" else -1) for x, y in xy])
        past = beyond > AUTO_LINE_HALF + ROBOT_START_MM / 2
        sg7 = auto & past & ~np.array([in_midfield(x, y) for x, y in xy])
        for t0, t1 in _runs(sg7, t, SG7_MIN_S):
            sure = float(conf[(t >= t0) & (t <= t1)].mean())
            flags.append({"rule": "SG7", "team": r["team"], "alliance": ally, "t0": t0, "t1": t1,
                          "text": "crossed the Autonomous Line during auto", "confidence": round(sure, 2)})
        # SG13: lingering in an opposing Load Zone during driver control
        drive = (t >= d0) & (t <= end)
        lz = np.array([in_load_zone(x, y, pad=ROBOT_START_MM / 2) for x, y in xy], object)   # "at least partially within"
        opp = np.array([z is not None and z.value != ally for z in lz])
        for t0, t1 in _runs(drive & opp, t, SG13_MIN_S):
            sure = float(conf[(t >= t0) & (t <= t1)].mean())
            flags.append({"rule": "SG13", "team": r["team"], "alliance": ally, "t0": t0, "t1": t1,
                          "text": f"stayed {t1 - t0:.1f} s in the opposing Load Zone", "confidence": round(sure, 2)})
        # territory split + movement stats over driver control
        sides = [side_of_auto_line(x, y) for x, y in xy]
        mid = np.array([in_midfield(x, y, pad=ROBOT_START_MM / 2) for x, y in xy])
        own = np.array([sd is not None and sd.value == ally for sd in sides]) & ~mid
        theirs = np.array([sd is not None and sd.value != ally for sd in sides]) & ~mid
        n = max(1, int(drive.sum()))
        step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        dt = np.diff(t)
        sp = np.convolve(step, np.ones(20), "same") / np.maximum(np.convolve(dt, np.ones(20), "same"), 1e-6)
        dmask = drive[1:]
        own_lz = np.array([z is not None and z.value == ally for z in lz])
        # SC6 at the end of the match: at least partially in the Midfield
        last = s[int(np.argmin(np.abs(t - end)))]
        gap = midfield_gap(last["x"], last["y"], last.get("h"))          # footprint at its heading
        in_mid_end = bool(abs(t[int(np.argmin(np.abs(t - end)))] - end) < 1.0 and gap <= 0)
        mid_end[ally] += in_mid_end
        stats.append({
            "team": r["team"], "alliance": ally,
            "driver_own_pct": round(100 * float((own & drive).sum()) / n),
            "driver_mid_pct": round(100 * float((mid & drive).sum()) / n),
            "driver_their_pct": round(100 * float((theirs & drive).sum()) / n),
            "distance_m": round(float(step[dmask].sum()) / 1000, 1),
            "top_speed_m_s": round(float(sp[dmask].max()) / 1000, 2) if dmask.any() else 0.0,
            "own_load_zone_s": round(float((own_lz & drive).sum()) * 0.1, 1),
            "ended_in_midfield": in_mid_end,
            "midfield_gap_mm": round(gap),
            "seen_pct": r.get("observed_pct"),
        })
    return {"flags": sorted(flags, key=lambda f: f["t0"]), "stats": stats,
            "endgame": {"t0": end - ENDGAME_S, "t1": end, "midfield_robots": mid_end,
                        "midfield_points": {k: 8 * v for k, v in mid_end.items()}}}
