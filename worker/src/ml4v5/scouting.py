"""Scouting stats per match -> data/analysis/<m>/scouting.json.

  python -m ml4v5.scouting <match> <match> ...      (the scouting stage of the cloud run; no names = every match)

Order: tracking -> stacks -> scouting. Reads tracks.json (robot paths, rules, official) and stacks.json
(credited stack changes, decoded toggle readings); it never changes either. Runs in about a second per match.

Definitions (constants below; every stat carries its n):
- Periods: auto = [start, start + 15 s); driver = [driver_start, driver_start + 105 s] (match end, SC1: scored as
  at 0:00). Time between auto and driver (field reset pause) is not match time; an event in it is labelled auto
  (rules.period_of, the same rule stacks.json uses).
- Toggle state: stacks.json's decoded readings (about 1 per second). A colour counts only once it is read on
  TOGGLE_HOLD consecutive readings (single-reading blips are noise); the state is held through read gaps.
  % red / yellow / blue = share of match time (auto + driver) in each debounced state; n = readings used;
  coverage_pct = distinct match SECONDS with a reading / 120 s (reads are dense near the period ends).
- Flip = a change of the debounced state inside match time. Credited to the robot whose footprint is closest to the
  toggle within TOUCH_MM, over [previous reading - 0.5 s, flip reading + 0.5 s]; else team null (nobody seen).
- Toggle attempt = a robot's footprint within TOUCH_MM of a toggle for >= ATTEMPT_MIN_S (gaps < MERGE_GAP_S merged).
  Own alliance's toggle (quadrant colour, manual Figure Q-1) = defend, the other alliance's = attack.
  Defend FAILS if, during the attempt, the toggle flips to a colour other than the defender's ("own toggle
  flips while defending"; a flip TO the defender's colour is the defender setting it, not a failure).
  Attack SUCCEEDS if the toggle flips to a non-owner colour within ATTACK_WINDOW_S of the attempt start.
  A toggle read on < MIN_COVERAGE_PCT of match seconds ("read": false, e.g. hidden behind a robot or out of frame)
  can't show its flips, so attempts on it are listed with success null and counted as "unjudged", not in n.
- Park (SC6): robots.rules.stats[].ended_in_midfield from tracks.json (rules.py: footprint at least partly in the
  Midfield diamond at match end, robot half-size pad), 8 points (SC6 / scoring table).
- Points: stack points credited by stacks.json (yellow halves valued by the final toggle owner, as stacks does) +
  8 for a park. auto = credited auto stack points; driver = credited driver stack points + park.
- Loader cycle (simple form): an own-Load-Zone visit (footprint partly inside, >= LZ_MIN_S) -> the robot's
  next credited scoring change (add/cover/cup) 1-30 s after the visit starts (CYCLE_MIN_S..CYCLE_MAX_S), driver
  control only; lap = score t - visit start (a score < 1 s after entering was made on the way in);
  one lap per visit and a scoring change closes at most one visit (the latest one before it).
- Territory: rules.py's driver-control split (own side / Midfield / their side of the Autonomous Line),
  n_samples = driver-control path samples.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

from .field import (QUADRANT_COLOR, ROBOT_START_MM, TOGGLES, in_load_zone)
from .jsonio import write_json
from .rules import AUTO_S, DRIVER_S, analyze_rules
from .rules import period_of as _period_of

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS = ROOT / "data" / "analysis"
EVAL = ROOT / "data" / "eval"

TOUCH_MM = 300.0            # "touching distance (~30 cm)": toggle point to robot footprint
ROBOT_HALF = ROBOT_START_MM / 2
ATTEMPT_MIN_S = 1.0
MERGE_GAP_S = 0.5
ATTACK_WINDOW_S = 10.0   # a longer window counts almost every attempt as a success
TOGGLE_HOLD = 2             # consecutive readings a new colour needs before it counts
FLIP_PAD_S = 1.0            # toggles are read about once a second: look 1 s either side of the reading gap
LZ_MIN_S = 0.3
CYCLE_MAX_S = 30.0
CYCLE_MIN_S = 1.0           # a score < 1 s after entering the Load Zone was made on the way in, not a load cycle
PARK_PTS = 8
MIN_COVERAGE_PCT = 50.0     # toggle read on < 50 % of match seconds = "not read": its attempts are listed, not judged
COLORS = ("red", "yellow", "blue")
TOGGLE_XY = {t.id: (t.x, t.y) for t in TOGGLES}


# ----------------------------------------------------------------------------- geometry
def footprint_dist(sample: dict, x: float, y: float) -> float:
    """Distance (mm) from a field point to the robot's edge, the robot taken as a disc of the 18-inch half-size
    around its tracked centre. (tracks.json `fp` is the footprint in normalised IMAGE coordinates, not field mm,
    so it is not used here.)"""
    return max(0.0, math.hypot(sample["x"] - x, sample["y"] - y) - ROBOT_HALF)


# ----------------------------------------------------------------------------- periods
def periods(meta: dict) -> dict:
    a0 = float(meta["start"]); d0 = float(meta["driver_start"])
    return {"auto": (a0, a0 + AUTO_S), "driver": (d0, d0 + DRIVER_S), "end": d0 + DRIVER_S}


def in_play(t: float, P: dict) -> bool:
    # auto is half-open [start, start + 15 s) like rules.period_of
    return P["auto"][0] <= t < P["auto"][1] or P["driver"][0] <= t <= P["driver"][1]


def period_of(t: float, P: dict) -> str:
    """Same rule as stacks.json's events (rules.period_of): the pause before driver control belongs to auto."""
    return _period_of(t, P["auto"][0], P["driver"][0])


def read_seconds(rows: list, P: dict) -> int:
    """Distinct match seconds with a toggle reading. stacks reads toggles about once a second but on EVERY frame
    (~15/s) within 3 s of the end of auto and of the match, so counting readings as seconds would make a rarely
    seen toggle look well covered."""
    a0 = P["auto"][0]
    return len({math.floor(t - a0) for t, c in rows if in_play(t, P) and c in COLORS})


def play_overlap(t0: float, t1: float, P: dict) -> float:
    return sum(max(0.0, min(t1, b) - max(t0, a)) for a, b in (P["auto"], P["driver"]))


# ----------------------------------------------------------------------------- toggles
def debounce(rows: list, hold: int = TOGGLE_HOLD) -> list[tuple[float, str]]:
    """[(t, colour)] readings -> [(t_change, colour)] debounced state changes; starts yellow (all toggles start
    yellow). A colour takes over at its first reading once it is read `hold` times in a row."""
    out = [(-math.inf, "yellow")]
    cur, run_c, run_t, run_n = "yellow", None, None, 0
    for t, c in rows:
        if c not in COLORS:
            continue
        if c == run_c:
            run_n += 1
        else:
            run_c, run_t, run_n = c, t, 1
        if run_c != cur and run_n >= hold:
            cur = run_c
            out.append((float(run_t), cur))
    return out


def state_at(changes: list[tuple[float, str]], t: float) -> str:
    s = "yellow"
    for tc, c in changes:
        if tc <= t:
            s = c
        else:
            break
    return s


def toggle_pct(changes, P) -> dict:
    """% of match time (auto + driver) in each colour."""
    tot = {c: 0.0 for c in COLORS}
    bounds = [tc for tc, _ in changes[1:]]
    for a, b in (P["auto"], P["driver"]):
        cuts = sorted({a, b, *[x for x in bounds if a < x < b]})
        for u, v in zip(cuts, cuts[1:]):
            tot[state_at(changes, u)] += v - u
    s = sum(tot.values()) or 1.0
    return {c: round(100 * tot[c] / s, 1) for c in COLORS}


def touches(robot: dict, tx: float, ty: float) -> list[tuple[float, float]]:
    return [(s["t"], footprint_dist(s, tx, ty)) for s in robot["samples"]]


def attempt_runs(td: list[tuple[float, float]], P: dict, min_s: float = ATTEMPT_MIN_S,
                 gap_s: float = MERGE_GAP_S, touch: float = TOUCH_MM) -> list[tuple[float, float]]:
    """Runs of samples within `touch` of the toggle inside match time, gaps < gap_s merged, kept if >= min_s."""
    runs = []
    for t, d in td:
        if d > touch or not in_play(t, P):
            continue
        if runs and t - runs[-1][1] <= gap_s:
            runs[-1][1] = t
        else:
            runs.append([t, t])
    return [(a, b) for a, b in runs if b - a >= min_s]


def judge_attempt(kind: str, alliance: str, owner: str, t0: float, t1: float, flips: list[dict]) -> bool:
    """defend: fails if the toggle flips (to a colour other than the defender's) during the attempt.
    attack: succeeds if the toggle flips to a non-owner colour within ATTACK_WINDOW_S of the attempt start."""
    if kind == "defend":
        return not any(t0 <= f["t"] <= t1 + FLIP_PAD_S and f["to"] != alliance for f in flips)
    return any(t0 <= f["t"] <= t0 + ATTACK_WINDOW_S and f["to"] != owner for f in flips)


# ----------------------------------------------------------------------------- cycles
def lz_visits(robot: dict, P: dict, min_s: float = LZ_MIN_S) -> list[tuple[float, float]]:
    """Own-Load-Zone visits (footprint at least partly inside) during driver control."""
    a, b = P["driver"]
    runs = []
    for s in robot["samples"]:
        if not (a <= s["t"] <= b):
            continue
        z = in_load_zone(s["x"], s["y"], pad=ROBOT_HALF)
        if z is not None and z.value == robot["alliance"]:
            if runs and s["t"] - runs[-1][1] <= MERGE_GAP_S:
                runs[-1][1] = s["t"]
            else:
                runs.append([s["t"], s["t"]])
    return [(x, y) for x, y in runs if y - x >= min_s]


def cycle_laps(visits: list[tuple[float, float]], score_ts: list[float], max_s: float = CYCLE_MAX_S,
               min_s: float = CYCLE_MIN_S) -> list[dict]:
    """Each visit -> the robot's next credited score after the visit starts (within max_s); a score closes only the
    latest visit before it."""
    laps, used = [], set()
    for i, (v0, v1) in enumerate(visits):
        nxt_visit = visits[i + 1][0] if i + 1 < len(visits) else math.inf
        cand = [t for t in score_ts if t - v0 >= min_s and t < nxt_visit and t - v0 <= max_s and t not in used]
        if cand:
            t = min(cand); used.add(t)
            laps.append({"t0": round(v0, 2), "t_score": round(t, 2), "lap_s": round(t - v0, 1),
                         "at_loader_s": round(v1 - v0, 1)})
    return laps


def cycle_card(laps: list[dict]) -> dict:
    ls = [l["lap_s"] for l in laps]
    return {"n": len(ls), "median_s": round(statistics.median(ls), 1) if ls else None,
            "best_s": min(ls) if ls else None, "laps_s": ls,
            "at_loader_median_s": round(statistics.median([l["at_loader_s"] for l in laps]), 1) if laps else None}


# ----------------------------------------------------------------------------- per match
def _event_meta(off: dict | None) -> tuple[str | None, str | None, int | None]:
    if not off:
        return None, None, None
    sku = off.get("event_sku")
    if not sku and off.get("event_id"):
        sku = _sku_cache().get(str(off["event_id"]))
    return off.get("event"), sku, off.get("event_id")


_SKUS: dict | None = None


def _sku_cache() -> dict:
    """event_id -> SKU, cached in data/re_event_skus.json (fetched from RobotEvents once; offline -> no SKU)."""
    global _SKUS
    if _SKUS is None:
        f = ROOT / "data" / "re_event_skus.json"
        _SKUS = json.loads(f.read_text()) if f.exists() else {}
    return _SKUS


def fetch_skus(event_ids: list[int]) -> None:
    f = ROOT / "data" / "re_event_skus.json"
    skus = _sku_cache()
    missing = [i for i in event_ids if str(i) not in skus]
    if not missing:
        return
    try:
        from .robotevents import get
        for ev in get("/events", {"id[]": missing}):
            skus[str(ev["id"])] = ev.get("sku")
        write_json(f, dict(sorted(skus.items())), compact=False)
    except Exception as e:  # noqa: BLE001 - offline / no token: SKU stays null
        print(f"  (RobotEvents SKU lookup skipped: {type(e).__name__})", file=sys.stderr)


def _nearest_sample(samples, t):
    if not samples:
        return None
    return min(samples, key=lambda s: abs(s["t"] - t))


def analyze_match(tracks: dict, stacks: dict, match: str) -> dict:
    meta, robots = tracks["meta"], tracks["robots"]
    P = periods(meta)
    teams = [r["team"] for r in robots]
    alliance = {r["team"]: r["alliance"] for r in robots}
    rules = tracks.get("rules") or analyze_rules(robots, meta)
    rstats = {s["team"]: s for s in rules.get("stats", [])}
    if not rstats or any("driver_own_pct" not in rstats.get(t, {}) for t in teams):
        rstats = {s["team"]: s for s in analyze_rules(robots, meta)["stats"]}
    off = tracks.get("official")
    ev_name, ev_sku, ev_id = _event_meta(off)
    events: list[dict] = []

    # ---- toggles
    touch_by = {q: {ri: touches(r, *TOGGLE_XY[q]) for ri, r in enumerate(robots)} for q in TOGGLE_XY}
    tog_out, flips_all = [], []
    tstats = {t: {"defend": {"n": 0, "success": 0, "unjudged": 0}, "attack": {"n": 0, "success": 0, "unjudged": 0},
                  "flips": 0} for t in teams}
    for q, (tx, ty) in TOGGLE_XY.items():
        rows = [(float(t), c) for t, c in (stacks.get("toggles") or {}).get(q, [])]
        owner = QUADRANT_COLOR[q].value
        changes = debounce(rows)
        prev_read = {}
        last = None
        for t, _ in rows:
            prev_read[t] = last; last = t
        flips = []
        for (ta, ca), (tb, cb) in zip(changes, changes[1:]):
            if not in_play(tb, P):
                continue
            lo = (prev_read.get(tb) if prev_read.get(tb) is not None else tb - 1.0) - FLIP_PAD_S
            hi = tb + FLIP_PAD_S
            best = None
            for ri, td in touch_by[q].items():
                ds = [d for t, d in td if lo <= t <= hi]
                if ds and min(ds) <= TOUCH_MM and (best is None or min(ds) < best[1]):
                    best = (ri, min(ds))
            team = robots[best[0]]["team"] if best else None
            f = {"t": round(tb, 2), "from": ca, "to": cb, "team": team,
                 "dist_mm": round(best[1]) if best else None, "period": period_of(tb, P)}
            flips.append(f)
            if team:
                tstats[team]["flips"] += 1
            r = robots[best[0]] if best else None
            s = _nearest_sample(r["samples"], tb) if r else None
            events.append({"type": "toggle_flip", "t": f["t"], "team": team, "x": s["x"] if s else tx,
                           "y": s["y"] if s else ty, "goal": None, "success": None, "period": f["period"],
                           "toggle": q, "from": ca, "to": cb, "confidence": 1.0 if team else 0.3})
        n_read = sum(1 for t, c in rows if in_play(t, P) and c in COLORS)
        coverage = round(min(100.0, 100.0 * read_seconds(rows, P) / (AUTO_S + DRIVER_S)), 1)
        is_read = coverage >= MIN_COVERAGE_PCT
        attempts = []
        for ri, td in touch_by[q].items():
            r = robots[ri]
            for t0, t1 in attempt_runs(td, P):
                kind = "defend" if r["alliance"] == owner else "attack"
                # a toggle the camera barely reads can't show a flip: its attempts are listed, not judged
                ok = judge_attempt(kind, r["alliance"], owner, t0, t1, flips) if is_read else None
                if ok is None:
                    tstats[r["team"]][kind]["unjudged"] += 1
                else:
                    tstats[r["team"]][kind]["n"] += 1
                    tstats[r["team"]][kind]["success"] += int(ok)
                win = [s for s in r["samples"] if t0 <= s["t"] <= t1]
                conf = round(sum(s.get("c", 1.0) for s in win) / max(1, len(win)), 2)
                s = _nearest_sample(win, t0) or {"x": tx, "y": ty}
                a = {"team": r["team"], "kind": kind, "t0": round(t0, 2), "t1": round(t1, 2), "success": ok,
                     "state_at_start": state_at(changes, t0), "confidence": conf}
                attempts.append(a)
                events.append({"type": f"toggle_{kind}", "t": a["t0"], "t1": a["t1"], "team": r["team"],
                               "x": s["x"], "y": s["y"], "goal": None, "success": ok, "period": period_of(t0, P),
                               "toggle": q, "confidence": conf})
        attempts.sort(key=lambda a: a["t0"])
        flips_all += flips
        tog_out.append({"id": q, "owner": owner, "pct": toggle_pct(changes, P),
                        "n_readings": n_read, "coverage_pct": coverage, "read": is_read,
                        "how": ((stacks.get("meta") or {}).get("toggles") or {}).get(q, {}).get("how"),
                        "final": state_at(changes, P["end"]),
                        "states": [[round(t, 2) if t != -math.inf else None, c] for t, c in changes],
                        "flips": flips, "attempts": attempts})

    # ---- stack events, points, cycles
    sstats = stacks.get("stats") or {}
    score_ts = {t: [] for t in teams}
    for e in stacks.get("events", []):
        c = e.get("credit") or {}
        team = c.get("team")
        ri = c.get("robot")
        kind = e.get("kind")
        typ = "remove" if kind in ("remove", "uncup") else "score"       # uncup = a Cup taken off
        s = _nearest_sample(robots[ri]["samples"], e["t"]) if ri is not None else None
        events.append({"type": typ, "t": e["t"], "team": team, "x": s["x"] if s else None, "y": s["y"] if s else None,
                       "goal": e.get("goal"), "success": None, "period": e.get("period") or period_of(e["t"], P),
                       "points": (e.get("points") or {}).get("value"), "kind": kind,
                       "confidence": c.get("conf", 0.0), "low": bool(c.get("low", True))})
        if typ == "score" and team in score_ts and P["driver"][0] <= e["t"] <= P["driver"][1]:
            score_ts[team].append(float(e["t"]))

    team_stats = {}
    fin_auto = ((stacks.get("score") or {}).get("final") or {}).get("auto") or {}
    for ri, r in enumerate(robots):
        t = r["team"]; st = sstats.get(t, {}); rs = rstats.get(t, {})
        park = bool(rs.get("ended_in_midfield", False))
        if park:
            s = _nearest_sample(r["samples"], P["end"])
            events.append({"type": "park", "t": round(P["end"], 2), "team": t, "x": s["x"] if s else None,
                           "y": s["y"] if s else None, "goal": None, "success": True, "period": "driver",
                           "confidence": s.get("c", 1.0) if s else 0.0})
        stack_pts = int(st.get("points", 0))
        auto_pts = int(st.get("auto_pts", 0)); drv_pts = int(st.get("driver_pts", 0))
        laps = cycle_laps(lz_visits(r, P), sorted(score_ts[t]))
        drive = [s for s in r["samples"] if P["driver"][0] <= s["t"] <= P["driver"][1]]
        # auto route (for the site's auto card): 1 Hz path during auto
        auto_s = [s for s in r["samples"] if P["auto"][0] <= s["t"] <= P["auto"][1]]
        route, nxt = [], -1.0
        for s in auto_s:
            if s["t"] >= nxt:
                route.append([round(s["t"] - P["auto"][0], 1), round(s["x"]), round(s["y"])]); nxt = s["t"] + 1.0
        dist = sum(math.hypot(b["x"] - a["x"], b["y"] - a["y"]) for a, b in zip(auto_s, auto_s[1:])) / 1000
        team_stats[t] = {
            "alliance": r["alliance"],
            "points": {"total": stack_pts + PARK_PTS * park, "auto": auto_pts, "driver": drv_pts + PARK_PTS * park,
                       "stack": stack_pts, "park": PARK_PTS * park,
                       "alliance_halves": int(st.get("alliance_halves_pts", 0)) // 5,
                       "yellow_halves": int(st.get("yellow_pts", 0)) // 10,
                       "n_events": int(st.get("events", 0)), "low_conf_events": int(st.get("low_conf", 0)),
                       "removals": int(st.get("removals", 0))},
            "toggles": tstats[t],
            "park": {"midfield_at_end": park, "points": PARK_PTS * park},
            "auto": {"distance_m": round(dist, 1), "points": auto_pts, "route": route, "n_samples": len(auto_s)},
            "auto_result": auto_result(fin_auto, r["alliance"]),
            "cycles": {**cycle_card(laps), "laps": laps},
            "territory": {"own": rs.get("driver_own_pct"), "mid": rs.get("driver_mid_pct"),
                          "their": rs.get("driver_their_pct"), "n_samples": len(drive)},
            "seen_pct": r.get("observed_pct"),
        }

    events.sort(key=lambda e: (e["t"], e["type"]))
    fin = ((stacks.get("score") or {}).get("final") or {}).get("total") or {}
    official = None
    if off and off.get("red_score") is not None and off.get("blue_score") is not None:
        official = {"red": int(off["red_score"]), "blue": int(off["blue_score"])}
    return {"version": 1, "match": match, "event": ev_name, "event_sku": ev_sku, "event_id": ev_id,
            "match_name": (off or {}).get("name"),
            "teams": teams, "alliance": alliance, "official": official,
            "estimate": {"red": fin.get("red"), "blue": fin.get("blue")},
            "periods": {"auto": list(P["auto"]), "driver": list(P["driver"]), "end": P["end"]},
            "team_stats": team_stats, "toggles": tog_out, "events": events,
            "params": {"touch_mm": TOUCH_MM, "attempt_min_s": ATTEMPT_MIN_S, "attack_window_s": ATTACK_WINDOW_S,
                       "toggle_hold_readings": TOGGLE_HOLD, "min_coverage_pct": MIN_COVERAGE_PCT,
                       "cycle_max_s": CYCLE_MAX_S, "cycle_min_s": CYCLE_MIN_S, "lz_min_s": LZ_MIN_S},
            "sources": {"stacks_mtime": stacks.get("_mtime"), "tracks_run_id": (meta.get("tracking") or {}).get("run_id")}}


def auto_result(fin_auto: dict, alliance: str) -> dict | None:
    """The alliance's autonomous result: bonus "won" / "tie" / "lost" and whether it
    earned the Autonomous Win Point. source "broadcast" = read off the overlay's BONUS / AWP panels (ml4v5.overlay),
    "estimate" = the bonus from the stack reading at the end of auto (awp then unknown: null)."""
    b = fin_auto.get("bonus")
    if not b:
        return None
    other = "blue" if alliance == "red" else "red"
    bonus = "tie" if b[alliance] == b[other] and b[alliance] > 0 else "won" if b[alliance] > b[other] else "lost"
    awp = fin_auto.get("awp")
    return {"bonus": bonus, "awp": bool(awp[alliance]) if awp else None,
            "source": fin_auto.get("bonus_source", "estimate")}


def match_dir(m: str) -> Path:
    for base in (ANALYSIS, EVAL):
        if (base / m / "tracks.json").exists():
            return base / m
    raise SystemExit(f"no tracks.json for {m} in data/analysis or data/eval")


def run(m: str) -> dict:
    d = match_dir(m)
    tracks = json.loads((d / "tracks.json").read_text())
    sf = d / "stacks.json"
    if not sf.exists():
        # Fail instead of writing a complete-looking scouting.json with every team on zero points. This is the
        # command `add` prints after a stack failure, and the message the worker shows the user.
        raise SystemExit(f"scouting: {m} has no stacks.json - run `python -m ml4v5.stacks {m}` first")
    stacks = json.loads(sf.read_text())
    stacks["_mtime"] = round(sf.stat().st_mtime)
    if tracks.get("official", {}).get("event_id"):
        fetch_skus([tracks["official"]["event_id"]])
    out = analyze_match(tracks, stacks, m)
    write_json(d / "scouting.json", out)
    return out


def summary_line(s: dict) -> str:
    ts = s["team_stats"]
    att = sum(v["toggles"]["defend"]["n"] + v["toggles"]["attack"]["n"] for v in ts.values())
    ok = sum(v["toggles"]["defend"]["success"] + v["toggles"]["attack"]["success"] for v in ts.values())
    flips = sum(len(t["flips"]) for t in s["toggles"])
    cred = sum(1 for t in s["toggles"] for f in t["flips"] if f["team"])
    parks = sum(v["park"]["midfield_at_end"] for v in ts.values())
    laps = sum(v["cycles"]["n"] for v in ts.values())
    return (f"{s['match']}: attempts {att} ({ok} ok), flips {flips} ({cred} credited), parks {parks}, "
            f"laps {laps}, est {s['estimate']['red']}-{s['estimate']['blue']} official "
            f"{(s['official'] or {}).get('red', '?')}-{(s['official'] or {}).get('blue', '?')}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("matches", nargs="*", help="match folders (default: every match in data/analysis)")
    a = ap.parse_args(argv)
    ms = a.matches or sorted(p.name for p in ANALYSIS.iterdir()
                             if (p / "tracks.json").exists() and not p.name.startswith("_"))
    for m in ms:
        print(summary_line(run(m)))


if __name__ == "__main__":
    main()
