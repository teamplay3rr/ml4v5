"""RobotEvents (v2) lookup: the official score of a match, found from its four teams.

The token is read from the environment (VEX_API_TOKEN) or the env file (ML4V5_ENV_FILE, default worker/.env,
see ml4v5.config). It is never printed.

  python -m ml4v5.robotevents <red1>,<red2>,<blue1>,<blue2> [--name "Qualifier #<n>"]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from functools import lru_cache
from pathlib import Path

from .jsonio import write_json

BASE = "https://events.vex.com/api/v2"
ROOT = Path(__file__).resolve().parents[2]
TRIES = 4                                # 429 / 5xx / network errors are retried
RETRY_AFTER_MAX_S = 60.0


@lru_cache(maxsize=1)
def _token() -> str:
    tok = os.environ.get("VEX_API_TOKEN", "").strip()
    if tok:
        return tok
    raise RuntimeError("VEX_API_TOKEN not found (environment or the env file, see .env.example)")


def get(path: str, params: dict | None = None, max_pages: int = 10) -> list[dict]:
    out = []
    for page in range(1, max_pages + 1):
        q = [(k, v) for k, vs in (params or {}).items() for v in (vs if isinstance(vs, list) else [vs])]
        q += [("per_page", 250), ("page", page)]
        req = urllib.request.Request(f"{BASE}{path}?{urllib.parse.urlencode(q)}",
                                     headers={"Authorization": f"Bearer {_token()}", "Accept": "application/json",
                                              "User-Agent": "ml4v5/0.1"})
        body = _fetch(req)
        out += body.get("data", [])
        meta = body.get("meta", {})
        if meta.get("current_page", 1) >= meta.get("last_page", 1):
            break
    return out


def _retry_wait(e: Exception, attempt: int) -> float | None:
    """Seconds to wait before retrying after `e`, or None when it is not worth retrying (4xx other than 429)."""
    if isinstance(e, urllib.error.HTTPError):
        if e.code != 429 and e.code < 500:
            return None
        ra = e.headers.get("Retry-After") if e.headers is not None else None
        if ra and str(ra).strip().isdigit():
            return min(RETRY_AFTER_MAX_S, float(ra))
    return min(RETRY_AFTER_MAX_S, 2.0 * 2 ** attempt)


def _fetch(req, sleep=time.sleep) -> dict:
    """One page, retried on a rate limit (honouring Retry-After), a 5xx or a network error."""
    for attempt in range(TRIES):
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read())
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            wait = _retry_wait(e, attempt)
            if wait is None or attempt == TRIES - 1:
                raise
            sleep(wait)
    raise AssertionError("unreachable")


@lru_cache(maxsize=None)
def override_season() -> int:
    seasons = get("/seasons", {"program[]": 1})
    s = next((s for s in seasons if "override" in s["name"].lower()), None)
    if s is None:
        raise LookupError("RobotEvents lists no Override season (yet)")
    return s["id"]


def team_id(number: str) -> int:
    t = get("/teams", {"number[]": number, "program[]": 1})
    if not t:
        raise LookupError(f"team {number} not found")
    return t[0]["id"]


def _alliance(m: dict, color: str) -> dict:
    return next(a for a in m["alliances"] if a["color"] == color)


def find_match(teams: list[str], name: str | None = None) -> dict | None:
    """teams = red1,red2,blue1,blue2. Returns {event, name, red, blue, red_score, blue_score, ...}."""
    want = {t.upper() for t in teams}
    red_want = {t.upper() for t in teams[:2]}
    matches = get(f"/teams/{team_id(teams[0])}/matches", {"season[]": override_season()})
    cands = []
    for m in matches:
        nums = {tm["team"]["name"].upper() for a in m["alliances"] for tm in a["teams"]}
        if want <= nums:
            cands.append(m)
    if name:
        # exact name (case-insensitive), or the same number after '#': a substring test would let 'Qualifier #6'
        # pick 'Qualifier #62'
        key = re.sub(r"\D", "", name.split("#")[-1]) if "#" in name else None
        named = [m for m in cands if m["name"].strip().lower() == name.strip().lower()
                 or (key and re.sub(r"\D", "", m["name"].split("#")[-1]) == key and "#" in m["name"])]
        cands = named or cands
    cands = list({m.get("id", i): m for i, m in enumerate(cands)}.values())   # a match listed twice (divisions)
    if not cands:
        return None
    if len(cands) > 1:
        raise LookupError(f"{len(cands)} matches of {', '.join(teams)} fit {name or '(no name)'}: "
                          + ", ".join(m["name"] for m in cands[:6]) + " - pass the exact --name")
    m = cands[0]
    red, blue = _alliance(m, "red"), _alliance(m, "blue")
    red_nums = {tm["team"]["name"].upper() for tm in red["teams"]}
    return {"event": m["event"]["name"], "event_id": m["event"]["id"], "name": m["name"], "round": m.get("round"),
            "red": sorted(red_nums), "blue": sorted(tm["team"]["name"].upper() for tm in blue["teams"]),
            "red_score": red["score"], "blue_score": blue["score"],
            "colors_match_input": red_nums == red_want, "candidates": len(cands)}


def find_event_match(event_query: str, match_name: str) -> dict | None:
    """When only the event and match are known (video titles often use team nicknames, and don't
    always list red first): e.g. ("<event name>", "Qualifier #<n>")."""
    q = event_query.lower()
    for e in get("/events", {"season[]": override_season()}, max_pages=40):
        if q not in e["name"].lower():
            continue
        for d in e.get("divisions", []):
            for m in get(f"/events/{e['id']}/divisions/{d['id']}/matches"):
                if m["name"].lower() == match_name.lower():
                    red, blue = _alliance(m, "red"), _alliance(m, "blue")
                    return {"event": e["name"], "event_id": e["id"], "name": m["name"], "round": m.get("round"),
                            "red": [t["team"]["name"] for t in red["teams"]],
                            "blue": [t["team"]["name"] for t in blue["teams"]],
                            "red_score": red["score"], "blue_score": blue["score"]}
    return None


def save_official(analysis_name: str, teams: list[str], match_name: str | None = None) -> dict | None:
    """Look the match up and store data/analysis/<name>/official.json for score validation."""
    m = find_match(teams, match_name)
    if m:
        write_json(ROOT / "data" / "analysis" / analysis_name / "official.json", m, compact=False)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("teams", nargs="?", help="red1,red2,blue1,blue2")
    ap.add_argument("--name", help="match name, e.g. 'Qualifier #103'")
    ap.add_argument("--event", help="event name search, when only nicknames are known")
    ap.add_argument("--save", help="analysis name: write data/analysis/<save>/official.json")
    a = ap.parse_args()
    if a.event:
        r = find_event_match(a.event, a.name)
    elif a.save:
        r = save_official(a.save, a.teams.split(","), a.name)
    else:
        r = find_match(a.teams.split(","), a.name)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
