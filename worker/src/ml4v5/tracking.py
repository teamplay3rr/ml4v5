"""Robot tracking for analysed matches: the SAM 2 result, then plate names. A stage of the cloud analysis
(scripts/cloud.py):

  python -m ml4v5.tracking <m> --seed     after ml4v5.analyze: keep its YOLO-tracker result as the seed
  python -m ml4v5.tracking <m>            after the SAM 2 stage (scripts/sam2_pure.py)

1. seed: analyze's tracks.json / states.json are kept in data/analysis/<m>/seed/ and put back in place for
   SAM 2 (sam2_pure.py reads the names at its seed frame from states.json).
2. SAM 2 (its own stage, variant VARIANT): data/analysis/<m>/sam2_pure<tag>.json.
3. scripts/sam2_pure_post.py -> data/analysis/<m>_sam2<tag>/.
4. finish: plate numbers decide which partner is which (ml4v5.platecheck), then names a person confirmed
   (names_confirmed.json, ml4v5.confirm) override them, rules, physics report ->
   data/analysis/<m>/tracks.json + states.json (the files the replay and ml4v5.stacks read);
   the <m>_sam2<tag> folder is removed.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .cache import overhead_min
from .jsonio import safe_name, write_json
from .confirm import apply_confirmed, load_record
from .rules import analyze_rules
from .sanity import physics_report

ROOT = Path(__file__).resolve().parents[2]
from .variants import VARIANT, VARIANTS  # noqa: E402,F401 (re-export)
SEED_FILES = ("tracks.json", "states.json")


def adir(m: str) -> Path:
    return ROOT / "data" / "analysis" / m


def is_final(m: str) -> bool:
    p = adir(m) / "tracks.json"
    return p.exists() and str(json.loads(p.read_text())["meta"].get("tracking", {}).get("mode", "")).startswith("sam2-pure")


def put_seed(m: str) -> None:
    """Keep analyze's YOLO-tracker result in seed/ and put it in place for SAM 2."""
    d, s = adir(m), adir(m) / "seed"
    if not is_final(m):                          # fresh from analyze: this IS the seed
        s.mkdir(exist_ok=True)
        for f in SEED_FILES:
            shutil.copy(d / f, s / f)
    if not all((s / f).exists() for f in SEED_FILES):
        raise SystemExit(f"{m}: no seed tracks (data/analysis/{m}/seed/); run python -m ml4v5.analyze first")
    for f in SEED_FILES:
        shutil.copy(s / f, d / f)


def robot_order(named: list[str], teams: list[str]) -> tuple[list[int], list[str], bool]:
    """(order, names, ok): robot k = teams[k] is SAM 2 object order[k], called names[k].

    The plate vote must name each team exactly once. When it does not (two robots voted to the same team), the
    seed's names and object order are kept instead of publishing a match with one team twice and another missing
    (one team's stats would overwrite the other's, or the upload would fail on the unique team row)."""
    if sorted(named) == sorted(teams):
        return [named.index(t) for t in teams], list(teams), True
    n = min(len(named), len(teams))
    return list(range(n)), list(teams[:n]), False


def plate_check_names(d: Path, res: dict, video: Path) -> tuple[dict, dict]:
    """The plate check (ml4v5.platecheck): per alliance keep / swap the start names -> (meta.names, team_of)."""
    from .platecheck import check
    r = check(d, res, video)
    write_json(d / "plate_names.json", {"run": "tracking", **r}, compact=False)
    ids = sorted(o["id"] for o in res["objects"])
    team_of = dict(zip(ids, r["names"]))
    names = {}
    for k, a in enumerate(("red", "blue")):
        pair = r["start_names"][2 * k:2 * k + 2]
        mine = [v for v in r["votes"] if v["start_name"] in pair]
        sw = r["swapped"][k]
        agree = sum((v["reads"] != v["start_name"]) == bool(sw) for v in mine)
        names[a] = {"confirmed": sw is not None, "agree": agree, "reads": len(mine), "method": "plate CTC",
                    "why": "start names swapped by the plates" if sw else "start names kept" if sw is False
                    else "plates unreadable: start names kept, unverified"}
    return names, team_of


def finish(m: str, tag: str) -> dict:
    """sam2_pure_post.py's output + plate names + rules -> the match's own tracks.json / states.json."""
    d, pdir = adir(m), adir(m + f"_sam2{tag}")
    tracks = json.loads((pdir / "tracks.json").read_text())
    states = json.loads((pdir / "states.json").read_text())
    res = json.loads((d / f"sam2_pure{tag}.json").read_text())
    meta = tracks["meta"]
    meta["names"], team_of = plate_check_names(d, res, ROOT / meta["video"])
    # robot k = meta["teams"][k] everywhere (tracks robots, states robots), as the YOLO tracker writes it
    named = [team_of[o["id"]] for o in res["objects"]]
    order, names, ok = robot_order(named, meta["teams"])
    if not ok:
        print(f"{m}: plate names {named} are not one per team; keeping the seed names {names}", flush=True)
        for a in ("red", "blue"):
            if isinstance(meta["names"].get(a), dict):
                meta["names"][a].update(confirmed=False, why="plate vote not one robot per team; seed names kept")
    robots = []
    for k, j in enumerate(order):
        robots.append({**tracks["robots"][j], "id": k, "team": names[k]})
    tracks["robots"] = robots
    for s in states:
        s["robots"] = [s["robots"][j] for j in order]
    meta["name"] = m
    meta["tracking"] = {**meta.get("tracking", {}), "mode": f"sam2-pure{tag}", "run_id": f"pure{tag}-{int(time.time())}",
                        "plate_votes": sum(n.get("reads", 0) for n in meta["names"].values()), "objects": [res["objects"][j]["id"] for j in order]}
    # names a person confirmed (names_confirmed.json, ml4v5.confirm) win over the plate votes
    record = load_record(d)
    if record:
        meta["confirmed"] = apply_confirmed(tracks, states, record)
    tracks["rules"] = analyze_rules(tracks["robots"], meta)
    meta["sanity"] = physics_report(tracks, states)
    official = d / "official.json"
    if official.exists():
        tracks["official"] = json.loads(official.read_text())
    # states.json first: tracks.json (meta.tracking.mode "sam2-pure...") is what marks tracking as finished for a
    # resumed `ml4v5.add` (add.first_missing_step), so it must be the last file written
    write_json(d / "states.json", states)
    write_json(d / "tracks.json", tracks)
    shutil.rmtree(pdir)
    return {"names": meta["names"], "sanity": meta["sanity"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+")
    ap.add_argument("--seed", action="store_true", help="only keep / put back the seed (before the SAM 2 stage)")
    ap.add_argument("--variant", choices=sorted(VARIANTS), default=VARIANT)
    a = ap.parse_args()
    for m in a.names:
        try:
            safe_name(m)            # a folder name, never a path
        except ValueError as e:
            ap.error(str(e))
    tag = VARIANTS[a.variant][1]
    for m in a.names:
        put_seed(m)
    if a.seed:
        return
    for m in a.names:
        if not (adir(m) / f"sam2_pure{tag}.json").exists():
            raise SystemExit(f"{m}: no SAM 2 result (sam2_pure{tag}.json); the SAM 2 stage has to run first")
        env = {**os.environ, "VEX_OVERHEAD_MIN": str(overhead_min(adir(m)))}      # postprocess reads it at import
        subprocess.run([sys.executable, str(ROOT / "scripts" / "sam2_pure_post.py"), m, "--tag", tag], check=True, cwd=str(ROOT), env=env)
        print(m, json.dumps(finish(m, tag)), flush=True)


if __name__ == "__main__":
    main()
