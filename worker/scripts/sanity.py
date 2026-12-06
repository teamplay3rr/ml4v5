"""The physics check of analysed matches, as the cloud analysis stored it in each tracks.json: jumps, impossible
speeds, robots on the wrong side or inside a Goal, overlaps, identity jumps, and how much of each robot was seen.

  python scripts/sanity.py <match> [<match> ...]       (reads data/analysis/<match>/tracks.json)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
keys = ["jumps", "too_fast_pct", "wrong_side", "in_goal", "overlap", "id_jumps"]
print(f"{'match':9} " + " ".join(f"{k:>12}" for k in keys) + "   seen %")
tot = dict.fromkeys(keys, 0)
for name in sys.argv[1:]:
    meta = json.loads((ROOT / "data" / "analysis" / name / "tracks.json").read_text())["meta"]
    r = meta.get("sanity") or {}
    if not r:
        print(f"{name:9} (no physics report in tracks.json)")
        continue
    for k in keys:
        tot[k] += r.get(k) or 0
    seen = [x for x in (r.get("seen_pct") or []) if x is not None]
    print(f"{name:9} " + " ".join(f"{r.get(k, '-'):>12}" for k in keys) + "   " + "/".join(f"{x:.0f}" for x in seen))
print(f"{'TOTAL':9} " + " ".join(f"{round(tot[k], 2):>12}" for k in keys))
