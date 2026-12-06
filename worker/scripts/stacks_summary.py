"""Print a stacks.json summary: the final score, the final state of every Goal, and the first events.

  uv run python scripts/stacks_summary.py <match> [events]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
s = json.loads((ROOT / "data" / "analysis" / sys.argv[1] / "stacks.json").read_text())
print("final", json.dumps(s["score"]["final"]))
print("official", s["score"]["official"], "error %", s["score"]["error_pct"])
te = s["meta"]["t_end"]
for g in s["goals"]:
    st = [x for x in g["states"] if x["t"] <= te + 1]
    print(f"  {g['id']:<15} clear {g['clear_pct']:5.1f}%  final {st[-1] if st else None}  states {len(g['states'])}  gaps {len(g['gaps'])}")
print("toggles", s["meta"]["toggles"])
for e in s["events"][: int(sys.argv[2]) if len(sys.argv) > 2 else 8]:
    c = e["credit"]
    print(f"  {e['t']:7.2f} {e['goal']:<15} {e['delta']} {e['kind']:<6} {e['flags']} -> {c['team']} conf {c['conf']}"
          f" {'LOW' if c['low'] else ''} cands {[(x['team'], x['score'], x['dist_mm']) for x in c['cands']]}")
