"""Compact view of a compare_eval.py --out JSON.  Usage: show_cmp.py FILE [s1|s3] [group ...]"""
import json
import sys

t = json.load(open(sys.argv[1]))
stride = sys.argv[2] if len(sys.argv) > 2 else "s3"
groups = sys.argv[3:] or ["fast_hog", "fast_hog_defence", "fast_hog_vs_building_targeter", "golem_ai", "user_games", "user_defence"]
for g in groups:
  key = f"{stride} {g}"
  if key not in t:
    continue
  print(key)
  for m, s in t[key].items():
    if not s["n"]:
      continue
    print(f"  {m:12s} n={s['n']:4d} card={s['card']} w1={s['within1']} both={s['both']} fw={s['false_wait']} pre8={s['premature_b8']} cannon={s['cannon_share']}")
