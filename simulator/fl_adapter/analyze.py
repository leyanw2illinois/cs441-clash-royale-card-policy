"""Summarise fl_vs_trainer games.jsonl files: python analyze.py out/a/games.jsonl [...]"""
import json, sys
from collections import Counter
recs = [json.loads(l) for p in sys.argv[1:] for l in open(p)]
n = len(recs)
win = sum(r["winner"] == 0 for r in recs); loss = sum(r["winner"] == 1 for r in recs)
mins = sum(r["t_end"] for r in recs) / 60
plays = sum(r["n_plays"] for r in recs)
cards = Counter(p[1] for r in recs for p in r["plays"])
rows = [p[3] for r in recs for p in r["plays"]]
el = [p[4] for r in recs for p in r["plays"]]
ad = Counter()
for r in recs:
    ad.update(r["adapter"])
print(f"games {n} FL wins {win} losses {loss} draws {n - win - loss}  crowns FL {sum(r['crowns_fl'] for r in recs)} "
      f"trainer {sum(r['crowns_trainer'] for r in recs)}  mean t_end {mins * 60 / max(n, 1):.0f}s")
print(f"FL plays/min {plays / max(mins, 1e-9):.2f}  trainer plays/min {sum(r['n_opp_plays'] for r in recs) / max(mins, 1e-9):.2f}"
      f"  leak/game {sum(r['leak'] for r in recs) / max(n, 1):.2f}  cap_s/game {sum(r['cap_s'] for r in recs) / max(n, 1):.1f}")
print(f"errors {sum(r['n_errors'] for r in recs)}  faults {sum(bool(r['fault']) for r in recs)}  mean inf ms "
      f"{sum(r['mean_inf_ms'] for r in recs) / max(n, 1):.0f}  wall/game {sum(r['wall_s'] for r in recs) / max(n, 1):.0f}s")
print("cards", dict(cards.most_common()))
if rows:
    print(f"play rows (seat frame, 0 own back line): own-half {sum(r < 15 for r in rows)}  enemy-half {sum(r >= 17 for r in rows)}"
          f"  bridge rows 15-16 {sum(15 <= r < 17 for r in rows)};  elixir at play mean {sum(el) / len(el):.2f}")
first = [r["plays"][0][0] for r in recs if r["plays"]]
if first:
    print(f"first play t median {sorted(first)[len(first) // 2]}")
print("adapter", dict(ad.most_common(12)))
errs = Counter(e.split(" ", 1)[1][:120] for r in recs for e in r["errors"])
print("err kinds", dict(errs.most_common(3)))
