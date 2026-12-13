"""Summarise fl_exhibition games: python exh_analyze.py LABEL games.jsonl [...]"""
import json, math, sys
label, paths = sys.argv[1], sys.argv[2:]
R = [json.loads(l) for p in paths for l in open(p)]
n = len(R)
def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))
W = sum(r["result_ours"] == "win" for r in R); L = sum(r["result_ours"] == "loss" for r in R); D = n - W - L
lo, hi = wilson(W, n)
mins = sum(r["t_end"] for r in R) / 60
print(f"{label}: n {n}  ours W/L/D {W}/{L}/{D}  win {100 * W / max(n, 1):.0f}% [95% {lo:.0f}, {hi:.0f}]  "
      f"crowns for/against {sum(r['crowns_ours'] for r in R) / n:.2f}/{sum(r['crowns_fl'] for r in R) / n:.2f}  "
      f"mean t {mins * 60 / n:.0f}s  errors {sum(r['n_errors'] for r in R)} faults {sum(bool(r['fault']) for r in R)}")
for s in ("ours", "fl"):
    P = [p for r in R for p in r[s]["plays"]]
    hog = sum(p[1] == "hog-rider" for p in P)
    own = sum(p[2] <= 14 for p in P)
    print(f"  {s:4s} plays/min {len(P) / mins:.2f}  hog share {100 * hog / max(len(P), 1):.1f}%  "
          f"leak/game {sum(r[s]['leak'] for r in R) / n:.2f}  own-half share {100 * own / max(len(P), 1):.0f}%")
for seat in (0, 1):
    S = [r for r in R if r["our_seat"] == seat]
    print(f"  our seat {seat}: n {len(S)} W/L/D {sum(r['result_ours'] == 'win' for r in S)}/"
          f"{sum(r['result_ours'] == 'loss' for r in S)}/{sum(r['result_ours'] == 'draw' for r in S)}")
