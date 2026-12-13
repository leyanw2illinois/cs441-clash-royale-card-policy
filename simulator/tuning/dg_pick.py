"""dg (2026-12-10): pick tau on the DEV set before any gate game (pre-committed rule: highest dev mean G).
  python dg_pick.py DEVDIR OUT.json      (DEVDIR/tau0pXXX__fl runs from dg_go.sh)
"""
import glob
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flt_gate import fl_games  # noqa: E402

rows = []
for d in sorted(glob.glob(sys.argv[1] + "/tau*__fl")):
    if not (Path(d) / "flt_done.json").is_file():
        continue
    R = fl_games(d)
    G = [v[0] for v in R.values()]
    S = [v[1] for v in R.values()]
    P = [v[5] for v in R.values()]
    n = len(G)
    m = sum(G) / n
    se = math.sqrt(sum((x - m) ** 2 for x in G) / max(1, n - 1) / n)
    tau = float(Path(d).name.split("__")[0][3:].replace("p", "."))
    rows.append((m, tau, n, se, sum(S) / n, sum(P) / n))
print("| dev tau | n | mean G (SE) | score | plays/game |")
print("|---|---|---|---|---|")
for m, tau, n, se, s, p in sorted(rows, key=lambda r: r[1]):
    print("| %.3f | %d | %.3f (%.3f) | %.3f | %.1f |" % (tau, n, m, se, s, p))
best = max(rows)
json.dump({"tau": best[1], "dev_G": round(best[0], 4), "table": rows}, open(sys.argv[2], "w"))
print("DG_PICK tau", best[1], "dev mean G", round(best[0], 3))
