"""flc (2026-12-10): pick (timing model, tau) on the DEV set (FL General, Hog 2.6, seeds 466000-466047, card xi_r1) BEFORE
any gate game: the FL-timing run with the highest dev mean G (pre-committed rule).  Writes out/flc/pick.json.
  python flc_dev_pick.py DEVDIR
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from flc_summary import fl_rows, agg   # noqa: E402

D = Path(sys.argv[1])
rows = []
print("| dev run (card xi_r1) | n | mean G | score | plays/game | Hogs/game | first Hog s | lone-Hog share | leak |")
print("|---|---|---|---|---|---|---|---|---|")
for d in sorted(D.glob("*__fl")):
    R, S, F = fl_rows(str(d))
    if not R:
        continue
    v = np.array(list(R.values()))
    s = agg(S)
    nm = d.name[:-4]
    print("| %s | %d | %.3f | %.3f | %.1f | %.2f | %.1f | %.2f | %.2f |" % (nm, len(v), v[:, 0].mean(), v[:, 1].mean(), s["plays_g"],
                                                                         s["hogs_g"], s["first_hog"], s["lone"], s["leak"]))
    if not nm.startswith("orig"):
        t, tau = nm.rsplit("_tau", 1)
        rows.append((v[:, 0].mean(), t, float(tau.replace("p", "."))))
best = max(rows)
json.dump({"timing": best[1], "tau": best[2], "dev_G": round(best[0], 4)}, open(D.parent / "pick.json", "w"))
print("FLC_PICK timing %s tau %s (dev mean G %.3f)" % (best[1], best[2], best[0]))
