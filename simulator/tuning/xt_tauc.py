"""xt (2026-12-09): threshold for the control arm.  python xt_tauc.py DIR ARM_ORIG ARM_NEW
Share of learner looks at/above tau in ARM_NEW (all runs) -> the threshold t with the same share of ARM_ORIG's looks
having p_play >= t (from ARM_ORIG's p_play histograms, 0.001 bins).  Prints the threshold (rounded to 0.001).
"""
import json
import sys
from pathlib import Path

import numpy as np


def main():
    D, a0, a1 = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    lk = ab = 0
    for f in (D / a1).glob("*/xt_stats.json"):
        for v in json.load(open(f))["per_game"].values():
            lk += v[0]; ab += v[1]
    target = ab / max(1, lk)
    h = np.zeros(1000)
    for f in (D / a0).glob("*/xt_stats.json"):
        h += np.array(json.load(open(f))["p_hist"], dtype=np.float64)
    above = np.cumsum(h[::-1])[::-1] / h.sum()          # above[i] = share with p >= i / 1000
    i = int(np.argmin(np.abs(above - target)))
    print("%.3f" % (i / 1000.0))
    print("XT_TAUC target above-tau share %.4f (%s) -> orig threshold %.3f (share there %.4f; at 0.055: %.4f)" % (
        target, a1, i / 1000.0, above[i], above[55]), file=sys.stderr)


if __name__ == "__main__":
    main()
