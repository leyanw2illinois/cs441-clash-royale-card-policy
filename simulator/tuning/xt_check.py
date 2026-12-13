"""xt (2026-12-09) step 1: where does the xi search run, and what share of searched states did it label WAIT?

Reads out/xi/full/gen/r1, r2 (labels.npz + games.jsonl of every gen job, read only).  xi_gen.XIRouter searches only
decisions with d["play"] True, i.e. p_play >= tau (0.055) AND an affordable card AND a legal cell; every other look
is a timing-model WAIT that is never searched.  Prints: looks / below-tau / searched per game (from games.jsonl), and
the WAIT share of searched states by game phase and by whether the searching seat had already played its first Hog.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GEN = HERE / "out" / "xi" / "full" / "gen"
PH = ((0, 60, "0-60s"), (60, 120, "60-120s"), (120, 180, "120-180s (2x)"), (180, 1e9, ">180s (OT)"))


def main():
    rounds = sys.argv[1].split(",") if len(sys.argv) > 1 else ["r1", "r2"]
    tab = defaultdict(lambda: [0, 0])          # key -> [searched, wait]
    look = defaultdict(lambda: [0, 0, 0])      # group -> [games, decisions, below_tau]  (seat-0 counters)
    for r in rounds:
        for job in sorted((GEN / r).glob("*/labels.npz")):
            d = job.parent
            first_hog = {}
            for line in open(d / "games.jsonl"):
                g = json.loads(line)
                if g.get("fault"):
                    continue
                grp = "mirror" if d.name.startswith("m") else "fl"
                look[grp][0] += 1
                look[grp][1] += g.get("decisions", 0)
                look[grp][2] += g.get("below_tau", 0)
                for seat, key in ((0, "plays"), (1, "opp_plays")):
                    ts = [p[0] for p in g.get(key, []) if p[1] == "hog-rider"]
                    first_hog[(g["seed"], seat)] = min(ts) if ts else 1e9
            L = np.load(d / "labels.npz")
            lab, t, seed, seat, grp_, dk = L["label"], L["t"], L["seed"], L["seat"], L["group"], L["deck"]
            for i in range(len(lab)):
                g = "mirror" if grp_[i] == 0 else "fl"
                w = int(lab[i] < 0)
                ph = next(nm for lo, hi, nm in PH if lo <= t[i] < hi)
                fh = first_hog.get((int(seed[i]), int(seat[i])), 1e9)
                hog = "after first Hog" if t[i] > fh else "before first Hog"
                keys = [(g, "all"), (g, ph), ("all", "all"), ("all", ph)]
                if dk[i] == 0:                     # Hog 2.6 only (the other mirror decks have no Hog)
                    keys += [(g, "hog26 " + hog), ("all", "hog26 " + hog), ("all", "hog26 " + ph + " " + hog[:6])]
                for k in keys:
                    tab[k][0] += 1
                    tab[k][1] += w
    for g, (n, dec, bt) in look.items():
        print("LOOKS %s games %d: decisions/game %.1f, below tau %.1f%% (never searched), at/above tau %.1f/game" % (
            g, n, dec / max(1, n), 100.0 * bt / max(1, dec), (dec - bt) / max(1, n)))
    for k in sorted(tab):
        n, w = tab[k]
        print("WAITSHARE %-6s %-18s searched %6d  WAIT %5d  share %.3f" % (k[0], k[1], n, w, w / max(1, n)))


if __name__ == "__main__":
    main()
