"""flc (2026-12-10): how does a clone's play differ from FirstLight's, on FL gate games (Hog 2.6 mirror).
  python flc_diff.py NAME=FLDIRGLOB ... [--fl_from GLOB]
Our plays are in our frame (our half y 17-31, bridge rows y 17-18); FL plays are mapped into the same frame
(x -> 17 - x, y -> 31 - y). Spells (fireball, the-log) are left out of support statistics.
Columns: games, plays/game, first play s (median), first Hog s (median over games with a Hog), share of games with a Hog,
Hogs/game, Hog support (share of Hogs with another own troop within 3 s), top support cards, Musketeers/game,
Musketeer y (mean, larger is further back), Musketeer back share (y >= 25), Musketeer with Hog (within 3 s of an own Hog),
first Musketeer s (median).
"""
import collections
import glob
import json
import sys
from pathlib import Path

import numpy as np

SPELLS = {"fireball", "the-log"}


def side_stats(games):
    n = len(games)
    P = sum(len(p) for p in games)
    first = [p[0][0] for p in games if p]
    fh, hogs, sup, supc, mus, musy, musb, muswh, fm = [], 0, 0, collections.Counter(), 0, [], 0, 0, []
    for p in games:
        h = [q for q in p if q[1] == "hog-rider"]
        if h:
            fh.append(h[0][0])
        hogs += len(h)
        for q in h:
            near = [u for u in p if u is not q and u[1] not in SPELLS and u[1] != "hog-rider" and abs(u[0] - q[0]) <= 3.0]
            if near:
                sup += 1
                supc[near[0][1]] += 1
        m = [q for q in p if q[1] == "musketeer"]
        if m:
            fm.append(m[0][0])
        for q in m:
            mus += 1
            musy.append(q[3])
            musb += q[3] >= 25
            muswh += any(abs(u[0] - q[0]) <= 3.0 for u in h)
    med = lambda v: float(np.median(v)) if v else float("nan")
    return {"games": n, "plays_g": P / max(n, 1), "first_play": med(first), "first_hog": med(fh),
            "hog_games": len(fh) / max(n, 1), "hogs_g": hogs / max(n, 1), "hog_support": sup / max(hogs, 1),
            "top_support": " ".join(f"{k}:{v / max(sup, 1):.2f}" for k, v in supc.most_common(2)),
            "mus_g": mus / max(n, 1), "mus_y": float(np.mean(musy)) if musy else float("nan"),
            "mus_back": musb / max(mus, 1), "mus_with_hog": muswh / max(mus, 1), "first_mus": med(fm)}


def load(globs, fl=False):
    out = []
    for d in sorted({x for g in globs.split(",") for x in glob.glob(g)}):
        d = Path(d)
        if not (d / "flt_done.json").is_file():
            continue
        for line in open(d / "games.jsonl"):
            g = json.loads(line)
            if g.get("fault"):
                continue
            if fl:
                out.append([[q[0], q[1], 17 - q[2], 31 - q[3]] for q in g["opp_plays"]])
            else:
                out.append([list(q[:4]) for q in g["plays"]])
    return out


def main():
    args = sys.argv[1:]
    flg = None
    if "--fl_from" in args:
        i = args.index("--fl_from")
        flg = args[i + 1]
        del args[i:i + 2]
    rows = [(a.split("=", 1)[0], side_stats(load(a.split("=", 1)[1]))) for a in args]
    if flg:
        rows.append(("FirstLight General", side_stats(load(flg, fl=True))))
    cols = ["games", "plays_g", "first_play", "first_hog", "hog_games", "hogs_g", "hog_support", "top_support",
            "mus_g", "mus_y", "mus_back", "mus_with_hog", "first_mus"]
    print("| side | " + " | ".join(cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for name, s in rows:
        print(f"| {name} | " + " | ".join(f"{s[c]:.2f}" if isinstance(s[c], float) else str(s[c]) for c in cols) + " |")


if __name__ == "__main__":
    main()
