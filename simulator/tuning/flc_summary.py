"""flc (2026-12-10): behaviour + result table for {card} x {timing} combinations on the FL gate and the 10-deck mirror.
  python flc_summary.py --combo NAME=FLDIRGLOB[@MIRRORDIR] ... [--pair NEW:REF ...] [--fl_ref_row]
Per combination (FL gate games, our seat 0, Hog 2.6 mirror vs FL General): n, mean G (tower-HP diff / 1000 + 2 x crown
diff), score, mirror score vs pre_v3, our plays/game, Hogs/game, first-Hog time (games with a Hog), bridge share (Hog
placed on the two rows behind the river: our y 17-18), lone-Hog share (no other own play within 3 s), our elixir leaked.
The same play statistics are given for FirstLight itself (its plays in the same games; its bridge rows are y 13-14).
--pair NEW:REF: paired dG / dscore over common FL seeds and paired mirror difference over common (deck, seed, seat).
"""
import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from flt_gate import fl_games   # noqa: E402


def play_stats(plays, bridge_rows):
    t = [q[0] for q in plays]
    hog = [q for q in plays if q[1] == "hog-rider"]
    lone = [h for h in hog if not any(abs(u - h[0]) <= 3.0 and not (u == h[0] and q[1] == "hog-rider")
                                      for u, q in zip(t, plays))]
    return {"plays": len(plays), "hogs": len(hog), "first_hog": hog[0][0] if hog else None,
            "bridge": sum(int(h[3]) in bridge_rows for h in hog), "lone": len(lone)}


def fl_rows(globs):
    R, S, F = {}, [], []
    for d in sorted({x for g in globs.split(",") for x in glob.glob(g)}):
        d = Path(d)
        if not (d / "flt_done.json").is_file():
            continue
        R.update(fl_games(d))
        for line in open(d / "games.jsonl"):
            g = json.loads(line)
            if g.get("fault"):
                continue
            s = play_stats(g["plays"], (17, 18)); s["leak"] = g.get("leak", float("nan")); s["seed"] = g["seed"]
            S.append(s)
            f = play_stats(g["opp_plays"], (13, 14)); f["leak"] = g["fl"]["leak"]
            F.append(f)
    return R, S, F


def mirror_rows(d):
    out = {}
    if not d:
        return out
    for k in range(10):
        for s, flip in ((0, False), (1, True)):
            f = Path(d) / ("g_d%d.s%d__vs" % (k, s)) / "games.jsonl"
            if not f.is_file():
                continue
            for line in open(f):
                g = json.loads(line)
                if g.get("fault"):
                    continue
                me = 1 if flip else 0
                w = g["winner"]
                out[(k, g["seed"], s)] = 1.0 if w == me else (0.0 if w in (0, 1) else 0.5)
    return out


def agg(S):
    n = max(1, len(S))
    fh = [s["first_hog"] for s in S if s["first_hog"] is not None]
    hogs = sum(s["hogs"] for s in S)
    return {"plays_g": sum(s["plays"] for s in S) / n, "hogs_g": hogs / n, "first_hog": np.mean(fh) if fh else float("nan"),
            "games_with_hog": len(fh) / n, "bridge": sum(s["bridge"] for s in S) / max(1, hogs),
            "lone": sum(s["lone"] for s in S) / max(1, hogs), "leak": float(np.nanmean([s["leak"] for s in S])) if S else float("nan")}


def ci(x):
    x = np.asarray(x, float)
    se = x.std(ddof=1) / math.sqrt(len(x))
    return "%+.3f [%+.3f, %+.3f] (n %d)" % (x.mean(), x.mean() - 1.96 * se, x.mean() + 1.96 * se, len(x))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--combo", action="append", default=[])
    p.add_argument("--pair", action="append", default=[])
    a = p.parse_args()
    C = {}
    print("| combination | n FL | mean G | score | mirror vs pre_v3 (n) | plays/game | Hogs/game | first Hog s (games with Hog) | bridge share | lone-Hog share | leak/game |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    fl_all = []
    for c in a.combo:
        name, rest = c.split("=", 1)
        fg, md = (rest.split("@") + [""])[:2]
        R, S, F = fl_rows(fg)
        M = mirror_rows(md)
        C[name] = (R, M)
        fl_all += F
        v = np.array(list(R.values())) if R else np.zeros((0, 6))
        s = agg(S)
        print("| %s | %d | %.3f | %.3f | %s | %.1f | %.2f | %.1f (%.2f) | %.2f | %.2f | %.2f |"
              % (name, len(v), v[:, 0].mean() if len(v) else float("nan"), v[:, 1].mean() if len(v) else float("nan"),
                 ("%.4f (%d)" % (np.mean(list(M.values())), len(M))) if M else "-", s["plays_g"], s["hogs_g"],
                 s["first_hog"], s["games_with_hog"], s["bridge"], s["lone"], s["leak"]))
    if fl_all:
        s = agg(fl_all)
        print("| FirstLight General itself (same games) | %d | - | - | - | %.1f | %.2f | %.1f (%.2f) | %.2f | %.2f | %.2f |"
              % (len(fl_all), s["plays_g"], s["hogs_g"], s["first_hog"], s["games_with_hog"], s["bridge"], s["lone"], s["leak"]))
    for pr in a.pair:
        n, r = pr.split(":")
        (Rn, Mn), (Rr, Mr) = C[n], C[r]
        com = sorted(set(Rn) & set(Rr))
        if len(com) > 1:
            print("PAIR %s - %s FL: dG %s | dscore %s" % (n, r, ci([Rn[k][0] - Rr[k][0] for k in com]),
                                                          ci([Rn[k][1] - Rr[k][1] for k in com])))
        cm = sorted(set(Mn) & set(Mr))
        if len(cm) > 1:
            print("PAIR %s - %s mirror: dscore %s" % (n, r, ci([Mn[k] - Mr[k] for k in cm])))


if __name__ == "__main__":
    main()
