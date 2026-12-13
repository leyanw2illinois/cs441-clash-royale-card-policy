"""ft (2026-12-10): summary of the pre-registered formal test of xi_r1.   python ft_summary.py OUTDIR
(1) mirror: OUT/mirror/g_d<k>.s{0,1}__vs (xi_r1 seat 0 in s0, seat 1 in s1 = --swap; same seed in both), score = win 1,
    draw 1/2, faults dropped (bsd_report.games).  n = games; SE two ways: per game, and per seed (the two seat-games of
    one seed averaged, = cluster SE; the pre-registered CI uses the seed-cluster SE).  PASS iff CI lower end > 0.5.
(2) FL General paired on the same seeds: G = tower-HP diff / 1000 + 2 x crown diff (flt_gate.fl_games), dG per seed.
(3) exhibitions OUT/exh/<kind>/p*/games.jsonl.  (4) ghost: gh_analyze output.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from flt_gate import fl_games   # noqa: E402

O = Path(sys.argv[1])
NAMES = {d["id"]: d["name"] for d in json.load(open(HERE / "out" / "bsd" / "bsd_decks.json"))["decks"]}


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def mirror_games(d, flip):
    out = []
    f = d / "games.jsonl"
    if not f.is_file():
        return out
    for line in open(f):
        g = json.loads(line)
        if g.get("fault"):
            continue
        me = 1 if flip else 0
        w = g["winner"]
        out.append((g["seed"], 1.0 if w == me else (0.0 if w in (0, 1) else 0.5)))
    return out


print("FT_SUMMARY xi_r1 formal test (pre-registered 2026-12-09; card model xi_r1, timing t_pre_bin_kin_init)")
M = O / "mirror"
if M.is_dir():
    print("\n(1) PRIMARY 10-deck mirror xi_r1 vs pre_v3 (each seed played twice, xi_r1 once per seat)")
    print("| deck | games | seeds | score | 95% CI (seed cluster) |")
    print("|---|---|---|---|---|")
    allg, alls = [], []
    for k in range(10):
        G = mirror_games(M / ("g_d%d.s0__vs" % k), False) + mirror_games(M / ("g_d%d.s1__vs" % k), True)
        if not G:
            continue
        bys = {}
        for s, v in G:
            bys.setdefault(s, []).append(v)
        sm = np.array([np.mean(v) for v in bys.values()])
        allg += [v for _, v in G]
        alls += list(sm)
        se = sm.std(ddof=1) / math.sqrt(len(sm)) if len(sm) > 1 else float("nan")
        print("| %d %s | %d | %d | %.4f | [%.3f, %.3f] |" % (k, NAMES.get(k, ""), len(G), len(sm), np.mean([v for _, v in G]),
                                                         sm.mean() - 1.96 * se, sm.mean() + 1.96 * se))
    g, s = np.array(allg), np.array(alls)
    se_g = g.std(ddof=1) / math.sqrt(len(g))
    se_s = s.std(ddof=1) / math.sqrt(len(s))
    lo = g.mean() - 1.96 * se_s
    print("ALL: games %d, seeds %d, mean score %.4f | SE per game %.4f, SE seed-cluster %.4f | 95%% CI [%.4f, %.4f]"
          % (len(g), len(s), g.mean(), se_g, se_s, lo, g.mean() + 1.96 * se_s))
    print("PRIMARY %s (criterion: CI lower end %.4f > 0.5)" % ("PASS" if lo > 0.5 else "FAIL", lo))

F = O / "fl"
R = {}
for c in ("xi_r1", "pre_v3"):
    d = {}
    for r in sorted(F.glob(c + "_c*__fl")):
        if (r / "flt_done.json").is_file():
            d.update(fl_games(r))
    R[c] = d
if R["xi_r1"] or R["pre_v3"]:
    print("\n(2) FL General (v1 adapter, flt gate setup: Hog 2.6 mirror, greedy, tau 0.055), seeds 8102000-8102199")
    print("| model | n | mean G | score | crown diff | FL leak | FL hog share | our plays/game |")
    print("|---|---|---|---|---|---|---|---|")
    for c, d in R.items():
        if d:
            a = np.array(list(d.values()))
            print("| %s | %d | %.3f | %.3f | %.3f | %.2f | %.3f | %.1f |" % ((c, len(a)) + tuple(a.mean(0))))
    com = sorted(set(R["xi_r1"]) & set(R["pre_v3"]))
    if len(com) > 1:
        dg = np.array([R["xi_r1"][k][0] - R["pre_v3"][k][0] for k in com])
        ds = np.array([R["xi_r1"][k][1] - R["pre_v3"][k][1] for k in com])
        se, se2 = dg.std(ddof=1) / math.sqrt(len(dg)), ds.std(ddof=1) / math.sqrt(len(ds))
        print("paired dG xi_r1 - pre_v3: %+.3f [%+.3f, %+.3f] (n %d); dscore %+.3f [%+.3f, %+.3f]"
              % (dg.mean(), dg.mean() - 1.96 * se, dg.mean() + 1.96 * se, len(dg), ds.mean(), ds.mean() - 1.96 * se2,
                 ds.mean() + 1.96 * se2))

E = O / "exh"
if E.is_dir():
    print("\n(3) Exhibitions (seeds 7000000-7000059, our seat alternating, Hog 2.6 plain mirror, level 11, lock 1.0,")
    print("    perfect opponent-play info; xi_r1 at the pre_v3 rows' threshold 0.08)")
    print("| opponent | n | W / L / D | win % [95%] | crowns ours : FL | pre_v3 row (W / L / D) |")
    print("|---|---|---|---|---|---|")
    ref = {"general": "1 / 59 / 0 (crowns 0.02 : 1.03)", "spec2": "2 / 58 / 0 (crowns 0.03 : 0.97)",
           "everlight": "0 / 60 / 0 (crowns 0.00 : 1.12)"}
    for k in ("general", "spec2", "everlight"):
        G = []
        for f in sorted((E / k).glob("p*/games.jsonl")):
            G += [json.loads(l) for l in open(f)]
        if not G:
            continue
        w = sum(g["result_ours"] == "win" for g in G)
        lo_ = sum(g["result_ours"] == "loss" for g in G)
        dr = len(G) - w - lo_
        a, b = wilson(w, len(G))
        print("| %s | %d | %d / %d / %d | %.0f [%.0f, %.0f] | %.2f : %.2f | %s |"
              % (k, len(G), w, lo_, dr, 100 * w / len(G), 100 * a, 100 * b, np.mean([g["crowns_ours"] for g in G]),
                 np.mean([g["crowns_fl"] for g in G]), ref[k]))

GL = O / "ghost_analyze.log"
if GL.is_file():
    print("\n(4) Ghost table (gh_analyze, main table = ghost delivery >= 0.95)")
    print(GL.read_text()[-3000:])
