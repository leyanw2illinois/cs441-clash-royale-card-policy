"""xi (2026-12-09): gate decision and summary for expert-iteration candidates (NEW file).

  python xi_decide.py --gate OUT/gate --cand xi_rN --acc ACC [--decks 0,...,9]      -> OUT/gate/<cand>/decision.json
  python xi_decide.py --gate OUT/gate --summary xi_r1,xi_r2,... [--acc_chain FILE]  -> table

Inputs per candidate C (all played WITHOUT search, greedy, flt gate setup):
  OUT/gate/C/gate.json + fl/gfl*__fl/games.jsonl + mirror/g_d<k>.s<s>__vs/   (flt_gate.py --reference: (b) vs FL General on
      the flt gate seeds, (a) 10-deck mirror vs pre_v3 through bsd2_gate.py, deck k on both seats)
  OUT/gate/C/vsprev/vp.s<s>__vs/   ((c) C vs the accepted student it was trained from, Hog 2.6 mirror, both seats)
Mirror unit = (deck, seed): the candidate's mean score over its two seats; vs pre_v3 itself that mean is 1/2 exactly, so for
ACC = pre_v3 the paired difference is unit - 1/2; otherwise unit(C) - unit(ACC) on the same games.
ACCEPT iff  mirror: mean paired difference > 1.96 SE (improvement beyond noise)  AND  FL: mean paired dG (per seed) >=
-1.96 SE (not worse beyond noise).  The FL reference for pre_v3 is flt's bs_p0 gate (same seeds, same setup; bs_p0 =
pre_v3 with zero board injection, identical outputs), copied to OUT/gate/pre_v3/gate.json by xi_go.sh.
Also logged: per-deck scores, FL score / crowns, the learner's bridge share (non-spell plays at own rows 16-18) and Hogs
per game in the FL gate games, (c) score vs the previous student.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SPELLS = {"fireball", "the-log", "zap", "arrows", "poison", "rocket", "lightning", "earthquake", "giant-snowball",
          "barbarian-barrel", "tornado", "freeze", "rage", "graveyard", "goblin-barrel", "royal-delivery", "void",
          "goblin-curse", "vines", "clone", "mirror", "heal"}


def score_of(g, seat):
    w = g["winner"]
    s = 1.0 if w == 0 else (0.0 if w == 1 else 0.5)
    return 1.0 - s if seat == 1 else s


def mirror_units(gdir):
    """{(deck, seed): mean learner score over the seats played}, per-deck scores."""
    per = defaultdict(list)
    for d in sorted((Path(gdir) / "mirror").glob("g_d*.s*__vs")):
        if not (d / "games.jsonl").is_file():
            continue
        k = int(d.name.split("_d")[1].split(".")[0])
        swap = json.load(open(d / "bsd_run.json"))["swap"] if (d / "bsd_run.json").is_file() else d.name.split(".s")[1].startswith("1")
        for line in open(d / "games.jsonl"):
            g = json.loads(line)
            if g.get("fault"):
                continue
            per[(k, g["seed"])].append(score_of(g, 1 if swap else 0))
    units = {u: float(np.mean(v)) for u, v in per.items()}
    decks = defaultdict(list)
    for (k, s), v in per.items():
        decks[k] += v
    return units, {k: round(float(np.mean(v)), 4) for k, v in sorted(decks.items())}


def fl_stats(gdir):
    J = json.load(open(Path(gdir) / "gate.json"))
    G = {int(s): v for s, v in J["per_seed_G"].items()}
    bridge = nonspell = hogs = plays = games = 0
    for f in sorted((Path(gdir) / "fl").glob("gfl*__fl/games.jsonl")):
        for line in open(f):
            g = json.loads(line)
            if g.get("fault"):
                continue
            games += 1
            for p in g["plays"]:
                plays += 1
                card, y = p[1], p[3]
                hogs += card == "hog-rider"
                if card not in SPELLS:
                    nonspell += 1
                    bridge += 16 <= y <= 18
    st = {"fl_mean_G": J["fl_mean_G"], "fl_score": J["fl_score"], "fl_crown_diff": J["fl_crown_diff"], "fl_games": J["fl_games"]}
    if games:
        st.update({"bridge_share": round(bridge / max(1, nonspell), 3), "hogs_per_game": round(hogs / games, 2),
                   "plays_per_game": round(plays / games, 1)})
    return G, st


def vsprev(gdir):
    sc = []
    for s in (0, 1):
        f = Path(gdir) / "vsprev" / ("vp.s%d__vs" % s) / "games.jsonl"
        if f.is_file():
            sc += [score_of(json.loads(l), s) for l in open(f) if not json.loads(l).get("fault")]
    return (round(float(np.mean(sc)), 4), len(sc)) if sc else (None, 0)


def mean_se(x):
    x = np.asarray(x, float)
    return float(x.mean()), (float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan"))


def decide(a):
    gate = Path(a.gate)
    cd = gate / a.cand
    U, decks = mirror_units(cd)
    if a.acc == "pre_v3":
        dm = [U[u] - 0.5 for u in U]
    else:
        UA, _ = mirror_units(gate / a.acc)
        dm = [U[u] - UA[u] for u in U if u in UA]
    m_mean = float(np.mean(list(U.values()))) if U else float("nan")
    dmm, dms = mean_se(dm)
    G, st = fl_stats(cd)
    GA, sta = fl_stats(gate / a.acc)
    dg = [G[s] - GA[s] for s in G if s in GA]
    dgm, dgs = mean_se(dg)
    vp, nvp = vsprev(cd)
    ok_m = dmm > 1.96 * dms
    ok_f = dgm >= -1.96 * dgs
    why = []
    why.append("mirror vs pre_v3 %.4f, paired vs %s %+.4f (SE %.4f, n %d) %s" % (m_mean, a.acc, dmm, dms, len(dm), "> noise" if ok_m else "NOT > 1.96 SE"))
    why.append("FL G %.3f vs %s %.3f, paired dG %+.3f (SE %.3f, n %d) %s" % (st["fl_mean_G"], a.acc, sta["fl_mean_G"], dgm, dgs, len(dg),
                                                                       "ok" if ok_f else "WORSE beyond noise"))
    dec = "ACCEPT" if (ok_m and ok_f) else "REJECT"
    out = {"cand": a.cand, "acc": a.acc, "decision": dec, "mirror_mean": round(m_mean, 4), "mirror_per_deck": decks,
           "mirror_paired_d": round(dmm, 4), "mirror_paired_se": round(dms, 4), "mirror_units": len(dm),
           "fl": st, "fl_acc": sta, "fl_paired_dG": round(dgm, 4), "fl_paired_se": round(dgs, 4), "fl_paired_n": len(dg),
           "vs_prev_score": vp, "vs_prev_games": nvp, "reason": "; ".join(why)}
    (cd / "decision.json").write_text(json.dumps(out, indent=1))
    print("XI_GATE %s mirror vs pre_v3 %.4f | per deck %s" % (a.cand, m_mean, " ".join("%d:%.3f" % (k, v) for k, v in decks.items())), flush=True)
    print("XI_GATE %s vs FL: G %.3f score %.3f crowns %+.2f | bridge share %s hogs/game %s (acc %s: G %.3f bridge %s hogs %s)" % (
        a.cand, st["fl_mean_G"], st["fl_score"], st["fl_crown_diff"], st.get("bridge_share"), st.get("hogs_per_game"),
        a.acc, sta["fl_mean_G"], sta.get("bridge_share"), sta.get("hogs_per_game")), flush=True)
    print("XI_GATE %s vs previous %s (Hog mirror, both seats): score %s over %d games" % (a.cand, a.acc, vp, nvp), flush=True)
    print("XI_DECISION", dec, out["reason"], flush=True)


def summary(a):
    gate = Path(a.gate)
    rows = []
    for c in ["pre_v3"] + [x for x in a.summary.split(",") if x]:
        d = gate / c
        if not (d / "gate.json").is_file():
            continue
        dj = json.load(open(d / "decision.json")) if (d / "decision.json").is_file() else {}
        _, st = fl_stats(d)
        U, decks = mirror_units(d)
        mm = float(np.mean(list(U.values()))) if U else 0.5
        rows.append((c, dj.get("decision", "reference"), mm, decks, st, dj.get("vs_prev_score"), dj.get("mirror_paired_d"),
                     dj.get("fl_paired_dG")))
    print("| cand | decision | 10-deck mirror vs pre_v3 | paired d vs acc | FL G | FL score | FL crowns | dG vs acc | bridge | hogs/g | vs prev | per deck |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c, dec, mm, decks, st, vp, md, dg in rows:
        print("| %s | %s | %.3f | %s | %.3f | %.3f | %+.2f | %s | %s | %s | %s | %s |" % (
            c, dec, mm, md, st["fl_mean_G"], st["fl_score"], st["fl_crown_diff"], dg, st.get("bridge_share"),
            st.get("hogs_per_game"), vp, " ".join("%d:%.2f" % (k, v) for k, v in decks.items())), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gate", required=True)
    p.add_argument("--cand", default="")
    p.add_argument("--acc", default="pre_v3")
    p.add_argument("--summary", default=None)
    a = p.parse_args()
    if a.summary is not None:
        summary(a)
    else:
        decide(a)


if __name__ == "__main__":
    main()
