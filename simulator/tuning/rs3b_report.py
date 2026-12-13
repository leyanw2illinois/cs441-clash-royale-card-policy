"""rs3b (2026-12-11) reports (NEW file).

  python rs3b_report.py arms   -> out/rs3b/summary_arms.txt, arms.json, CONF_ARM (pre-registered dev condition)
  python rs3b_report.py conf   -> out/rs3b/summary_conf.txt, conf.json

arms: S20 / I20 (out/rs3b) vs F0 and R20 (out/rs3), seeds 296000-296063, paired on seeds.  Dev condition (fixed before
the arms ran): an arm qualifies if its paired dG vs F0 has a 95 % CI entirely above 0; if both qualify, the one with the
larger dG goes to the fresh seeds.  conf: fresh seeds 8102200-8102399, plain xi_r1 (P) vs xi_r1 + the qualifying search
arm (C), paired on seeds; primary = paired dG > 0 with the 95 % CI excluding 0."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rs3_report as REP        # noqa: E402

O3 = HERE / "out" / "rs3"
OB = HERE / "out" / "rs3b"


def load(base, prefix):
    g, done = {}, []
    for d in sorted(base.glob(prefix + ".c*")):
        if (d / "rs3_done.json").is_file():
            g.update(REP.games(d))
            done.append(json.loads((d / "rs3_done.json").read_text()))
    return g, done


def mci(x):
    x = np.asarray(x, float)
    h = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def paired(a, b, key):
    k = sorted(set(a) & set(b))
    return mci([a[s][key] - b[s][key] for s in k]), len(k)


def stats(g, done):
    rr = [x for v in g.values() for x in v.get("reach", [])]
    fh = [v["first_hog"] for v in g.values() if v["first_hog"] is not None]
    S = {"n": len(g), "G": mci([v["G"] for v in g.values()]), "score": mci([v["s"] for v in g.values()]),
         "hogs": float(np.mean([v["hogs"] for v in g.values()])), "first_hog": float(np.mean(fh)) if fh else None,
         "reach": float(np.mean(rr)) if rr else None, "n_hogs_tracked": len(rr)}
    srch = [d["search"] for d in done if "search" in d]
    if srch:
        ns = sum(s["searches"] for s in srch)
        S["searches_per_game"] = ns / max(1, len(g))
        S["s_per_search"] = sum(s["wall"] for s in srch) / max(1, ns)
    return S


def fmt(m):
    return "%+.3f [%+.3f, %+.3f]" % m


def arms():
    F0, dF = load(O3, "F0")
    R20, dR = load(O3, "R20")
    A = {"F0": (F0, dF), "R20": (R20, dR)}
    for k in ("S20", "I20"):
        g, d = load(OB, k)
        if g:
            A[k] = (g, d)
    J = {}
    L = ["rs3b dev arms: xi_r1 (+ search, K6, H20, fair fork) vs FL General, seeds 296000-296063, paired on seeds",
         "arm   n   mean G [95% CI]          score [95% CI]          | dG vs F0 [95% CI]      dscore vs F0 [95% CI]    "
         "| dG vs R20 [95% CI]     | searches/game  s/search | Hogs/game  first Hog s  Hogs reaching tower"]
    for k, (g, d) in A.items():
        S = stats(g, d)
        if k != "F0":
            S["dG_F0"], _ = paired(g, F0, "G")
            S["ds_F0"], _ = paired(g, F0, "s")
        if k not in ("F0", "R20"):
            S["dG_R20"], _ = paired(g, R20, "G")
        J[k] = S
        L.append("%-4s %3d  %s  %s | %s  %s | %s | %s  %s | %5.2f  %s  %s" % (
            k, S["n"], fmt(S["G"]), "%.4f [%.4f, %.4f]" % S["score"],
            fmt(S["dG_F0"]) if "dG_F0" in S else " " * 22, ("%+.4f [%+.4f, %+.4f]" % S["ds_F0"]) if "ds_F0" in S else " " * 24,
            fmt(S["dG_R20"]) if "dG_R20" in S else " " * 22,
            ("%7.1f" % S["searches_per_game"]) if "searches_per_game" in S else "      -",
            ("%7.2f" % S["s_per_search"]) if "s_per_search" in S else "      -",
            S["hogs"], ("%5.1f" % S["first_hog"]) if S["first_hog"] else "  -",
            ("%.3f (%d)" % (S["reach"], S["n_hogs_tracked"])) if S["reach"] is not None else "-"))
    q = [k for k in ("S20", "I20") if k in J and J[k]["n"] == 64 and J[k]["dG_F0"][1] > 0]
    best = max(q, key=lambda k: J[k]["dG_F0"][0]) if q else None
    L.append("dev condition (paired dG vs F0, 95%% CI above 0): S20 %s, I20 %s -> %s" % (
        "yes" if "S20" in q else "no", "yes" if "I20" in q else "no",
        ("fresh-seed confirmation with " + best) if best else "no fresh-seed run"))
    J["qualified"], J["conf_arm"] = q, best
    (OB / "arms.json").write_text(json.dumps(J, indent=1))
    (OB / "summary_arms.txt").write_text("\n".join(L) + "\n")
    if best and all(k in J and J[k]["n"] == 64 for k in ("S20", "I20")):
        (OB / "CONF_ARM").write_text(best + "\n")
    print("\n".join(L))


def conf():
    P, dP = load(OB, "P")
    C, dC = load(OB, "C")
    arm = (OB / "CONF_ARM").read_text().strip()
    SP, SC = stats(P, dP), stats(C, dC)
    dG, n = paired(C, P, "G")
    ds, _ = paired(C, P, "s")
    ok = dG[1] > 0
    L = ["rs3b fresh-seed confirmation (pre-registered, used once): seeds 8102200-8102399 vs FL General, paired on seeds",
         "plain xi_r1 (P) vs xi_r1 + %s search (C), K6, H20, fair fork" % arm,
         "P: n %d  mean G %s  score %.4f [%.4f, %.4f]  Hogs/game %.2f  reach %s" % (
             SP["n"], fmt(SP["G"]), *SP["score"], SP["hogs"], "%.3f" % SP["reach"] if SP["reach"] is not None else "-"),
         "C: n %d  mean G %s  score %.4f [%.4f, %.4f]  Hogs/game %.2f  reach %s  searches/game %.1f  s/search %.2f" % (
             SC["n"], fmt(SC["G"]), *SC["score"], SC["hogs"], "%.3f" % SC["reach"] if SC["reach"] is not None else "-",
             SC.get("searches_per_game", float("nan")), SC.get("s_per_search", float("nan"))),
         "paired (n %d): dG %s   dscore %+.4f [%+.4f, %+.4f]" % (n, fmt(dG), *ds),
         "PRIMARY (paired dG > 0 with 95%% CI excluding 0): %s" % ("MET" if ok else "NOT MET")]
    (OB / "conf.json").write_text(json.dumps({"arm": arm, "P": SP, "C": SC, "dG": dG, "dscore": ds, "n": n,
                                              "primary_met": ok}, indent=1))
    (OB / "summary_conf.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"arms": arms, "conf": conf}[sys.argv[1]]()
