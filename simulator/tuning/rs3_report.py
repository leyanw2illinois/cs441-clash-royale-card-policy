"""rs3 (2026-12-10) reports (NEW file).  "best response to a known opponent" (FL's real network in the rollouts).

  python rs3_report.py timing   -> out/rs3/summary_1.txt, out/rs3/timing.json (smoke dirs out/rs3/smoke/T*)
  python rs3_report.py arms     -> out/rs3/summary_2.txt, out/rs3/arms.json, out/rs3/RULE_MET if the pre-set rule holds
Rule: best search arm (highest score) has score >= 0.20, or paired dG vs F0 >= +1.5 with the 95 % CI excluding 0."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
O = HERE / "out" / "rs3"


def games(d):
    out = {}
    for line in open(d / "games.jsonl"):
        g = json.loads(line)
        if g.get("fault"):
            continue
        te = g["towers_end"]
        G = (te["own_left_hp"] + te["own_right_hp"] + te["own_king_hp"] - te["enemy_left_hp"] - te["enemy_right_hp"]
             - te["enemy_king_hp"]) / 1000.0 + 2.0 * (g["crowns_for"] - g["crowns_against"])
        w = g["winner"]
        hog = [p for p in g.get("plays", []) if p[1] == "hog-rider"]
        out[int(g["seed"])] = {"G": G, "s": 1.0 if w == 0 else (0.0 if w == 1 else 0.5), "hogs": len(hog),
                               "first_hog": hog[0][0] if hog else None}
    hf = d / "hogs.jsonl"
    if hf.is_file():
        for line in open(hf):
            h = json.loads(line)
            if h["seed"] in out:
                out[h["seed"]]["reach"] = [int(x[2]) for x in h["hogs"]]
    return out


def arm(prefix, base=O):
    out, done = {}, []
    for d in sorted(base.glob(prefix + ".c*")):
        if (d / "rs3_done.json").is_file():
            out.update(games(d))
            done.append(json.loads((d / "rs3_done.json").read_text()))
    return out, done


def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float("nan"),) * 3
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    return float(m), float(m - 1.96 * se), float(m + 1.96 * se)


def timing():
    L = ["rs3 step 1: smoke + timing (best response to a known opponent: FirstLight General's real network in the rollouts)",
         "arm  H  games  wall_s  s/game  s/search  searches  clone_ms/search  fl_roll acts  est. 64-game arm min (5 procs, 8 x 8-game chunks)"]
    J = {}
    for d in sorted((O / "smoke").glob("T*")):
        f = d / "rs3_done.json"
        if not f.is_file():
            continue
        j = json.loads(f.read_text())
        a = j["args"]
        st = j.get("search", {})
        n = a["games"]
        est = j["wall_s"] * 8.0 / n * 8.0 / 5.0 / 60.0
        J[d.name] = {"H": a["H"], "roll": a["roll"], "games": n, "wall_s": j["wall_s"], "s_per_game": j["s_per_game"],
                     "s_per_search": j.get("s_per_search"), "est_arm_min": round(est, 1), "check": j.get("check")}
        L.append("%-4s %2d %5d %7.0f %7.1f %8s %8s %8s %10s %8.0f" % (
            d.name, a["H"], n, j["wall_s"], j["s_per_game"], j.get("s_per_search"), st.get("searches"),
            round(1000 * st.get("clone_s", 0) / max(1, st.get("searches", 1)), 1) if st else "-",
            (j.get("fl_roll") or {}).get("acts", "-"), est))
        if j.get("check"):
            c = j["check"]
            L.append("     determinism check (%s): %d forked states, same FL action %d / %d, identical observation %d / %d%s" % (
                d.name, c["n"], c["same_action"], c["n"], c["same_obs"], c["n"],
                ("; first diff " + json.dumps(c["diffs"][0])[:300]) if c["diffs"] else ""))
    aff = [J[k]["H"] for k in J if J[k]["roll"] == "fl" and J[k]["est_arm_min"] <= 75]
    hmax = max(aff) if aff else 0
    J["chosen"] = {"R30": any(J[k]["H"] == 30 and J[k]["roll"] == "fl" and J[k]["est_arm_min"] <= 75 for k in J if k != "chosen"),
                   "longest_affordable_H": hmax}
    L.append("R30 affordable (est. <= 75 min per 64-game arm): %s; longest horizon within 75 min: %s (R10 and R20 run as "
             "specified regardless; estimate = smoke wall x 8 / games x 8 chunks / 5 procs, no credit for batching across 16 games)" % (
                 J["chosen"]["R30"], ("H%d" % hmax) if hmax else "none"))
    (O / "timing.json").write_text(json.dumps(J, indent=1))
    (O / "summary_1.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    if J["chosen"]["R30"]:
        (O / "DO_R30").write_text("1\n")


def arms():
    names = ["F0", "Fold", "R10", "R20", "R30", "Rv"]
    A = {k: arm(k)[0] for k in names}
    A = {k: v for k, v in A.items() if v}
    L = ["rs3 step 2: xi_r1 vs FirstLight General, seeds 296000-296063 (best response to a known opponent)",
         "arm   n   mean G   score  | paired vs F0: dG [95% CI]   dscore [95% CI] | Hogs/game  first Hog s  Hogs reaching tower"]
    J = {}
    for k, g in A.items():
        G = np.array([v["G"] for v in g.values()]); S = np.array([v["s"] for v in g.values()])
        hogs = np.mean([v["hogs"] for v in g.values()])
        fh = [v["first_hog"] for v in g.values() if v["first_hog"] is not None]
        rr = [x for v in g.values() for x in v.get("reach", [])]
        row = {"n": len(g), "G": float(G.mean()), "score": float(S.mean()), "hogs": float(hogs),
               "first_hog": float(np.mean(fh)) if fh else None, "reach": float(np.mean(rr)) if rr else None}
        s = "%-5s %3d %+7.3f %7.4f" % (k, len(g), G.mean(), S.mean())
        if k != "F0" and "F0" in A:
            com = sorted(set(g) & set(A["F0"]))
            dG = ci([g[x]["G"] - A["F0"][x]["G"] for x in com]); dS = ci([g[x]["s"] - A["F0"][x]["s"] for x in com])
            row.update({"dG": dG, "dscore": dS, "paired_n": len(com)})
            s += "  | %+.3f [%+.3f, %+.3f]   %+.4f [%+.4f, %+.4f]" % (*dG, *dS)
        else:
            s += "  | %35s" % ""
        s += " | %5.2f  %7s  %s" % (hogs, "%.1f" % row["first_hog"] if fh else "-",
                                    "%.3f (%d)" % (row["reach"], len(rr)) if rr else "-")
        J[k] = row
        L.append(s)
    srch = [k for k in J if k != "F0"]
    rule = False
    if srch:
        best = max(srch, key=lambda k: (J[k]["score"], J[k]["G"]))
        b = J[best]
        rule = b["score"] >= 0.20 or ("dG" in b and b["dG"][0] >= 1.5 and b["dG"][1] > 0)
        L.append("best search arm %s: score %.4f, paired dG %s -> pre-set rule (score >= 0.20 or dG >= +1.5 with CI > 0): %s" % (
            best, b["score"], "%+.3f [%+.3f, %+.3f]" % tuple(b["dG"]) if "dG" in b else "-", "MET" if rule else "not met"))
        J["best"], J["rule"] = best, rule
    (O / "arms.json").write_text(json.dumps(J, indent=1))
    (O / "summary_2.txt").write_text("\n".join(L) + "\n")
    if rule:
        (O / "RULE_MET").write_text(J["best"] + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"timing": timing, "arms": arms}[sys.argv[1]]()
