"""rs (2026-12-09): summarise out/rs/*/ runs (NEW file).

Groups finished runs (rs_done.json) by opp + search settings; per game the searching seat's view: score (win 1, draw
1/2), crown difference, G = (own - enemy tower HP) / 1000 + 2 x crown difference.  Paired against the plain (mode off)
games on the same seeds (mirror: the plain game seen from the same seat); CI = 95 % normal over seeds (both seats of a
seed averaged first).  Prints one line per group and writes out/rs/report.json."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "out" / "rs"


def view(g, seat):
    te = g["towers_end"]
    own = te["own_left_hp"] + te["own_right_hp"] + te["own_king_hp"]
    en = te["enemy_left_hp"] + te["enemy_right_hp"] + te["enemy_king_hp"]
    cd = g["crowns_for"] - g["crowns_against"]
    w = g["winner"]
    sc = 1.0 if w == 0 else (0.0 if w == 1 else 0.5)
    G = (own - en) / 1000.0 + 2.0 * cd
    if seat == 1:
        return 1.0 - sc, -cd, -G
    return sc, cd, G


def main():
    runs = defaultdict(lambda: {"games": {}, "dirs": [], "searches": 0, "wall": 0.0, "router": defaultdict(int)})
    for d in sorted(OUT.glob("*/rs_done.json")):
        D = json.load(open(d))
        a = D["args"]
        key = (a["opp"], a["mode"]) if a["mode"] == "off" else (a["opp"], a["mode"], a["K"], a["H"], a["frac"], a["we"],
                                                                  a["wb"], a["reps"])
        R = runs[key]
        R["dirs"].append(d.parent.name)
        R["searches"] += D["search"].get("searches", 0)
        R["wall"] += D["search"].get("wall", 0.0)
        for k, v in D.get("router", {}).items():
            R["router"][k] += v
        seats = (0, 1) if (a["mode"] == "off" and a["opp"] == "mirror") else ((a["seat"],) if a["opp"] == "mirror" else (0,))
        for line in open(d.parent / "games.jsonl"):
            g = json.loads(line)
            if g.get("fault"):
                continue
            for s in seats:
                R["games"][(g["seed"], s)] = view(g, s)
    rep = {}
    for key, R in sorted(runs.items(), key=lambda kv: str(kv[0])):
        base = runs.get((key[0], "off"))
        G = R["games"]
        ks = sorted(G)
        sc = np.array([G[k][0] for k in ks]); cd = np.array([G[k][1] for k in ks]); gv = np.array([G[k][2] for k in ks])
        line = {"key": list(key), "n_games": len(ks), "score": round(float(sc.mean()), 4), "crown_diff": round(float(cd.mean()), 3),
                "mean_G": round(float(gv.mean()), 3), "dirs": R["dirs"]}
        if R["searches"]:
            line["searches"] = R["searches"]
            line["s_per_search"] = round(R["wall"] / R["searches"], 3)
            line["router"] = dict(R["router"])
        if base is not None and key[1] != "off":
            by_seed = defaultdict(list)
            for k in ks:
                if k in base["games"]:
                    b = base["games"][k]
                    by_seed[k[0]].append([G[k][0] - b[0], G[k][1] - b[1], G[k][2] - b[2], G[k][0]])
            if by_seed:
                M = np.array([np.mean(v, axis=0) for v in by_seed.values()])
                n = len(M)
                se = M.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.full(4, np.nan)
                line.update({"paired_seeds": n,
                             "d_score": round(float(M[:, 0].mean()), 4), "d_score_ci": [round(float(M[:, 0].mean() - 1.96 * se[0]), 4), round(float(M[:, 0].mean() + 1.96 * se[0]), 4)],
                             "d_crown": round(float(M[:, 1].mean()), 3), "d_crown_ci": [round(float(M[:, 1].mean() - 1.96 * se[1]), 3), round(float(M[:, 1].mean() + 1.96 * se[1]), 3)],
                             "d_G": round(float(M[:, 2].mean()), 3), "d_G_ci": [round(float(M[:, 2].mean() - 1.96 * se[2]), 3), round(float(M[:, 2].mean() + 1.96 * se[2]), 3)],
                             "score_ci": [round(float(M[:, 3].mean() - 1.96 * M[:, 3].std(ddof=1) / np.sqrt(n)), 4),
                                          round(float(M[:, 3].mean() + 1.96 * M[:, 3].std(ddof=1) / np.sqrt(n)), 4)] if n > 1 else None})
        rep[" ".join(map(str, key))] = line
        print("RS", " ".join(map(str, key)), "| n %d | score %.3f crown %+.2f G %+.2f" % (len(ks), line["score"], line["crown_diff"], line["mean_G"]),
              ("| paired %d: dScore %+.3f [%+.3f,%+.3f] dCrown %+.2f [%+.2f,%+.2f] dG %+.2f [%+.2f,%+.2f]" % (
                  line["paired_seeds"], line["d_score"], *line["d_score_ci"], line["d_crown"], *line["d_crown_ci"], line["d_G"], *line["d_G_ci"])
               if "paired_seeds" in line else ""),
              ("| %.3f s/search, %s" % (line["s_per_search"], line["router"]) if "s_per_search" in line else ""), flush=True)
    (OUT / "report.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
