import json, sys, numpy as np
def load(d):
    out = {}
    for l in open(d + "/games.jsonl"):
        g = json.loads(l)
        if g.get("fault"):
            continue
        te = g["towers_end"]
        G = (te["own_left_hp"] + te["own_right_hp"] + te["own_king_hp"] - te["enemy_left_hp"] - te["enemy_right_hp"] - te["enemy_king_hp"]) / 1000 + 2 * (g["crowns_for"] - g["crowns_against"])
        out[g["seed"]] = (g["crowns_for"] - g["crowns_against"], G, 1.0 if g["winner"] == 0 else 0.0 if g["winner"] == 1 else 0.5,
                          g["fl"]["leak"], g["fl"]["hog_share"], g["fl"]["plays"] / g["t_end"] * 60, len(g["plays"]) / g["t_end"] * 60)
    return out
A, B = load(sys.argv[1]), load(sys.argv[2])
for nm, X in (("A", A), ("B", B)):
    v = np.array(list(X.values()))
    print(nm, "n", len(v), "crown diff %.3f G %.3f win %.3f FL leak %.2f FL hog %.3f FL plays/min %.1f ours plays/min %.1f" % tuple(v.mean(0)))
c = sorted(set(A) & set(B))
for j, nm in ((0, "crown diff"), (1, "G")):
    d = np.array([B[s][j] - A[s][j] for s in c])
    se = d.std(ddof=1) / np.sqrt(len(d))
    print("paired B-A", nm, "n", len(d), "mean %+.3f se %.3f CI [%+.3f, %+.3f]" % (d.mean(), se, d.mean() - 1.96 * se, d.mean() + 1.96 * se))
