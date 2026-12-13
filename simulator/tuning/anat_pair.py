"""anat: paired comparison of anat_trace.py runs on the same seeds.  python anat_pair.py REF_DIR RUN_DIR [RUN_DIR ...]
G = (own - enemy tower HP) / 1000 + 2 x crown difference (flt_gate.fl_games); score = win 1 / draw 1/2."""
import json
import sys
from pathlib import Path

import numpy as np


def load(d):
    out = {}
    for line in open(Path(d) / "games.jsonl"):
        g = json.loads(line)
        if g.get("fault"):
            continue
        te = g["towers_end"]
        G = (te["own_left_hp"] + te["own_right_hp"] + te["own_king_hp"] - te["enemy_left_hp"] - te["enemy_right_hp"]
             - te["enemy_king_hp"]) / 1000.0 + 2.0 * (g["crowns_for"] - g["crowns_against"])
        w = g["winner"]
        hog = [p[0] for p in g["plays"] if p[1] == "hog-rider"]
        out[g["seed"]] = (G, 1.0 if w == 0 else (0.0 if w == 1 else 0.5), len(hog), sum(1 for t in hog if t < 120),
                          g["first_own_tower_t"] or 999.0, len(g["plays"]))
    return out


R = load(sys.argv[1])
for d in sys.argv[2:]:
    C = load(d)
    s = sorted(set(R) & set(C))
    a = np.array([[R[k][0], C[k][0], R[k][1], C[k][1]] for k in s])
    dG = a[:, 1] - a[:, 0]; dS = a[:, 3] - a[:, 2]
    se = dG.std(ddof=1) / np.sqrt(len(s)); ses = dS.std(ddof=1) / np.sqrt(len(s))
    hog = np.mean([C[k][2] for k in s]); hog120 = np.mean([C[k][3] for k in s])
    print("PAIR %s n %d | ref G %.3f score %.3f | run G %.3f score %.3f | dG %+.3f [%+.3f, %+.3f] | dScore %+.3f [%+.3f, %+.3f] | "
          "identical G %d | run hog/game %.2f (<120s %.2f) ref %.2f | first tower lost t med run %.0f ref %.0f" % (
              Path(d).name, len(s), a[:, 0].mean(), a[:, 2].mean(), a[:, 1].mean(), a[:, 3].mean(), dG.mean(),
              dG.mean() - 1.96 * se, dG.mean() + 1.96 * se, dS.mean(), dS.mean() - 1.96 * ses, dS.mean() + 1.96 * ses,
              int((np.abs(dG) < 1e-9).sum()), hog, hog120, np.mean([R[k][2] for k in s]),
              np.median([C[k][4] for k in s]), np.median([R[k][4] for k in s])), flush=True)
