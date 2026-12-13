import json
import pickle
import numpy as np
from sklearn.metrics import roc_auc_score
from common import FL

P = FL / "preds"
new = pickle.load(open(P / "v2tcdeploy_60.pkl", "rb"))
old = pickle.load(open(P / "old_random_forest_raw_60.pkl", "rb"))
out = {}
for s in ["T1", "T3"]:
    po = dict(zip(old["sets"][s]["tags"], old["sets"][s]["p"]))
    pn = dict(zip(new["sets"][s]["tags"], new["sets"][s]["p"]))
    yn = dict(zip(new["sets"][s]["tags"], new["sets"][s]["y"]))
    tg = [t for t in new["sets"][s]["tags"] if t in po]
    Y = np.array([yn[t] for t in tg], float)
    A, O = np.array([pn[t] for t in tg]), np.array([po[t] for t in tg])
    rng = np.random.default_rng(11)
    da, db = [], []
    for _ in range(5000):
        i = rng.integers(0, len(Y), len(Y))
        if 0 < Y[i].mean() < 1:
            da.append(roc_auc_score(Y[i], A[i]) - roc_auc_score(Y[i], O[i]))
        db.append(np.mean((A[i] - Y[i]) ** 2) - np.mean((O[i] - Y[i]) ** 2))
    out[s] = {"n": len(tg), "auc_diff": float(roc_auc_score(Y, A) - roc_auc_score(Y, O)), "auc_diff_ci95": [float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))],
              "brier_diff": float(np.mean((A - Y) ** 2) - np.mean((O - Y) ** 2)), "brier_diff_ci95": [float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))]}
R = json.load(open(FL / "results.json"))
R["paired_deployed_lgbm60_minus_old_rf"] = out
json.dump(R, open(FL / "results.json", "w"), indent=1, default=float)
f = lambda x: "%.3f" % x
L = ["", "## Paired bootstrap at 60 s: deployed LightGBM (deploy/win_model.joblib) minus old RF", "",
     "results.json key: paired_deployed_lgbm60_minus_old_rf. Battle-level, 5000 resamples; negative Brier = deployed model better.", "",
     "| set | n | AUC diff [95% CI] | Brier diff [95% CI] |", "|---|---|---|---|"]
for s, v in out.items():
    L.append("| %s | %d | %s [%s, %s] | %s [%s, %s] |" % (s, v["n"], f(v["auc_diff"]), f(v["auc_diff_ci95"][0]), f(v["auc_diff_ci95"][1]), f(v["brier_diff"]), f(v["brier_diff_ci95"][0]), f(v["brier_diff_ci95"][1])))
open(FL / "RESULTS_A.md", "a").write("\n".join(L) + "\n")
print("\n".join(L[-2:]))
