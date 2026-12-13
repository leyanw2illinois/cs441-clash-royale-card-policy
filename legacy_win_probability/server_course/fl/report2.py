"""v2 selection on corpus val + one-shot test evaluation; old-vs-new; updates results.json and RESULTS_A.md."""
import json
import os
import pickle
import numpy as np
from sklearn.metrics import roc_auc_score
from common import CACHE, FL
from evalx import metrics, bootstrap

GRID = list(range(0, 241, 15))
HEAD = [0, 30, 60, 90, 120, 180, 240]
SETS = ["test", "T1", "T2", "T3"]
P = FL / "preds"
SUF = os.environ.get("SUF", "")


def load(name, c):
    f = P / (name + "_" + str(c) + SUF + ".pkl")
    return pickle.load(open(f, "rb")) if f.exists() else None


def ens(a, b):
    out = {"cfg": {"avg_of": [a["cfg"], b["cfg"]]}, "sets": {}}
    for s in a["sets"]:
        assert list(a["sets"][s]["tags"]) == list(b["sets"][s]["tags"])
        out["sets"][s] = {"tags": a["sets"][s]["tags"], "y": a["sets"][s]["y"], "p": 0.5 * (np.asarray(a["sets"][s]["p"]) + np.asarray(b["sets"][s]["p"]))}
    out["val_log_loss"] = metrics(out["sets"]["val"]["y"], out["sets"]["val"]["p"])["log_loss"]
    return out


v2 = {"val": {}, "chosen": {}, "tests": {}, "curve_T3": {}, "paired": {}}
cands = {}
for c in HEAD:
    cc = {}
    for n in ["v2lgbm", "v2tc", "v2tcdeploy", "tfm2"]:
        d = load(n, c)
        if d is not None:
            cc[n] = d
    lg = min([k for k in cc if k != "tfm2"], key=lambda k: cc[k]["val_log_loss"])
    if "tfm2" in cc:
        cc["ens_" + lg + "+tfm2"] = ens(cc[lg], cc["tfm2"])
    for k, d in cc.items():
        v2["val"][k + "@" + str(c)] = metrics(d["sets"]["val"]["y"], d["sets"]["val"]["p"])
    best = min(cc, key=lambda k: v2["val"][k + "@" + str(c)]["log_loss"])
    v2["chosen"][str(c)] = best
    cands[c] = cc
    print("val", c, {k: round(v2["val"][k + "@" + str(c)]["log_loss"], 4) for k in cc}, "->", best, flush=True)
for c in HEAD:
    pr = load("prior", c)
    for k, d in cands[c].items():
        key = k + "@" + str(c)
        v2["tests"][key] = {}
        for s in SETS:
            y, p = d["sets"][s]["y"], d["sets"][s]["p"]
            r = metrics(y, p)
            if k == v2["chosen"][str(c)] or k in ("v2tcdeploy", "v2tc"):
                r["ci95"] = bootstrap(y, p, pr["sets"][s]["p"], iters=500 if s == "test" else 2000, seed=c)
            v2["tests"][key][s] = r
dep_name = "v2tcdeploy" if load("v2tcdeploy", 60) is not None else "v2tc"
v2["deploy_preds_name"] = dep_name
for c in GRID:
    d = load(dep_name, c)
    y, p = d["sets"]["T3"]["y"], d["sets"]["T3"]["p"]
    pr = load("prior", c)
    b = bootstrap(y, p, pr["sets"]["T3"]["p"], iters=1000, seed=c)
    v2["curve_T3"][str(c)] = {"auc": metrics(y, p)["auc"], "auc_ci95": b["auc"], "brier": metrics(y, p)["brier"], "brier_ci95": b["brier"]}


def paired(newd, oldd, s, iters=5000):
    po = dict(zip(oldd["sets"][s]["tags"], oldd["sets"][s]["p"]))
    tg = [t for t in newd["sets"][s]["tags"] if t in po]
    pn = dict(zip(newd["sets"][s]["tags"], newd["sets"][s]["p"]))
    yn = dict(zip(newd["sets"][s]["tags"], newd["sets"][s]["y"]))
    Y = np.array([yn[t] for t in tg], float)
    A, O = np.array([pn[t] for t in tg]), np.array([po[t] for t in tg])
    rng = np.random.default_rng(11)
    da, db = [], []
    for _ in range(iters):
        i = rng.integers(0, len(Y), len(Y))
        if 0 < Y[i].mean() < 1:
            da.append(roc_auc_score(Y[i], A[i]) - roc_auc_score(Y[i], O[i]))
        db.append(np.mean((A[i] - Y[i]) ** 2) - np.mean((O[i] - Y[i]) ** 2))
    return {"n": len(tg), "auc_diff": float(roc_auc_score(Y, A) - roc_auc_score(Y, O)), "auc_diff_ci95": [float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))],
            "brier_diff": float(np.mean((A - Y) ** 2) - np.mean((O - Y) ** 2)), "brier_diff_ci95": [float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))]}


best60 = cands[60][v2["chosen"]["60"]]
oldrf = pickle.load(open(P / "old_random_forest_raw_60.pkl", "rb"))
v1 = load("lgbm", 60)
for s in ["T1", "T3"]:
    v2["paired"]["v2best60_minus_oldRF/" + s] = paired(best60, oldrf, s)
    v2["paired"]["v2best60_minus_v1lgbm60/" + s] = paired(best60, v1, s)
v2["lgb_summary"] = json.load(open(CACHE / ("v2_lgb" + SUF + ".json")))
if (CACHE / ("val_tfm2" + SUF + ".json")).exists():
    t = json.load(open(CACHE / ("val_tfm2" + SUF + ".json")))
    v2["tfm2_summary"] = {"best_epoch": t["best_epoch"], "epochs_run": len(t["history"]), "params": t["params"], "size_bytes": t["size_bytes"]}
v2["deploy_files"] = {f: os.path.getsize(FL / "deploy" / f) for f in sorted(os.listdir(FL / "deploy")) if not f.startswith("__") and "smoke" not in f}
R = json.load(open(FL / "results.json"))
R["old_pipeline"] = json.load(open(CACHE / "old_vs_new.json"))
R["v2"] = v2
json.dump(R, open(FL / ("results" + SUF + ".json"), "w"), indent=1, default=float)

f3 = lambda x: "nan" if x is None or x != x else "%.3f" % x
ci = lambda r, k: f3(r[k]) + " [" + f3(r["ci95"][k][0]) + ", " + f3(r["ci95"][k][1]) + "]" if "ci95" in r else f3(r[k])
txt = open(FL / "RESULTS_A.md").read().split("\n# v2")[0]
L = ["", "# v2 (round 2)", "",
     "Note: T1-T3 had already been scored for v1 before v2 was built. No v2 choice used test numbers; every choice below was made on corpus validation only.", "",
     "## Old course pipeline rerun (train.py models + features, 129 dev battles, 60 s)", ""]
O = R["old_pipeline"]["metrics"]
L += ["| variant/model | T1 AUC | T1 Brier | T3 AUC | T3 Brier |", "|---|---|---|---|---|"]
for k in sorted(set(k.rsplit("/", 1)[0] for k in O)):
    L.append("| %s | %s | %s | %s | %s |" % (k, f3(O[k + "/T1"]["auc"]), f3(O[k + "/T1"]["brier"]), f3(O[k + "/T3"]["auc"]), f3(O[k + "/T3"]["brier"])))
L += ["", "raw = original features on the original JSON (as train.py); oriented = same models with the v1 coordinate fix. artifacts/metrics.json reference: RF T1 AUC 0.618, Brier 0.232.", "",
      "## Paired battle-level bootstrap at 60 s (new minus old; negative Brier = new better)", "", "| comparison | n | AUC diff [95% CI] | Brier diff [95% CI] |", "|---|---|---|---|"]
allp = dict(R["old_pipeline"]["paired"])
allp.update(v2["paired"])
for k, v in allp.items():
    if "raw" in k or "v2best" in k:
        L.append("| %s | %d | %s [%s, %s] | %s [%s, %s] |" % (k, v["n"], f3(v["auc_diff"]), f3(v["auc_diff_ci95"][0]), f3(v["auc_diff_ci95"][1]), f3(v["brier_diff"]), f3(v["brier_diff_ci95"][0]), f3(v["brier_diff_ci95"][1])))
S = v2["lgb_summary"]
L += ["", "## v2 validation", "", "Feature ablation at 60 s (LightGBM, lr 0.1): " + json.dumps({k: round(v["val_log_loss"], 4) for k, v in S["ablation_60"].items()}) + "; kept groups: " + str(S["kept_groups"]), "",
      "| model | " + " | ".join(str(c) + " s" for c in HEAD) + " |", "|---|" + "---|" * len(HEAD)]
names = sorted(set(k.split("@")[0] for k in v2["val"]))
for n in names:
    L.append("| " + n + " | " + " | ".join(f3(v2["val"].get(n + "@" + str(c), {}).get("log_loss")) for c in HEAD) + " |")
L += ["", "Chosen per cutoff (lowest val log loss): " + json.dumps(v2["chosen"]), "", "Time-conditioned LightGBM summary: " + json.dumps({k: (v if isinstance(v, str) else {"iters": v.get("iters"), "xz_bytes": v.get("xz_bytes")}) for k, v in S["tc"].items()}), "",
      "Transformer v2: " + json.dumps(v2.get("tfm2_summary", {})), ""]
for s in SETS:
    L += ["## v2 test: " + s + " (60 s)", "", "| model | accuracy | AUC | log loss | Brier | ECE | Brier - prior |", "|---|---|---|---|---|---|---|"]
    for n in names:
        r = v2["tests"].get(n + "@60", {}).get(s)
        if r:
            bd = r.get("ci95", {}).get("brier_minus_prior")
            L.append("| %s | %s | %s | %s | %s | %s | %s |" % (n, ci(r, "accuracy"), ci(r, "auc"), ci(r, "log_loss"), ci(r, "brier"), ci(r, "ece"), (f3(bd["point"]) + " [" + f3(bd["ci95"][0]) + ", " + f3(bd["ci95"][1]) + "]") if bd else "-"))
    L.append("")
L += ["## v2 chosen model by cutoff: AUC / Brier", "", "| set | " + " | ".join(str(c) + " s" for c in HEAD) + " |", "|---|" + "---|" * len(HEAD)]
for s in SETS:
    L.append("| " + s + " | " + " | ".join(f3(v2["tests"][v2["chosen"][str(c)] + "@" + str(c)][s]["auc"]) + " / " + f3(v2["tests"][v2["chosen"][str(c)] + "@" + str(c)][s]["brier"]) for c in HEAD) + " |")
L += ["", "## Deployed time-conditioned model (" + dep_name + ") on T3, every 15 s: AUC [95% CI]", "", " | ".join(c + " s: " + f3(v["auc"]) + " [" + f3(v["auc_ci95"][0]) + ", " + f3(v["auc_ci95"][1]) + "]" for c, v in v2["curve_T3"].items()), "",
      "## Deploy files (course/fl/deploy/)", "", json.dumps(v2["deploy_files"]), "", "Load: from predict import predict_curve (run inside deploy/); needs numpy, lightgbm, joblib.", ""]
if (FL / "notes_A2.md").exists():
    L.append(open(FL / "notes_A2.md").read())
open(FL / ("RESULTS_A" + SUF + ".md"), "w").write(txt + "\n".join(L))
print("REPORT2_DONE")
