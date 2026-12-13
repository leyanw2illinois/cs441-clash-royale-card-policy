"""Collect val choices + one-shot test evaluation -> results.json, RESULTS_A.md"""
import glob
import json
import os
import pickle
import numpy as np
from common import CACHE, FL, CUTOFFS
from evalx import metrics, bootstrap

MODELS = ["prior", "logreg", "lgbm", "tfm"]
SETS = ["test", "T1", "T2", "T3"]
NAMES = {"test": "corpus test", "T1": "T1 ranked_top_part02 (44)", "T2": "T2 course dev (129)", "T3": "T3 event_policy raw+fresh (789)"}
prep = json.load(open(CACHE / "prep_stats.json"))
res = {"data": prep, "val": {}, "tests": {}, "files": {}}
for c in CUTOFFS:
    p = CACHE / ("val_tab_" + str(c) + ".json")
    if p.exists():
        res["val"]["tab_" + str(c)] = json.load(open(p))
if (CACHE / "val_tfm.json").exists():
    res["val"]["tfm"] = json.load(open(CACHE / "val_tfm.json"))


def load(m, c):
    f = FL / "preds" / (m + "_" + str(c) + os.environ.get("SUF", "") + ".pkl")
    return pickle.load(open(f, "rb")) if f.exists() else None


for c in CUTOFFS:
    pr = load("prior", c)
    if pr is None:
        continue
    for m in MODELS:
        d = load(m, c)
        if d is None:
            continue
        key = m + "@" + str(c)
        res["tests"][key] = {"cfg": d["cfg"], "val_log_loss": d["val_log_loss"], "val": None, "sets": {}}
        if "val" in d["sets"]:
            res["tests"][key]["val"] = metrics(d["sets"]["val"]["y"], d["sets"]["val"]["p"])
        for s in SETS:
            if s not in d["sets"]:
                continue
            y, p = d["sets"][s]["y"], d["sets"][s]["p"]
            assert list(d["sets"][s]["tags"]) == list(pr["sets"][s]["tags"])
            r = metrics(y, p)
            r["base_rate_team"] = float(np.mean(y))
            iters = 500 if s == "test" else 2000
            r["ci95"] = bootstrap(y, p, pr["sets"][s]["p"], iters=iters, seed=c)
            res["tests"][key]["sets"][s] = r
        print(key, {s: round(v["auc"], 3) for s, v in res["tests"][key]["sets"].items()}, flush=True)
for f in sorted(glob.glob(str(FL / "models" / "*"))):
    if "smoke" not in f:
        res["files"][os.path.basename(f)] = os.path.getsize(f)
json.dump(res, open(FL / "results.json", "w"), indent=1, default=float)


def f3(x):
    return "nan" if x is None or x != x else ("%.3f" % x)


def ci(r, k):
    return f3(r[k]) + " [" + f3(r["ci95"][k][0]) + ", " + f3(r["ci95"][k][1]) + "]"


L = ["# RESULTS_A: win prediction trained on the FirstLight corpus", "",
     "All numbers are also in results.json. Model settings were chosen on corpus validation log loss only; test sets were scored once.", "",
     "## Data", "", "Corpus prep counts: " + json.dumps(prep["stats"]), "", "Self-collected test sets: " + json.dumps(prep["tests"]), "",
     "## Validation (corpus val, battle-level reconciled log loss of the chosen config)", "",
     "| model | " + " | ".join(str(c) + " s" for c in CUTOFFS) + " |", "|---|" + "---|" * len(CUTOFFS)]
for m in MODELS:
    L.append("| " + m + " | " + " | ".join(f3(res["tests"].get(m + "@" + str(c), {}).get("val_log_loss")) for c in CUTOFFS) + " |")
L += ["", "Chosen configs: " + json.dumps({k: v["cfg"] for k, v in res["tests"].items()}, default=float), ""]
for s in SETS:
    L += ["## " + NAMES[s] + ", 60 s cutoff", "", "| model | n | team win rate | accuracy | AUC | log loss | Brier | ECE | Brier - prior [95% CI] |", "|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        r = res["tests"].get(m + "@60", {}).get("sets", {}).get(s)
        if r:
            bd = r["ci95"]["brier_minus_prior"]
            L.append("| %s | %d | %.3f | %s | %s | %s | %s | %s | %s [%s, %s] |" % (m, r["n"], r["base_rate_team"], ci(r, "accuracy"), ci(r, "auc"), ci(r, "log_loss"), ci(r, "brier"), ci(r, "ece"), f3(bd["point"]), f3(bd["ci95"][0]), f3(bd["ci95"][1])))
    L.append("")
L += ["## Win probability over time (AUC / Brier by cutoff)", "", "| model | set | " + " | ".join(str(c) + " s" for c in CUTOFFS) + " |", "|---|---|" + "---|" * len(CUTOFFS)]
for m in MODELS[1:]:
    for s in SETS:
        cells = []
        for c in CUTOFFS:
            r = res["tests"].get(m + "@" + str(c), {}).get("sets", {}).get(s)
            cells.append(f3(r["auc"]) + " / " + f3(r["brier"]) if r else "-")
        L.append("| " + m + " | " + s + " | " + " | ".join(cells) + " |")
L += ["", "## Model files", "", json.dumps(res["files"]), ""]
if (FL / "notes_A.md").exists():
    L += [open(FL / "notes_A.md").read()]
open(FL / "RESULTS_A.md", "w").write("\n".join(L))
print("REPORT_DONE")
