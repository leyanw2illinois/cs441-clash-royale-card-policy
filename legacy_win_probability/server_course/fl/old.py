"""Old course pipeline (train.py models + features, 129 dev battles) scored on T1 and T3; paired bootstrap vs v1 LightGBM-60."""
import glob
import json
import pickle
import numpy as np
from sklearn.model_selection import GridSearchCV, GroupKFold
from common import ROOT, COURSE, FL, CACHE, load_battles, FINAL_TEST_FILE, convert_own
from src.features import make_samples
import train
from evalx import metrics, reconcile


def raw_t3():
    seen, out = set(), []
    files = sorted(glob.glob(str(ROOT / "event_policy/data/raw/*.json"))) + sorted(glob.glob(str(ROOT / "event_policy/data/fresh/*.json")))
    for f in files:
        for r in json.load(open(f, encoding="utf-8-sig")):
            tag = str(r.get("battle_tag", ""))
            if not tag or tag in seen or not r.get("events"):
                continue
            seen.add(tag)
            tc, oc = int(r["team_crowns"]), int(r["opponent_crowns"])
            if tc == oc:
                continue
            ev = []
            for e in r["events"]:
                e = dict(e)
                e["t_sec"] = e["t_tick"] / 20.0
                e["row"] = None if e.get("y") is None else 32 - int(e["y"]) // 1000
                ev.append(e)
            out.append({"battle_tag": tag, "source_file": "T3", "winner": "team" if tc > oc else "opponent",
                        "team_deck": r.get("team_deck") or [], "opponent_deck": r.get("opp_deck") or [], "events": ev})
    return out


allb = load_battles(COURSE)
dev = [b for b in allb if b["source_file"] != FINAL_TEST_FILE]
t1 = [b for b in allb if b["source_file"] == FINAL_TEST_FILE]
variants = {"raw": (dev, {"T1": t1, "T3": raw_t3()}),
            "oriented": ([convert_own(b, "T2") for b in dev], {"T1": [convert_own(b, "T1") for b in t1], "T3": pickle.load(open(CACHE / "tests.pkl", "rb"))["T3"]})}
res = {}
for vname, (dv, tests) in variants.items():
    ds = make_samples(dv, 60.0)
    x = [s["features"] for s in ds]
    y = np.asarray([s["label"] for s in ds])
    g = np.asarray([s["battle_tag"] for s in ds])
    for name, (pipe, grid) in train.build_models().items():
        if grid:
            se = GridSearchCV(pipe, grid, scoring="neg_log_loss", cv=GroupKFold(n_splits=5), n_jobs=1, refit=True)
            se.fit(x, y, groups=g)
            model = se.best_estimator_
        else:
            model = pipe.fit(x, y)
        out = {"cfg": str(getattr(model, "get_params", lambda: {})().get("classifier", "")), "sets": {}}
        for tn, bs in tests.items():
            ts = make_samples(bs, 60.0)
            p = reconcile(model.predict_proba([s["features"] for s in ts])[:, 1])
            yy = np.array([s["label"] for s in ts])[0::2]
            tags = [s["battle_tag"] for s in ts][0::2]
            out["sets"][tn] = {"tags": tags, "y": yy, "p": p}
            res[vname + "/" + name + "/" + tn] = metrics(yy, p)
        pickle.dump(out, open(FL / "preds" / ("old_" + name + "_" + vname + "_60.pkl"), "wb"))
        print(vname, name, {tn: (round(res[vname + "/" + name + "/" + tn]["auc"], 3), round(res[vname + "/" + name + "/" + tn]["brier"], 4)) for tn in tests}, flush=True)

# paired bootstrap: v1 lgbm-60 minus old model
new = pickle.load(open(FL / "preds" / "lgbm_60.pkl", "rb"))
from sklearn.metrics import roc_auc_score
comp = {}
for vname in variants:
    for oname in ["random_forest", "logistic_regression"]:
        f = FL / "preds" / ("old_" + oname + "_" + vname + "_60.pkl")
        if not f.exists():
            continue
        old = pickle.load(open(f, "rb"))
        for tn in ["T1", "T3"]:
            po = dict(zip(old["sets"][tn]["tags"], old["sets"][tn]["p"]))
            yo = dict(zip(old["sets"][tn]["tags"], old["sets"][tn]["y"]))
            tg = [t for t in new["sets"][tn]["tags"] if t in po]
            pn = dict(zip(new["sets"][tn]["tags"], new["sets"][tn]["p"]))
            yn = dict(zip(new["sets"][tn]["tags"], new["sets"][tn]["y"]))
            assert all(yo[t] == yn[t] for t in tg)
            Y = np.array([yn[t] for t in tg], float)
            A = np.array([pn[t] for t in tg])
            O = np.array([po[t] for t in tg])
            rng = np.random.default_rng(7)
            da, db = [], []
            for _ in range(5000):
                i = rng.integers(0, len(Y), len(Y))
                if 0 < Y[i].mean() < 1:
                    da.append(roc_auc_score(Y[i], A[i]) - roc_auc_score(Y[i], O[i]))
                db.append(np.mean((A[i] - Y[i]) ** 2) - np.mean((O[i] - Y[i]) ** 2))
            comp["v1lgbm60_minus_old_" + oname + "_" + vname + "/" + tn] = {
                "n": len(tg), "auc_diff": float(roc_auc_score(Y, A) - roc_auc_score(Y, O)),
                "auc_diff_ci95": [float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))],
                "brier_diff": float(np.mean((A - Y) ** 2) - np.mean((O - Y) ** 2)),
                "brier_diff_ci95": [float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))]}
json.dump({"metrics": res, "paired": comp, "reference_artifacts_metrics": json.load(open(COURSE / "artifacts/metrics.json"))}, open(CACHE / "old_vs_new.json", "w"), indent=1, default=float)
for k, v in comp.items():
    if "random_forest_raw" in k:
        print(k, round(v["auc_diff"], 3), [round(a, 3) for a in v["auc_diff_ci95"]], round(v["brier_diff"], 4), [round(a, 4) for a in v["brier_diff_ci95"]])
print("OLD_DONE")
