"""Course features on corpus; prior / logistic regression / LightGBM chosen on corpus val log loss.
Usage: tab.py CUTOFF [SUBSAMPLE]. Writes cache/val_tab_C.json, preds/<model>_C.pkl, models/."""
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool
import joblib
import lightgbm as lgb
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler
from common import CACHE, FL, compact_to_dict
from src.features import perspective_features
from evalx import metrics, reconcile

C = float(sys.argv[1])
SUB = int(sys.argv[2]) if len(sys.argv) > 2 else 0
TAG = str(int(C)) + ("_smoke" if SUB else "")
t0 = time.time()
D = pickle.load(open(CACHE / "corpus.pkl", "rb"))
B, split = D["battles"], D["split"]
idx = {s: np.where(split == k)[0] for k, s in enumerate(["train", "val", "test"])}
if SUB:
    rng = np.random.default_rng(0)
    idx = {s: rng.choice(v, min(len(v), SUB if s == "train" else SUB // 5), replace=False) for s, v in idx.items()}
TESTS = pickle.load(open(CACHE / "tests.pkl", "rb"))


def feats(i):
    b = compact_to_dict(B[i])
    return [perspective_features(b, "team", C), perspective_features(b, "opponent", C)]


def rows(ids):
    with Pool(5) as pool:
        out = pool.map(feats, ids, chunksize=2000)
    return [r for pair in out for r in pair]


def labels_corpus(ids):
    lab = np.array([B[i][1] for i in ids])
    return np.stack([lab, 1 - lab], 1).ravel()


Xd = {s: rows(idx[s]) for s in idx}
Yr = {s: labels_corpus(idx[s]) for s in idx}
Ytag = {s: [B[i][0] for i in idx[s]] for s in idx}
for name, bs in TESTS.items():
    Xd[name] = [perspective_features(b, p, C) for b in bs for p in ("team", "opponent")]
    Yr[name] = np.array([int(b["winner"] == p) for b in bs for p in ("team", "opponent")])
    Ytag[name] = [b["battle_tag"] for b in bs]
print("features", round(time.time() - t0), "s", flush=True)
vec = DictVectorizer(sparse=True)
X = {"train": vec.fit_transform(Xd["train"]).astype(np.float32).tocsr()}
for s in Xd:
    if s != "train":
        X[s] = vec.transform(Xd[s]).astype(np.float32).tocsr()
del Xd
print("X", X["train"].shape, round(time.time() - t0), "s", flush=True)
yb = {s: Yr[s][0::2] for s in Yr}
val = {"cutoff": C, "n_features": X["train"].shape[1], "n_train_rows": X["train"].shape[0], "configs": []}
preds = {}


def record(model, cfg, prow_fn, keep):
    pv = reconcile(prow_fn(X["val"]))
    m = metrics(yb["val"], pv)
    val["configs"].append({"model": model, "cfg": cfg, "val": m})
    print(model, cfg, round(m["log_loss"], 4), round(m["auc"], 4), round(time.time() - t0), flush=True)
    if model not in preds or m["log_loss"] < preds[model]["val_log_loss"]:
        preds[model] = {"val_log_loss": m["log_loss"], "cfg": cfg, "fn": prow_fn, "obj": keep}


prior = float(Yr["train"].mean())
record("prior", {"p": prior}, lambda Z: np.full(Z.shape[0], prior), None)
for c in [0.05, 0.2, 1.0, 5.0]:
    lr = make_pipeline(MaxAbsScaler(), LogisticRegression(C=c, max_iter=3000))
    lr.fit(X["train"], Yr["train"])
    record("logreg", {"C": c}, (lambda m: lambda Z: m.predict_proba(Z)[:, 1])(lr), lr)
dtr = lgb.Dataset(X["train"], Yr["train"], free_raw_data=False)
dva = lgb.Dataset(X["val"], Yr["val"], reference=dtr)
for leaves in [15, 63]:
    params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": leaves, "min_data_in_leaf": 200,
              "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
              "num_threads": 5, "verbose": -1, "seed": 0}
    bst = lgb.train(params, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    record("lgbm", {"num_leaves": leaves, "best_iter": bst.best_iteration},
           (lambda m: lambda Z: m.predict(Z, num_iteration=m.best_iteration))(bst), bst)

os.makedirs(FL / "preds", exist_ok=True)
os.makedirs(FL / "models", exist_ok=True)
for model, d in preds.items():
    out = {"cfg": d["cfg"], "val_log_loss": d["val_log_loss"], "sets": {}}
    for s in X:
        out["sets"][s] = {"tags": Ytag[s], "y": yb[s], "p": reconcile(d["fn"](X[s]))}
    pickle.dump(out, open(FL / "preds" / (model + "_" + TAG + ".pkl"), "wb"))
    if model == "logreg":
        path = FL / "models" / ("logreg_" + TAG + ".joblib")
        joblib.dump({"vectorizer": vec, "model": d["obj"], "cutoff": C}, path, compress=3)
        val["logreg_size_bytes"] = os.path.getsize(path)
    if model == "lgbm":
        path = FL / "models" / ("lgbm_" + TAG + ".joblib")
        joblib.dump({"vectorizer": vec, "booster_str": d["obj"].model_to_string(num_iteration=d["obj"].best_iteration), "cutoff": C}, path, compress=3)
        val["lgbm_size_bytes"] = os.path.getsize(path)
val["chosen"] = {m: d["cfg"] for m, d in preds.items()}
json.dump(val, open(CACHE / ("val_tab_" + TAG + ".json"), "w"), indent=1)
print("TAB_DONE", TAG, round(time.time() - t0), "s")
