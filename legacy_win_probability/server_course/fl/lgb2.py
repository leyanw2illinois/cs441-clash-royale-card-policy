"""v2 LightGBM: richer features, ablation, per-cutoff models, one time-conditioned model, deployable model.
All choices on corpus validation. Usage: lgb2.py [SUBSAMPLE]"""
import json
import lzma
import os
import pickle
import sys
import time
from multiprocessing import Pool
import lightgbm as lgb
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction import DictVectorizer
from common import CACHE, FL, compact_to_dict
from feat2 import extra_features, MatchupTE
from src.features import perspective_features, normalize_card
from evalx import metrics, reconcile

SUB = int(sys.argv[1]) if len(sys.argv) > 1 else 0
SUF = "_smoke" if SUB else ""
GRID = list(range(0, 241, 15))
HEAD = [0, 30, 60, 90, 120, 180, 240]
t0 = time.time()
log = lambda *a: print(round(time.time() - t0), *a, flush=True)
D = pickle.load(open(CACHE / "corpus.pkl", "rb"))
B, split = D["battles"], D["split"]
idx = {s: np.where(split == k)[0] for k, s in enumerate(["train", "val", "test"])}
if SUB:
    r0 = np.random.default_rng(0)
    idx = {s: r0.choice(v, min(len(v), SUB if s == "train" else SUB // 5), replace=False) for s, v in idx.items()}
TESTS = pickle.load(open(CACHE / "tests.pkl", "rb"))
TNAMES = ["T1", "T2", "T3"]

# ---- matchup target encoding (train split only; out-of-fold for train rows)
vocab = {}
for i in idx["train"]:
    for c in B[i][2] + B[i][3]:
        vocab.setdefault(normalize_card(c), len(vocab))
V = len(vocab)


def deck_idx(decks):
    M = np.full((len(decks), 8), -1)
    for r, d in enumerate(decks):
        u = [vocab[c] for c in dict.fromkeys(map(normalize_card, d)) if c in vocab][:8]
        M[r, :len(u)] = u
    return M


def fit_te(ids):
    A, O = deck_idx([B[i][2] for i in ids]), deck_idx([B[i][3] for i in ids])
    y = np.array([B[i][1] for i in ids], float)
    cw, cg, pw, pg = np.zeros(V + 1), np.zeros(V + 1), np.zeros((V + 1, V + 1)), np.zeros((V + 1, V + 1))
    Y8 = np.repeat(y[:, None], 8, 1)
    np.add.at(cw, A.ravel(), Y8.ravel()); np.add.at(cg, A.ravel(), 1)
    np.add.at(cw, O.ravel(), 1 - Y8.ravel()); np.add.at(cg, O.ravel(), 1)
    I = np.repeat(A[:, :, None], 8, 2).ravel()
    J = np.repeat(O[:, None, :], 8, 1).ravel()
    Y64 = np.repeat(y, 64)
    np.add.at(pw, (I, J), Y64); np.add.at(pg, (I, J), 1)
    np.add.at(pw, (J, I), 1 - Y64); np.add.at(pg, (J, I), 1)
    # index -1 maps to the extra slot V; drop it
    return MatchupTE(vocab, cw[:V], cg[:V], pw[:V, :V], pg[:V, :V])


fold = np.random.default_rng(1).integers(0, 5, len(B))
tr = idx["train"]
TEF = {}
for k in range(5):
    tek = fit_te(tr[fold[tr] != k])
    for i in tr[fold[tr] == k]:
        TEF[i] = (tek.features(B[i][2], B[i][3]), tek.features(B[i][3], B[i][2]))
te_full = fit_te(tr)
for s in ("val", "test"):
    for i in idx[s]:
        TEF[i] = (te_full.features(B[i][2], B[i][3]), te_full.features(B[i][3], B[i][2]))
TT = {n: [(te_full.features(b["team_deck"], b["opponent_deck"]), te_full.features(b["opponent_deck"], b["team_deck"])) for b in TESTS[n]] for n in TNAMES}
os.makedirs(FL / "models", exist_ok=True)
pickle.dump(te_full, open(FL / "models" / ("v2_te" + SUF + ".pkl"), "wb"))
log("te done", V)


def feat(key, p, c):
    src, i = key
    if src == "c":
        b, te = compact_to_dict(B[i]), TEF[i]
    else:
        b, te = TESTS[src][i], TT[src][i]
    f = perspective_features(b, p, c)
    f.update(extra_features(b, p, c, ("elixir", "deck", "proxy")))
    f.update(te[0 if p == "team" else 1])
    return f


VEC = None


def work(items):
    rows = []
    for key, c in items:
        rows.append(feat(key, "team", c))
        rows.append(feat(key, "opponent", c))
    return VEC.transform(rows).astype(np.float32).tocsr()


samp = [(("c", int(i)), c) for i in idx["train"][:20000] for c in (60, 240)]
VEC = DictVectorizer(sparse=True).fit([feat(k, p, c) for k, c in samp for p in ("team", "opponent")])
NAMES = VEC.feature_names_
log("vocab", len(NAMES))


def build(items):
    chunks = [items[s:s + 2000] for s in range(0, len(items), 2000)]
    with Pool(5) as pool:
        return sp.vstack(pool.map(work, chunks)).tocsr()


def lab_rows(items):
    y = []
    for (src, i), c in items:
        v = B[i][1] if src == "c" else int(TESTS[src][i]["winner"] == "team")
        y += [v, 1 - v]
    return np.array(y, np.float32)


X, Y, KEYS = {}, {}, {}
evalsets = {"val": [("c", int(i)) for i in idx["val"]], "test": [("c", int(i)) for i in idx["test"]]}
for n in TNAMES:
    evalsets[n] = [(n, j) for j in range(len(TESTS[n]))]
for s, keys in evalsets.items():
    for c in GRID:
        it = [(k, c) for k in keys]
        X[(s, c)], Y[(s, c)] = build(it), lab_rows(it)
    KEYS[s] = [B[i][1 - 1] if src == "c" else TESTS[src][i]["battle_tag"] for src, i in keys]
log("eval matrices")
trkeys = [("c", int(i)) for i in idx["train"]]
for c in HEAD:
    it = [(k, c) for k in trkeys]
    X[("train", c)], Y[("train", c)] = build(it), lab_rows(it)
    log("train matrix", c)
rng = np.random.default_rng(2)
tc_items = [(k, int(c)) for k in trkeys for c in rng.choice(GRID, 4, replace=False)]
X["tc"], Y["tc"] = build(tc_items), lab_rows(tc_items)
log("tc matrix", X["tc"].shape)


def cols_for(groups):
    keep = []
    for j, n in enumerate(NAMES):
        g = "base"
        if "_el_" in n:
            g = "elixir"
        elif "deck_avg_cost" in n or "deck_cycle4" in n or "deck_spells" in n or "deck_buildings" in n or "deck_wincons" in n or "deck_known" in n:
            g = "deck"
        elif n.startswith("te_"):
            g = "te"
        elif "_px_" in n:
            g = "proxy"
        elif n == "cutoff":
            g = "cutoff"
        if g in groups:
            keep.append(j)
    return np.array(keep)


def train_lgb(Xtr, ytr, Xva, yva, leaves, lr, rounds=6000):
    params = {"objective": "binary", "learning_rate": lr, "num_leaves": leaves, "min_data_in_leaf": 200,
              "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
              "num_threads": 5, "verbose": -1, "seed": 0}
    dtr = lgb.Dataset(Xtr, ytr)
    dva = lgb.Dataset(Xva, yva, reference=dtr)
    return lgb.train(params, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])


def val_ll(bst, Xv, yv):
    p = reconcile(bst.predict(Xv, num_iteration=bst.best_iteration))
    return metrics(yv[0::2], p)


summary = {"n_features_all": len(NAMES), "ablation_60": {}, "per_cutoff": {}, "tc": {}, "deploy": {}}
# ---- ablation at 60 s (lr 0.1 for speed)
ALL = ["base", "elixir", "deck", "te", "proxy"]
sets = {"all": ALL, "base_only": ["base"]}
for g in ALL[1:]:
    sets["minus_" + g] = [x for x in ALL if x != g]
for name, groups in sets.items():
    cc = cols_for(groups)
    bst = train_lgb(X[("train", 60)][:, cc], Y[("train", 60)], X[("val", 60)][:, cc], Y[("val", 60)], 63, 0.1)
    m = val_ll(bst, X[("val", 60)][:, cc], Y[("val", 60)])
    summary["ablation_60"][name] = {"val_log_loss": m["log_loss"], "val_auc": m["auc"], "iters": bst.best_iteration}
    log("ablation", name, round(m["log_loss"], 4), round(m["auc"], 4))
A = summary["ablation_60"]
KEEP = [g for g in ALL[1:] if A["minus_" + g]["val_log_loss"] > A["all"]["val_log_loss"]]
GROUPS = ["base"] + KEEP
summary["kept_groups"] = GROUPS
CC = cols_for(GROUPS)
CCT = cols_for(GROUPS + ["cutoff"])
log("kept", GROUPS)

os.makedirs(FL / "preds", exist_ok=True)


def save_preds(name, c, bst, cols, cfg, vll):
    out = {"cfg": cfg, "val_log_loss": vll, "sets": {}}
    for s in evalsets:
        p = reconcile(bst.predict(X[(s, c)][:, cols], num_iteration=bst.best_iteration))
        out["sets"][s] = {"tags": KEYS[s], "y": Y[(s, c)][0::2], "p": p}
    pickle.dump(out, open(FL / "preds" / (name + "_" + str(c) + SUF + ".pkl"), "wb"))
    if name == "v2tc":
        pickle.dump({"cfg": {"p": 0.5}, "val_log_loss": float(np.log(2)), "sets": {s: {"tags": KEYS[s], "y": Y[(s, c)][0::2], "p": np.full(len(KEYS[s]), 0.5)} for s in evalsets}},
                    open(FL / "preds" / ("prior_" + str(c) + SUF + ".pkl"), "wb"))


# ---- per-cutoff models: leaves chosen at 60 s
best60 = None
for leaves in [63, 127]:
    bst = train_lgb(X[("train", 60)][:, CC], Y[("train", 60)], X[("val", 60)][:, CC], Y[("val", 60)], leaves, 0.05)
    m = val_ll(bst, X[("val", 60)][:, CC], Y[("val", 60)])
    log("per-cutoff 60 leaves", leaves, round(m["log_loss"], 4), bst.best_iteration)
    summary["per_cutoff"]["leaves_search_60_" + str(leaves)] = m["log_loss"]
    if best60 is None or m["log_loss"] < best60[0]:
        best60 = (m["log_loss"], leaves, bst)
LEAVES = best60[1]
for c in HEAD:
    bst = best60[2] if c == 60 else train_lgb(X[("train", c)][:, CC], Y[("train", c)], X[("val", c)][:, CC], Y[("val", c)], LEAVES, 0.05)
    m = val_ll(bst, X[("val", c)][:, CC], Y[("val", c)])
    summary["per_cutoff"][str(c)] = {"val": m, "leaves": LEAVES, "iters": bst.best_iteration}
    save_preds("v2lgbm", c, bst, CC, {"leaves": LEAVES, "iters": bst.best_iteration, "groups": GROUPS}, m["log_loss"])
    log("per-cutoff", c, round(m["log_loss"], 4), round(m["auc"], 4))

# ---- time-conditioned model (early stopping on val rows at all grid cutoffs)
Xv_all = sp.vstack([X[("val", c)] for c in GRID]).tocsr()[:, CCT]
yv_all = np.concatenate([Y[("val", c)] for c in GRID])
tcm = {}
for leaves, lr in [(127, 0.05), (63, 0.1)]:
    bst = train_lgb(X["tc"][:, CCT], Y["tc"], Xv_all, yv_all, leaves, lr, 8000)
    vl = {c: val_ll(bst, X[("val", c)][:, CCT], Y[("val", c)])["log_loss"] for c in GRID}
    s = lzma.compress(bst.model_to_string(num_iteration=bst.best_iteration).encode(), preset=9)
    tcm[(leaves, lr)] = (bst, vl, len(s), s)
    summary["tc"][str(leaves) + "_" + str(lr)] = {"val_log_loss": vl, "iters": bst.best_iteration, "xz_bytes": len(s)}
    log("tc", leaves, lr, bst.best_iteration, {c: round(vl[c], 4) for c in HEAD}, len(s))
best_tc = min(tcm, key=lambda k: np.mean([tcm[k][1][c] for c in HEAD]))
bst, vl, size, blob = tcm[best_tc]
summary["tc"]["chosen"] = str(best_tc)
for c in GRID:
    save_preds("v2tc", c, bst, CCT, {"leaves": best_tc[0], "lr": best_tc[1], "iters": bst.best_iteration, "groups": GROUPS}, vl[c])
# deployable: smallest-val-loss time-conditioned model whose xz model fits under 5 MB
fits = [k for k in tcm if tcm[k][2] < 4.8e6]
dep = min(fits, key=lambda k: np.mean([tcm[k][1][c] for c in HEAD])) if fits else None
if dep is None:
    b2 = train_lgb(X["tc"][:, CCT], Y["tc"], Xv_all, yv_all, 31, 0.1, 1500)
    vl2 = {c: val_ll(b2, X[("val", c)][:, CCT], Y[("val", c)])["log_loss"] for c in GRID}
    s2 = lzma.compress(b2.model_to_string(num_iteration=b2.best_iteration).encode(), preset=9)
    tcm[(31, 0.1)] = (b2, vl2, len(s2), s2)
    dep = (31, 0.1)
    summary["tc"]["31_0.1"] = {"val_log_loss": vl2, "iters": b2.best_iteration, "xz_bytes": len(s2)}
dbst, dvl, dsize, dblob = tcm[dep]
os.makedirs(FL / "deploy", exist_ok=True)
import joblib
names_kept = [NAMES[j] for j in CCT]
joblib.dump({"model_xz": dblob, "feature_names": names_kept, "grid": GRID, "groups": GROUPS, "te": {"vocab": vocab, "cw": te_full.cw, "cg": te_full.cg, "pw": te_full.pw.astype(np.float32), "pg": te_full.pg.astype(np.float32)},
             "val_log_loss": dvl, "cfg": {"leaves": dep[0], "lr": dep[1], "iters": dbst.best_iteration}}, FL / "deploy" / ("win_model" + SUF + ".joblib"), compress=3)
summary["deploy"] = {"cfg": str(dep), "val_log_loss": dvl, "bytes": os.path.getsize(FL / "deploy" / ("win_model" + SUF + ".joblib"))}
if dep != best_tc:
    for c in GRID:
        save_preds("v2tcdeploy", c, dbst, CCT, {"leaves": dep[0], "lr": dep[1], "iters": dbst.best_iteration}, dvl[c])
json.dump(summary, open(CACHE / ("v2_lgb" + SUF + ".json"), "w"), indent=1, default=float)
log("LGB2_DONE")
