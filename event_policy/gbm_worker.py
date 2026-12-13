"""LightGBM card-choice baseline, run in its own process (LightGBM and PyTorch each ship an OpenMP
runtime on macOS; loading both in one process can dead-lock).  in.npz: X, Y8, M8, fold, battle, by_player."""
import sys
import numpy as np
import lightgbm as lgb

d = np.load(sys.argv[1], allow_pickle=True)
X, Y, M, fold, battle = d["X"], d["Y8"], d["M8"], d["fold"], d["battle"]
Xg = np.concatenate([X, M.astype(np.float32)], 1)
P = np.zeros((len(Y), 8))
for k in sorted(set(fold.tolist())):
  tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
  if bool(d["by_player"]):
    tr = tr[~np.isin(battle[tr], np.unique(battle[te]))]
  gbm = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=40, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, verbose=-1, n_jobs=6)
  gbm.fit(Xg[tr], Y[tr])
  z = np.zeros((len(te), 8)); z[:, gbm.classes_] = gbm.predict_proba(Xg[te])
  z = np.where(M[te], z, 0) + 1e-9
  P[te] = z / z.sum(1, keepdims=True)
  print("gbm fold", k, float((P[te].argmax(1) == Y[te]).mean()), flush=True)
np.save(sys.argv[2], P)
