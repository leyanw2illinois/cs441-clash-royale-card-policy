"""Paired comparison of two timing result files (out/A.npz vs out/B.npz) on the samples they share.
Battle-level bootstrap of the metric difference A - B (AUC, average precision, log-loss), for all samples and for
the response window (opponent played within the last 4 s).  Usage: compare_t.py A B [A2 B2 ...] [--boot 400]"""
import sys
from pathlib import Path

import numpy as np

from train_t import METRICS, RESP

HERE = Path(__file__).resolve().parent


def compare(a, b, n_boot=400, seed=0):
  A, B = np.load(HERE / "out" / f"{a}.npz"), np.load(HERE / "out" / f"{b}.npz")
  common, ka, kb = np.intersect1d(A["idx"], B["idx"], return_indices=True)
  y, pa, pb, battle, dt = A["y"][ka], A["p"][ka], B["p"][kb], A["battle"][ka], A["dt_opp"][ka]
  assert (y == B["y"][kb]).all()
  ug, inv = np.unique(battle, return_inverse=True)
  by = [np.where(inv == g)[0] for g in range(len(ug))]
  rng = np.random.default_rng(seed)
  boots = [np.concatenate([by[g] for g in rng.integers(0, len(ug), len(ug))]) for _ in range(n_boot)]
  out = {"n": int(len(common)), "battles": int(len(ug))}
  for sn, m in (("all", np.ones(len(y), bool)), ("resp", dt <= RESP)):
    for mn, fn in METRICS.items():
      va, vb = fn(y[m], pa[m]), fn(y[m], pb[m])
      bs = np.array([fn(y[i][m[i]], pa[i][m[i]]) - fn(y[i][m[i]], pb[i][m[i]]) for i in boots])
      p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
      out[f"{sn}_{mn}"] = (round(va, 4), round(vb, 4), round(va - vb, 4), round(float(np.percentile(bs, 2.5)), 4),
                           round(float(np.percentile(bs, 97.5)), 4), round(float(max(p, 1.0 / n_boot)), 4))
  return out


if __name__ == "__main__":
  args = sys.argv[1:]
  n_boot = 400
  if "--boot" in args:
    i = args.index("--boot"); n_boot = int(args[i + 1]); args = args[:i] + args[i + 2:]
  for a, b in zip(args[::2], args[1::2]):
    r = compare(a, b, n_boot)
    print(f"{a} vs {b}  (n {r['n']}, battles {r['battles']})   [A, B, A-B, lo, hi, p]")
    for m, v in r.items():
      if isinstance(v, tuple):
        print(f"   {m:14s} {v}")
