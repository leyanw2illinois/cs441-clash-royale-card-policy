"""Paired comparison of two pooled result files (out/A.npz vs out/B.npz) on the decisions they share.
Battle-level bootstrap of the metric difference (A - B).  Usage: compare.py A B [A2 B2 ...]"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(name):
  d = np.load(HERE / "out" / f"{name}.npz", allow_pickle=True)
  return d


def compare(a, b, n_boot=4000, seed=0):
  A, B = load(a), load(b)
  ia = {int(i): k for k, i in enumerate(A["idx"])}
  common = [int(i) for i in B["idx"] if int(i) in ia]
  ka = np.array([ia[i] for i in common]); ib = {int(i): k for k, i in enumerate(B["idx"])}
  kb = np.array([ib[i] for i in common])
  battle = A["battle"][ka]
  ug, inv = np.unique(battle, return_inverse=True)
  rng = np.random.default_rng(seed)
  boot = rng.integers(0, len(ug), (n_boot, len(ug)))
  cnt = np.bincount(inv, minlength=len(ug)).astype(float)
  out = {"n": len(common), "battles": len(ug)}
  for m in ("card_top1", "card_nll", "pos_within1_given_card", "card_and_within1"):
    diff = A[f"m_{m}"][ka] - B[f"m_{m}"][kb]
    bs = np.bincount(inv, diff, len(ug))[boot].sum(1) / cnt[boot].sum(1)
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    out[m] = (round(float(A[f"m_{m}"][ka].mean()), 4), round(float(B[f"m_{m}"][kb].mean()), 4), round(float(diff.mean()), 4),
              round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4), round(float(p), 4))
  return out


if __name__ == "__main__":
  args = sys.argv[1:]
  for a, b in zip(args[::2], args[1::2]):
    r = compare(a, b)
    print(f"{a} vs {b}  (n={r['n']}, battles={r['battles']})   [A, B, A-B, lo, hi, p]")
    for m, v in r.items():
      if isinstance(v, tuple):
        print(f"   {m:26s} {v}")
