"""Baselines on exactly the same folds / decisions / metrics as train.py.

card choice : uniform, prior (most frequent card in hand), linear softmax on
              hand-crafted features (the old "ceiling" model), gradient-boosted
              trees on the same features (if lightgbm is importable)
placement   : per-card histogram (mirror-symmetrised), and per-(card, situation)
              histogram with back-off, both decoded like the neural model.
Usage: baselines.py [--by battle|player]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from data import HOG26, Vocab, build_decisions, fold_of, load_battles, tensorize
from train import summarize, window_decode, W, H

HERE = Path(__file__).resolve().parent
DI = {c: i for i, c in enumerate(HOG26)}


def lane(x):
  return 0 if x <= 7 else (2 if x >= 10 else 1)


def depth(y):
  return 0 if y <= 13 else (1 if y <= 18 else 2)


def situation(d):
  opp = [h for h in d["hist"] if h[1] == 1]
  if opp and d["t"] - opp[-1][0] <= 6.0:
    t0, _, c, _, x, y = opp[-1]
    return f"react:{c}:{lane(x)}:{depth(y)}"
  return f"free:e{min(int(d['e_own'] // 3), 3)}"


def featurize(d, V):
  nv = len(V) + 1
  oh = lambda i, n: [1.0 if k == i else 0.0 for k in range(n)]
  f = oh(min(int(round(d["e_own"])), 10), 11) + [d["e_own"] / 10]
  f += oh(min(int(round(d["e_opp"])), 10), 11) + [d["e_opp"] / 10]
  t = d["t"]
  f += oh(0 if t < 60 else 1 if t < 120 else 2 if t < 180 else 3, 4)
  f += oh(min(int(d["dt_own"] // 2), 5), 6)
  own = [h for h in d["hist"] if h[1] == 0]
  opp = [h for h in d["hist"] if h[1] == 1]
  f += oh(DI.get(own[-1][2], 0) if own else 0, 8)
  f += oh(DI[d["next"]], 8)
  for k in (1, 2):
    if len(opp) >= k:
      t0, _, c, _, x, y = opp[-k]
      f += oh(V.get(c, len(V)), nv) + oh(lane(x), 3) + oh(depth(y), 3) + oh(min(int((t - t0) // 2), 5), 6)
    else:
      f += [0.0] * (nv + 12)
  seen = [0.0] * nv
  for h in opp:
    seen[V.get(h[2], len(V))] = 1.0
  return np.asarray(f + seen, np.float32)


def softmax_fit(X, Y, M, epochs=300, l2=1e-3):
  X, Y, M = torch.as_tensor(X), torch.as_tensor(Y), torch.as_tensor(M)
  lin = torch.nn.Linear(X.shape[1], 8)
  torch.nn.init.zeros_(lin.weight)
  opt = torch.optim.Adam(lin.parameters(), lr=0.05)
  for _ in range(epochs):
    z = lin(X).masked_fill(~M, -1e9)
    loss = torch.nn.functional.cross_entropy(z, Y) + l2 * (lin.weight ** 2).sum()
    opt.zero_grad(); loss.backward(); opt.step()
  return lin


def hist_logp(cells, smooth=0.05):
  g = np.full((H, W), smooth / (H * W))
  for (x, y) in cells:
    g[y, x] += 1
    g[y, W - 1 - x] += 1                       # left-right symmetry
  g /= g.sum()
  return np.log(g).reshape(-1)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--by", default="battle")
  p.add_argument("--folds", type=int, default=5)
  p.add_argument("--gbm", action="store_true")
  args = p.parse_args()
  D_all = build_decisions(load_battles())
  vocab = Vocab(D_all)
  A_all = tensorize(D_all, vocab)
  fold_all = fold_of(D_all, args.folds, args.by)
  keep = np.where(A_all["hog"])[0]
  D = [D_all[i] for i in keep]
  fold = fold_all[keep]
  A = {k: v[keep] for k, v in A_all.items()}
  battle = np.array([d["battle"] for d in D])
  n = len(D)
  cnt = Counter(c for d in D for h in d["hist"] if h[1] == 1 for c in [h[2]])
  V = {c: i for i, (c, m) in enumerate(cnt.most_common()) if m >= 40}
  X = np.stack([featurize(d, V) for d in D])
  Y8 = np.array([DI[d["card"]] for d in D])
  M8 = np.array([[c in d["hand"] for c in HOG26] for d in D])
  hand8 = np.array([[DI[c] for c in d["hand"]] for d in D])          # (n, 4) -> index in the 8-card deck
  sit = [situation(d) for d in D]
  rng = np.random.default_rng(0)
  P = {name: np.zeros((n, 4)) for name in ("uniform", "prior", "linear")}
  if args.gbm:                                 # separate process: see gbm_worker.py
    import subprocess, sys, tempfile
    with tempfile.TemporaryDirectory() as tmp:
      np.savez(f"{tmp}/in.npz", X=X, Y8=Y8, M8=M8, fold=fold, battle=battle, by_player=args.by == "player")
      subprocess.run([sys.executable, str(HERE / "gbm_worker.py"), f"{tmp}/in.npz", f"{tmp}/out.npy"], check=True)
      P["gbm"] = np.take_along_axis(np.load(f"{tmp}/out.npy"), hand8, 1)
  LP = {name: np.zeros((n, 4, H * W), np.float32) for name in ("card_hist", "card_situation_hist")}
  for k in range(args.folds):
    tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
    if args.by == "player":
      tr = tr[~np.isin(battle[tr], np.unique(battle[te]))]
    P["uniform"][te] = rng.dirichlet(np.ones(4) * 50, len(te))        # ~uniform with random tie-breaking
    prior = np.bincount(Y8[tr], minlength=8) / len(tr)
    P["prior"][te] = prior[hand8[te]] / prior[hand8[te]].sum(1, keepdims=True)
    lin = softmax_fit(X[tr], Y8[tr], M8[tr])
    with torch.no_grad():
      z = lin(torch.as_tensor(X[te])).masked_fill(~torch.as_tensor(M8[te]), -1e9).softmax(-1).numpy()
    P["linear"][te] = np.take_along_axis(z, hand8[te], 1)
    by_card, by_sit = defaultdict(list), defaultdict(list)
    for i in tr:
      by_card[D[i]["card"]].append(D[i]["cell"])
      by_sit[(D[i]["card"], sit[i])].append(D[i]["cell"])
    card_lp = {c: hist_logp(v) for c, v in by_card.items()}
    sit_lp = {key: hist_logp(v) for key, v in by_sit.items() if len(v) >= 20}
    for i in te:
      for j, c in enumerate(D[i]["hand"]):
        LP["card_hist"][i, j] = card_lp[c]
        LP["card_situation_hist"][i, j] = sit_lp.get((c, sit[i]), card_lp[c])
    print("fold", k, "done", flush=True)
  out = HERE / "out"
  out.mkdir(exist_ok=True)
  rep = {}
  idx = np.arange(n)
  ar = np.arange(n)
  pos_names = list(LP)
  for cname, pc in P.items():
    for pname in pos_names:
      lp = torch.as_tensor(LP[pname])
      lp_tf = lp[ar, A["label"]]
      lp_pr = lp[ar, pc.argmax(1)]
      R = {"p_card": pc, "pos_tf_arg": lp_tf.argmax(1).numpy(), "pos_tf_win": window_decode(lp_tf).numpy(),
           "pos_pred_win": window_decode(lp_pr).numpy(),
           "pos_tf_nll": -lp_tf[ar, torch.as_tensor(A["y"] * W + A["x"])].numpy()}
      res, per = summarize(R, A, idx, battle)
      name = f"base_{cname}__{pname}" + ("" if args.by == "battle" else "_byplayer")
      rep[name] = res
      np.savez_compressed(out / f"{name}.npz", idx=keep, battle=battle, **R, **{f"m_{k}": v for k, v in per.items()})
  (out / ("baselines.json" if args.by == "battle" else "baselines_byplayer.json")).write_text(json.dumps(rep, indent=1))
  for name, res in rep.items():
    print(name, {k: v["mean"] for k, v in res.items() if isinstance(v, dict)})


if __name__ == "__main__":
  main()
