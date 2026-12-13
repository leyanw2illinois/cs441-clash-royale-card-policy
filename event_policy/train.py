"""Train / cross-validate the event-sequence policy and its baselines.

Usage:  train.py --name NAME [--folds 5] [--by battle|player] [--train-decks all|hog] [ablation flags]

For every fold the model is trained on the other folds and evaluated on the
held-out fold's Hog 2.6 decisions.  Per-decision outputs of all folds are
pooled into out/NAME.npz (so every decision is predicted by a model that never
saw its battle / player) and summarised in out/NAME.json.
"""
from __future__ import annotations

import argparse
import json
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import HOG26, SPELLS, K_HIST, Vocab, build_decisions, cost_of, fold_of, load_battles, tensorize
from model import EventPolicy, W, H

HERE = Path(__file__).resolve().parent


def gaussian_targets(x, y, sigma, device):
  """Soft placement targets: (n, H*W) Gaussian around the expert cell."""
  yy = torch.arange(H, device=device).view(1, H, 1).float()
  xx = torch.arange(W, device=device).view(1, 1, W).float()
  d2 = (yy - y.view(-1, 1, 1).float()) ** 2 + (xx - x.view(-1, 1, 1).float()) ** 2
  if sigma <= 0:
    t = (d2 == 0).float()
  else:
    t = torch.exp(-d2 / (2 * sigma ** 2))
  t = t.view(len(x), -1)
  return t / t.sum(1, keepdim=True)


def window_decode(logp):
  """Cell maximising the probability mass of its 3x3 neighbourhood (Bayes rule for the within-1 metric)."""
  p = logp.exp().view(-1, 1, H, W)
  s = F.avg_pool2d(p, 3, 1, 1, count_include_pad=True) + 1e-6 * p
  return s.view(len(logp), -1).argmax(1)


def to_dev(A, idx, dev):
  return {k: torch.as_tensor(v[idx]).to(dev) for k, v in A.items()}


def mirror(b):
  b = dict(b)
  hx = b["h_x"]
  b["h_x"] = torch.where(hx > 0, W + 1 - hx, hx)
  b["x"] = W - 1 - b["x"]
  return b


def run_fold(A, tr, te, vocab, args, dev, seed):
  torch.manual_seed(seed)
  np.random.seed(seed)
  cost = [0, 3] + [cost_of(c) for c in vocab.cards[2:]]
  model = EventPolicy(len(vocab), cost, d=args.d, layers=args.layers, heads=4, drop=args.drop,
                      use_opp=not args.no_opp, use_pos=not args.no_pos, use_hist=not args.no_hist,
                      pos_mode=args.pos_mode).to(dev)
  T = to_dev(A, tr, dev)
  n = len(tr)
  steps_per = max(1, n // args.batch)
  total = steps_per * args.epochs
  opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
  sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total, pct_start=0.1)
  w_hog = torch.where(T["hog"], torch.tensor(1.0, device=dev), torch.tensor(args.other_weight, device=dev))
  for ep in range(args.epochs):
    model.train()
    perm = torch.randperm(n, device=dev)
    for s in range(steps_per):
      idx = perm[s * args.batch:(s + 1) * args.batch]
      b = {k: v[idx] for k, v in T.items()}
      if not args.no_mirror and torch.rand(()) < 0.5:
        b = mirror(b)
      logits, logp = model(b)
      l_card = F.cross_entropy(logits, b["label"], reduction="none", label_smoothing=args.ls)
      tgt = gaussian_targets(b["x"], b["y"], args.sigma, dev)
      l_pos = -(tgt * logp).sum(1)
      loss = ((l_card + args.pos_weight * l_pos) * w_hog[idx]).sum() / w_hog[idx].sum()
      opt.zero_grad(set_to_none=True)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
      opt.step()
      sched.step()
    if dev.type == "mps":
      torch.mps.empty_cache()
    if args.verbose and (ep + 1) % 5 == 0:
      print(f"  epoch {ep + 1} loss {float(loss):.3f}", flush=True)
  # ---- evaluate on the held-out fold
  model.eval()
  out = {k: [] for k in ("p_card", "pos_tf_arg", "pos_tf_win", "pos_pred_win", "pos_tf_nll")}
  with torch.no_grad():
    for s in range(0, len(te), 1024):
      b = to_dev(A, te[s:s + 1024], dev)
      logits, lp_all = model.all_placements(b)
      if args.tta:
        bm = mirror(b)
        lg2, lp2 = model.all_placements(bm)
        lp2 = lp2.view(-1, 4, H, W).flip(-1).reshape(-1, 4, H * W)
        logits = (logits + lg2) / 2
        lp_all = torch.logsumexp(torch.stack([lp_all, lp2]), 0) - np.log(2)
      p = logits.softmax(-1)
      ar = torch.arange(len(p), device=dev)
      lp_tf = lp_all[ar, b["label"]]
      lp_pr = lp_all[ar, p.argmax(1)]
      out["p_card"].append(p.cpu().numpy())
      out["pos_tf_arg"].append(lp_tf.argmax(1).cpu().numpy())
      out["pos_tf_win"].append(window_decode(lp_tf).cpu().numpy())
      out["pos_pred_win"].append(window_decode(lp_pr).cpu().numpy())
      out["pos_tf_nll"].append(-lp_tf[ar, b["y"] * W + b["x"]].cpu().numpy())
  return {k: np.concatenate(v) for k, v in out.items()}, model


def within1(cell_idx, x, y):
  py, px = cell_idx // W, cell_idx % W
  return (np.abs(px - x) <= 1) & (np.abs(py - y) <= 1)


def summarize(R, A, idx, groups, n_boot=2000, seed=0):
  """Pooled metrics on decisions ``idx`` with battle-level bootstrap 95% CIs."""
  lab, x, y = A["label"][idx], A["x"][idx], A["y"][idx]
  pc = R["p_card"]
  card_ok = pc.argmax(1) == lab
  m = {
    "card_top1": card_ok.astype(float),
    "card_nll": -np.log(np.maximum(pc[np.arange(len(lab)), lab], 1e-9)),
    "pos_within1_given_card": within1(R["pos_tf_win"], x, y).astype(float),
    "pos_exact_given_card": (R["pos_tf_arg"] == y * W + x).astype(float),
    "pos_nll_given_card": R["pos_tf_nll"],
    "card_and_within1": (card_ok & within1(R["pos_pred_win"], x, y)).astype(float),
  }
  rng = np.random.default_rng(seed)
  ug, inv = np.unique(groups, return_inverse=True)
  sums = {k: np.bincount(inv, v, len(ug)) for k, v in m.items()}
  cnt = np.bincount(inv, minlength=len(ug)).astype(float)
  res = {"n": int(len(lab)), "n_groups": int(len(ug))}
  boot = rng.integers(0, len(ug), (n_boot, len(ug)))
  for k, v in m.items():
    b = sums[k][boot].sum(1) / cnt[boot].sum(1)
    res[k] = {"mean": round(float(v.mean()), 4), "lo": round(float(np.percentile(b, 2.5)), 4),
              "hi": round(float(np.percentile(b, 97.5)), 4)}
  return res, m


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--name", required=True)
  p.add_argument("--folds", type=int, default=5)
  p.add_argument("--only-fold", type=int, default=-1)
  p.add_argument("--fold-list", default="")
  p.add_argument("--by", default="battle", choices=["battle", "player"])
  p.add_argument("--train-decks", default="all", choices=["all", "hog"])
  p.add_argument("--other-weight", type=float, default=0.5, help="loss weight of non-Hog-2.6 decisions")
  p.add_argument("--epochs", type=int, default=30)
  p.add_argument("--batch", type=int, default=256)
  p.add_argument("--lr", type=float, default=1e-3)
  p.add_argument("--wd", type=float, default=0.05)
  p.add_argument("--d", type=int, default=128)
  p.add_argument("--layers", type=int, default=3)
  p.add_argument("--drop", type=float, default=0.15)
  p.add_argument("--ls", type=float, default=0.05)
  p.add_argument("--sigma", type=float, default=0.7)
  p.add_argument("--pos-weight", type=float, default=1.0)
  p.add_argument("--pos-mode", default="joint", choices=["joint", "indep"])
  p.add_argument("--no-opp", action="store_true")
  p.add_argument("--no-pos", action="store_true")
  p.add_argument("--no-hist", action="store_true")
  p.add_argument("--no-mirror", action="store_true")
  p.add_argument("--tta", action="store_true")
  p.add_argument("--train-frac", type=float, default=1.0, help="learning curve: use this share of training battles")
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--verbose", action="store_true")
  p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
  args = p.parse_args()
  dev = torch.device(args.device)
  t0 = time.time()
  D = build_decisions(load_battles())
  vocab = Vocab(D)
  A = tensorize(D, vocab)
  fold = fold_of(D, args.folds, args.by)
  hog = A["hog"]
  battle = np.array([d["battle"] for d in D])
  frac_key = np.array([(zlib.crc32(("frac" + b).encode()) % 1000) / 1000.0 for b in battle])
  pooled = {}
  test_idx = []
  folds = range(args.folds) if args.only_fold < 0 else [args.only_fold]
  if args.fold_list:
    folds = [int(v) for v in args.fold_list.split(",")]
  for k in folds:
    te = np.where((fold == k) & hog)[0]
    tr_mask = (fold != k) & (frac_key < args.train_frac)
    if args.by == "player":                       # a held-out player's opponents may be in train: drop those battles too
      tr_mask &= ~np.isin(battle, np.unique(battle[fold == k]))
    if args.train_decks == "hog":
      tr_mask &= hog
    tr = np.where(tr_mask)[0]
    R, _ = run_fold(A, tr, te, vocab, args, dev, args.seed + k)
    for key, v in R.items():
      pooled.setdefault(key, []).append(v)
    test_idx.append(te)
    acc = float((R["p_card"].argmax(1) == A["label"][te]).mean())
    print(f"fold {k}: train {len(tr)} test {len(te)} card_top1 {acc:.4f}  ({time.time() - t0:.0f}s)", flush=True)
  idx = np.concatenate(test_idx)
  R = {k: np.concatenate(v) for k, v in pooled.items()}
  res, per = summarize(R, A, idx, battle[idx])
  res["args"] = vars(args)
  res["seconds"] = round(time.time() - t0, 1)
  out = HERE / "out"
  out.mkdir(exist_ok=True)
  (out / f"{args.name}.json").write_text(json.dumps(res, indent=1))
  np.savez_compressed(out / f"{args.name}.npz", idx=idx, battle=battle[idx], **R, **{f"m_{k}": v for k, v in per.items()})
  print(json.dumps({k: (v["mean"] if isinstance(v, dict) and "mean" in v else v) for k, v in res.items() if k != "args"}))


if __name__ == "__main__":
  main()
