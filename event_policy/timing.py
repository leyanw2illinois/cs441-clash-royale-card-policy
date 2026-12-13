"""WHEN to play: per-step hazard model ("will the expert play a card within the next STEP seconds?").

Every Hog 2.6 side is sampled on a regular time grid (default 0.5 s) from the moment the hand is known
(after the 4th own play) to the last event.  Input = exactly what data.py gives the card model (history
up to that instant, hand, next card, elixir estimates); label = 1 if an own play happens in (t, t+STEP].
Unlike KataCR's "delay <= 20 frames" target, every instant is a training example, so "wait" is learnt
explicitly and the model is re-queried at every step instead of committing to a delay.

Models: (a) elixir-only logistic baseline, (b) logistic regression on hand-crafted features,
(c) the event transformer with a binary head.  Metrics: ROC-AUC, average precision, log-loss, each with a
battle-level bootstrap CI.  Usage: timing.py --name NAME [--folds 5] [--fold-list 0] [--epochs 6]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import HOG26, Vocab, build_decisions, cost_of, elixir_rate, fold_of, load_battles, side_view, tensorize, K_HIST
from model import EventPolicy

HERE = Path(__file__).resolve().parent


def grid_samples(view, step=0.5, k_hist=K_HIST):
  deck = view["deck"]
  ev = view["events"]
  out = []
  el = [5.0, 5.0]
  t_prev = 0.0
  own_plays, hist = [], []
  last_t = [0.0, 0.0]
  own_times = [e[0] for e in ev if e[1] == 0]
  if len(own_times) < 6:
    return out
  i = 0
  t = None
  t_end = ev[-1][0]

  def advance(to):
    nonlocal t_prev
    for k in (0, 1):
      el[k] = min(10.0, el[k] + (to - t_prev) * elixir_rate(to))
    t_prev = to

  ot = np.array(own_times)
  while True:
    if t is None:
      if len(own_plays) >= 4:
        t = hist[-1][0] + step * 0.5
      else:
        if i >= len(ev):
          break
        e = ev[i]; i += 1
        advance(e[0]); el[e[1]] = max(0.0, el[e[1]] - cost_of(e[2])); last_t[e[1]] = e[0]; hist.append(e)
        if e[1] == 0:
          own_plays.append(e[2] if e[2] in deck else None)
        continue
    if t > t_end:
      break
    while i < len(ev) and ev[i][0] <= t:
      e = ev[i]; i += 1
      advance(e[0]); el[e[1]] = max(0.0, el[e[1]] - cost_of(e[2])); last_t[e[1]] = e[0]; hist.append(e)
      if e[1] == 0:
        own_plays.append(e[2] if e[2] in deck else None)
    advance(t)
    recent = own_plays[-4:]
    if None not in recent and len(set(recent)) == 4:
      hand = [c for c in deck if c not in recent]
      play = bool(((ot > t) & (ot <= t + step)).any())
      out.append({"battle": view["battle"], "side": view["side"], "player": view["player"], "is_hog26": True,
                  "t": t, "e_own": el[0], "e_opp": el[1], "dt_own": t - last_t[0], "dt_opp": t - last_t[1],
                  "hand": hand, "hand_var": [deck[c] for c in hand], "next": recent[0], "label": 0, "card": hand[0],
                  "cell": (0, 0), "hist": hist[-k_hist:], "n_own": len(own_plays),
                  "n_opp": sum(1 for h in hist if h[1] == 1), "play": play})
    t += step
  return out


def auc(y, s):
  order = np.argsort(s, kind="mergesort")
  r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
  # average ranks for ties
  _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
  r = (np.bincount(inv, r) / cnt)[inv]
  n1 = y.sum(); n0 = len(y) - n1
  return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def avg_precision(y, s):
  o = np.argsort(-s, kind="mergesort")
  y = y[o]
  tp = np.cumsum(y)
  return float((tp / np.arange(1, len(y) + 1))[y == 1].mean())


def summarize(y, P, battle, n_boot=300, seed=0):
  rng = np.random.default_rng(seed)
  ug, inv = np.unique(battle, return_inverse=True)
  idx_by = [np.where(inv == g)[0] for g in range(len(ug))]
  res = {"n": int(len(y)), "positives": round(float(y.mean()), 4)}
  boots = [np.concatenate([idx_by[g] for g in rng.integers(0, len(ug), len(ug))]) for _ in range(n_boot)]
  for name, p in P.items():
    p = np.clip(p, 1e-6, 1 - 1e-6)
    f = {"auc": lambda yy, pp: auc(yy, pp), "ap": avg_precision,
         "logloss": lambda yy, pp: float(-(yy * np.log(pp) + (1 - yy) * np.log(1 - pp)).mean())}
    res[name] = {}
    for m, fn in f.items():
      bs = [fn(y[b], p[b]) for b in boots]
      res[name][m] = {"mean": round(fn(y, p), 4), "lo": round(float(np.percentile(bs, 2.5)), 4),
                      "hi": round(float(np.percentile(bs, 97.5)), 4)}
  return res


def hand_features(D):
  X = []
  for d in D:
    in_hand = [1.0 if c in d["hand"] else 0.0 for c in HOG26]
    aff = [1.0 if (c in d["hand"] and d["e_own"] >= cost_of(c)) else 0.0 for c in HOG26]
    opp = [h for h in d["hist"] if h[1] == 1]
    age = d["t"] - opp[-1][0] if opp else 60.0
    oy = opp[-1][5] / 31.0 if opp else 0.0
    oc = cost_of(opp[-1][2]) / 10.0 if opp else 0.0
    e = d["e_own"]
    X.append(in_hand + aff + [e / 10, e >= 9.5, e >= 8, (e / 10) ** 2, d["e_opp"] / 10, min(d["dt_own"], 20) / 20,
                              min(age, 20) / 20, age < 2, age < 4, oy, oc, d["t"] / 300, d["t"] >= 120, d["t"] >= 240, 1.0])
  return np.asarray(X, np.float32)


def fit_logreg(X, y, epochs=400):
  X, y = torch.as_tensor(X), torch.as_tensor(y, dtype=torch.float32)
  lin = torch.nn.Linear(X.shape[1], 1)
  opt = torch.optim.Adam(lin.parameters(), lr=0.05)
  for _ in range(epochs):
    loss = F.binary_cross_entropy_with_logits(lin(X).squeeze(-1), y) + 1e-4 * (lin.weight ** 2).sum()
    opt.zero_grad(); loss.backward(); opt.step()
  return lin


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--name", required=True)
  p.add_argument("--folds", type=int, default=5)
  p.add_argument("--fold-list", default="")
  p.add_argument("--step", type=float, default=0.5)
  p.add_argument("--epochs", type=int, default=6)
  p.add_argument("--batch", type=int, default=256)
  p.add_argument("--lr", type=float, default=1e-3)
  p.add_argument("--no-opp", action="store_true")
  p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
  args = p.parse_args()
  dev = torch.device(args.device)
  t0 = time.time()
  B = load_battles()
  vocab = Vocab(build_decisions(B))
  D = []
  for b in B.values():
    for side in ("team", "opponent"):
      v = side_view(b, side)
      if v is not None and v["is_hog26"]:
        D += grid_samples(v, args.step)
  A = tensorize(D, vocab)
  A = {k: (v.astype(np.int16) if v.dtype == np.int64 else v) for k, v in A.items()}
  y = np.array([d["play"] for d in D], np.float32)
  battle = np.array([d["battle"] for d in D])
  fold = fold_of(D, args.folds, "battle")
  X = hand_features(D)
  print(f"samples {len(D)} positives {y.mean():.3f} ({time.time() - t0:.0f}s)", flush=True)
  folds = [int(v) for v in args.fold_list.split(",")] if args.fold_list else list(range(args.folds))
  P = {k: np.zeros(len(D), np.float32) for k in ("elixir_only", "logreg", "transformer")}
  done = np.zeros(len(D), bool)
  cost = [0, 3] + [cost_of(c) for c in vocab.cards[2:]]
  for k in folds:
    tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
    lin = fit_logreg(X[tr][:, 16:20], y[tr])
    P["elixir_only"][te] = torch.sigmoid(lin(torch.as_tensor(X[te][:, 16:20])).squeeze(-1)).detach().numpy()
    lin = fit_logreg(X[tr], y[tr])
    P["logreg"][te] = torch.sigmoid(lin(torch.as_tensor(X[te])).squeeze(-1)).detach().numpy()
    torch.manual_seed(k)
    model = EventPolicy(len(vocab), cost, use_opp=not args.no_opp).to(dev)
    head = torch.nn.Sequential(torch.nn.Linear(model.d, model.d), torch.nn.GELU(), torch.nn.Linear(model.d, 1)).to(dev)
    params = list(model.parameters()) + list(head.parameters())
    T = {kk: torch.as_tensor(v[tr]) for kk, v in A.items()}            # stays on the CPU (int16); batches go to the device
    yt = torch.as_tensor(y[tr])
    steps_per = len(tr) // args.batch
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps_per * args.epochs, pct_start=0.1)
    for ep in range(args.epochs):
      model.train()
      perm = torch.randperm(len(tr))
      for s in range(steps_per):
        idx = perm[s * args.batch:(s + 1) * args.batch]
        b = {kk: (v[idx].long() if v.dtype == torch.int16 else v[idx]).to(dev) for kk, v in T.items()}
        if torch.rand(()) < 0.5:
          hx = b["h_x"]; b["h_x"] = torch.where(hx > 0, 19 - hx, hx)
        g, _ = model.encode(b)
        loss = F.binary_cross_entropy_with_logits(head(g).squeeze(-1), yt[idx].to(dev))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
      if dev.type == "mps":
        torch.mps.empty_cache()
    model.eval()
    with torch.no_grad():
      for s in range(0, len(te), 2048):
        ii = te[s:s + 2048]
        b = {kk: torch.as_tensor(v[ii].astype(np.int64) if v.dtype == np.int16 else v[ii]).to(dev) for kk, v in A.items()}
        P["transformer"][ii] = torch.sigmoid(head(model.encode(b)[0]).squeeze(-1)).cpu().numpy()
    done[te] = True
    print(f"fold {k}: auc elixir {auc(y[te], P['elixir_only'][te]):.4f} logreg {auc(y[te], P['logreg'][te]):.4f} "
          f"transformer {auc(y[te], P['transformer'][te]):.4f} ({time.time() - t0:.0f}s)", flush=True)
  res = summarize(y[done], {k: v[done] for k, v in P.items()}, battle[done])
  res["args"] = vars(args)
  (HERE / "out" / f"{args.name}.json").write_text(json.dumps(res, indent=1))
  np.savez_compressed(HERE / "out" / f"{args.name}.npz", y=y[done], battle=battle[done], **{k: v[done] for k, v in P.items()})
  print(json.dumps({k: ({m: x["mean"] for m, x in v.items()} if isinstance(v, dict) and "auc" in v else v) for k, v in res.items() if k != "args"}))


if __name__ == "__main__":
  main()
