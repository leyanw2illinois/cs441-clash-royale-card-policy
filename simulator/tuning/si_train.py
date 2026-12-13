"""Filtered self-imitation fine-tune (agent E, 2026-12-06).

  python si_train.py --runs DIR1,DIR2,... --init pre_v3 --out si_r1 [--steps 3000 --lr 1e-4 --ess_min 0.3]

Return per game G = (own tower HP left - enemy tower HP left) / 1000 + crown_bonus * (crowns for - crowns against),
standardised per opponent type (trainer / pool) over that type's games -> z.  Each logged own play gets
w = min(exp(beta z), clip); beta = the largest value of --betas whose effective sample size (sum w)^2 / (N sum w^2) over
the training rows is >= ess_min.  Batch = half human cache rows (normal loss, train_big.loss_fn), half self-play rows
(weighted loss_fn); mirror augmentation p 0.5 as in fl_train.  5 % of games (seed % 20 == 0) held out.
Saves event_policy/out/OUT.pt in the pre_v3 format (state, vocab, args) and out/si/OUT_train.json.
"""
import argparse
import json
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

EP = Path.home() / "katacr-reproduction" / "event_policy"
sys.path.insert(0, str(EP))
import train as T          # noqa: E402
import train_big as B      # noqa: E402

HERE = Path(__file__).resolve().parent
KEYS = sorted(B.T_KEYS)


def game_returns(run_dir, bonus):
  R = {}
  for line in open(run_dir / "games.jsonl"):
    g = json.loads(line)
    if g.get("fault"):
      continue
    te = g["towers_end"]
    own = te["own_left_hp"] + te["own_right_hp"] + te["own_king_hp"]
    enemy = te["enemy_left_hp"] + te["enemy_right_hp"] + te["enemy_king_hp"]
    R[g["seed"]] = ((own - enemy) / 1000.0 + bonus * (g["crowns_for"] - g["crowns_against"]), g)
  return R


def to_batch(A, idx, dev):
  b = {}
  for k in KEYS:
    x = torch.as_tensor(A[k][idx]).to(dev, non_blocking=True)
    b[k] = x.long() if k in B.INT else (x if k == "hog" else x.float())
  b["h_var"] = torch.zeros_like(b["h_var"])
  b["hand_var"] = torch.zeros_like(b["hand_var"])
  return b


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--runs", required=True)
  p.add_argument("--init", default="pre_v3")
  p.add_argument("--out", required=True)
  p.add_argument("--human", default=str(EP / "cache" / "hf.npz"))
  p.add_argument("--crown_bonus", type=float, default=2.0)
  p.add_argument("--betas", default="3,2,1.5,1,0.75,0.5,0.25")
  p.add_argument("--ess_min", type=float, default=0.3)
  p.add_argument("--clip", type=float, default=20.0)
  p.add_argument("--steps", type=int, default=3000)
  p.add_argument("--lr", type=float, default=1e-4)
  p.add_argument("--batch", type=int, default=1024)
  p.add_argument("--eval_every", type=int, default=250)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--device", default="cuda")
  a = p.parse_args()
  dev = torch.device(a.device)
  torch.manual_seed(a.seed)
  rs = np.random.default_rng(a.seed)
  out_pt = EP / "out" / (a.out + ".pt")
  if out_pt.exists():
    sys.exit("refusing to overwrite " + str(out_pt))

  # ---- self-play rows and returns
  parts, zs, info = [], [], {}
  per_opp = {}
  for d in a.runs.split(","):
    d = Path(d)
    opp = "pool" if d.name.endswith("__pool") else "trainer"
    R = game_returns(d, a.crown_bonus)
    D = dict(np.load(d / "si_decisions.npz"))
    per_opp.setdefault(opp, []).append((d, R, D))
  stats = {}
  for opp, lst in per_opp.items():
    allg = np.array([v[0] for _, R, _ in lst for v in R.values()])
    mu, sd = float(allg.mean()), float(allg.std() + 1e-9)
    stats[opp] = {"games": int(len(allg)), "mean_G": round(mu, 3), "sd_G": round(sd, 3)}
    for d, R, D in lst:
      keep = np.array([s in R for s in D["seed"]], bool)
      z = np.array([(R[s][0] - mu) / sd if s in R else 0.0 for s in D["seed"]], np.float32)
      parts.append({k: D[k][keep] for k in list(D.keys())})
      zs.append(z[keep])
      stats[opp]["rows"] = stats[opp].get("rows", 0) + int(keep.sum())
  S = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
  z = np.concatenate(zs)
  ho = (S["seed"] % 20) == 0
  tr_i, ho_i = np.where(~ho)[0], np.where(ho)[0]
  beta, ess, w = None, None, None
  for bt in [float(x) for x in a.betas.split(",")]:
    ww = np.minimum(np.exp(bt * z), a.clip)
    e = float(ww[tr_i].sum() ** 2 / (len(tr_i) * (ww[tr_i] ** 2).sum()))
    if e >= a.ess_min:
      beta, ess, w = bt, e, ww
      break
  if beta is None:
    sys.exit("no beta reaches ess_min")
  print("selfplay rows", len(z), "train", len(tr_i), "held-out", len(ho_i), "beta", beta, "ess", round(ess, 3),
        "stats", stats, flush=True)

  # ---- human cache (CPU), battle hold-out bh % 50 == 0 as in fl_train
  H = np.load(a.human, allow_pickle=False)
  HA = {k: H[k] for k in KEYS}
  bh = H["battle_hash"]
  h_tr = np.where(bh % 50 != 0)[0]
  h_va = np.where((bh % 50 == 0) & HA["hog"].astype(bool))[0]
  h_va = h_va[rs.permutation(len(h_va))[:20000]]
  print("human rows", len(bh), "train", len(h_tr), "val-hog", len(h_va), flush=True)

  # ---- model
  ck = torch.load(EP / "out" / (a.init + ".pt"), map_location="cpu", weights_only=False)
  margs = Namespace(**ck["args"])
  cards = ck["vocab"]
  model = B.make_model(len(cards), cards, margs, dev)
  model.load_state_dict(ck["state"])
  opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=margs.wd)
  sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
  wt = torch.as_tensor(w, dtype=torch.float32)
  nh = a.batch // 2

  @torch.no_grad()
  def evaluate():
    model.eval()
    res = {}
    for nm, A, idx, ww in (("si_heldout", S, ho_i, wt), ("si_train_sub", S, tr_i[:20000], wt), ("human_val", HA, h_va, None)):
      tot_w, tot_u, sw, n = 0.0, 0.0, 0.0, 0
      for j in range(0, len(idx), 2048):
        ii = idx[j:j + 2048]
        b = to_batch(A, ii, dev)
        if ww is None:
          tot_u += float(B.loss_fn(model, b, margs, dev)) * len(ii)
        else:
          wb = ww[ii].to(dev)
          tot_w += float(B.loss_fn(model, b, margs, dev, w=wb)) * float(wb.sum())
          sw += float(wb.sum())
          tot_u += float(B.loss_fn(model, b, margs, dev)) * len(ii)
        n += len(ii)
      res[nm] = {"loss": round(tot_u / max(n, 1), 4)}
      if ww is not None:
        res[nm]["wloss"] = round(tot_w / max(sw, 1e-9), 4)
    model.train()
    return res

  curve = [{"step": 0, **evaluate()}]
  print(curve[-1], flush=True)
  t0 = time.time()
  model.train()
  for step in range(1, a.steps + 1):
    hi = h_tr[rs.integers(len(h_tr), size=nh)]
    si = tr_i[rs.integers(len(tr_i), size=a.batch - nh)]
    hb, sb = to_batch(HA, hi, dev), to_batch(S, si, dev)
    if torch.rand(()) < 0.5:
      hb = T.mirror(hb)
    if torch.rand(()) < 0.5:
      sb = T.mirror(sb)
    loss = B.loss_fn(model, hb, margs, dev) + B.loss_fn(model, sb, margs, dev, w=wt[si].to(dev))
    if not torch.isfinite(loss):
      sys.exit("non-finite loss")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    if step % a.eval_every == 0 or step == a.steps:
      curve.append({"step": step, "loss": round(float(loss), 4), **evaluate(), "s": round(time.time() - t0)})
      print(curve[-1], flush=True)
  args = dict(ck["args"])
  args.update({"name": a.out, "si_init": a.init, "si_runs": a.runs, "si_beta": beta, "si_ess": ess,
               "si_steps": a.steps, "si_lr": a.lr, "si_crown_bonus": a.crown_bonus, "si_clip": a.clip})
  torch.save({"state": model.state_dict(), "vocab": cards, "args": args}, out_pt)
  mem = torch.cuda.max_memory_reserved() / 2**20
  rep = {"out": str(out_pt), "beta": beta, "ess": ess, "stats": stats, "rows": int(len(z)), "train_rows": int(len(tr_i)),
         "heldout_rows": int(len(ho_i)), "curve": curve, "cuda_max_reserved_mib": round(mem), "args": vars(a)}
  (HERE / "out" / "si" / (a.out + "_train.json")).write_text(json.dumps(rep))
  print("saved", out_pt, "cuda max reserved MiB", round(mem), flush=True)


if __name__ == "__main__":
  main()
