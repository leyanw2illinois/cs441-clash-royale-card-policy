"""[bsd_train.py = bs_train.py with returns standardised per (opponent group, learner deck); runs from bsd_run.py]
Filtered self-imitation for the board-state policy (agent E, 2026-12-07); same recipe as si_train.py.

  python bs_train.py --runs DIR1,... --init bs_r0 --out bs_r1 [--steps 3000 --lr 1e-4 --lr_new 5e-4 --ess_min 0.3]

G = (own tower HP left - enemy tower HP left) / 1000 + 2 x crown difference, standardised per opponent group (trainer,
pool, self:<opponent checkpoint>).  w = min(exp(beta z), 20), beta = largest of --betas with ESS >= ess_min.
Batch = half human cache rows (no board, normal loss; the board path is off for them) + half self-play rows with board
(weighted loss).  Mirror p 0.5 per half (board mirrored too).  5 % of games (seed % 20 == 0) held out.
Saves event_policy/out/OUT.pt (state, vocab, args, bs) and out/bs/OUT_train.json.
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
sys.path.insert(0, str(HERE))
import bs_model as BM      # noqa: E402
from si_train import game_returns   # noqa: E402

KEYS = sorted(B.T_KEYS)
BINT = ("u_row", "u_kind", "u_side")


def to_batch(A, idx, dev, board):
  b = {}
  for k in KEYS + (list(BM.BOARD_KEYS) if board else []):
    if k not in A:
      continue
    x = torch.as_tensor(A[k][idx]).to(dev, non_blocking=True)
    b[k] = x.long() if (k in B.INT or k in BINT) else (x if k == "hog" else x.float())
  b["h_var"] = torch.zeros_like(b["h_var"])
  b["hand_var"] = torch.zeros_like(b["hand_var"])
  return b


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--runs", required=True)
  p.add_argument("--init", required=True)
  p.add_argument("--out", required=True)
  p.add_argument("--human", default=str(EP / "cache" / "hf.npz"))
  p.add_argument("--crown_bonus", type=float, default=2.0)
  p.add_argument("--betas", default="3,2,1.5,1,0.75,0.5,0.25")
  p.add_argument("--ess_min", type=float, default=0.3)
  p.add_argument("--clip", type=float, default=20.0)
  p.add_argument("--steps", type=int, default=3000)
  p.add_argument("--lr", type=float, default=1e-4)
  p.add_argument("--lr_new", type=float, default=5e-4)
  p.add_argument("--batch", type=int, default=1024)
  p.add_argument("--eval_every", type=int, default=500)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--device", default="cuda")
  a = p.parse_args()
  dev = torch.device(a.device)
  torch.manual_seed(a.seed)
  rs = np.random.default_rng(a.seed)
  out_pt = EP / "out" / (a.out + ".pt")
  if out_pt.exists():
    sys.exit("refusing to overwrite " + str(out_pt))

  runs = []
  for d in a.runs.split(","):
    d = Path(d)
    opp = d.name.rsplit("__", 1)[1]
    info = json.loads((d / "bsd_run.json").read_text())
    if opp in ("self", "vs"):
      opp = "self:" + Path(info["card1"]).stem
    used = json.loads((d / "bsd_decks_used.json").read_text())
    runs.append((d, opp, used, game_returns(d, a.crown_bonus), dict(np.load(d / "bs_decisions.npz"))))
  keyG = {}
  for d, opp, used, R, D in runs:
    for s, (G, g) in R.items():
      keyG.setdefault(opp + "|deck" + str(used[str(s)][0]), []).append(G)
  musd = {k: (float(np.mean(v)), float(np.std(v) + 1e-9)) for k, v in keyG.items()}
  stats = {k: {"games": len(v), "mean_G": round(musd[k][0], 3), "sd_G": round(musd[k][1], 3)} for k, v in sorted(keyG.items())}
  parts, zs = [], []
  for d, opp, used, R, D in runs:
    keep = np.array([s in R for s in D["seed"]], bool)
    z = np.array([(R[s][0] - musd[opp + "|deck" + str(used[str(s)][0])][0]) / musd[opp + "|deck" + str(used[str(s)][0])][1]
                  if s in R else 0.0 for s in D["seed"]], np.float32)
    parts.append({k: D[k][keep] for k in D})
    zs.append(z[keep])
  S = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
  z = np.concatenate(zs)
  ho = (S["seed"] % 20) == 0
  tr_i, ho_i = np.where(~ho)[0], np.where(ho)[0]
  beta = ess = w = None
  for bt in [float(x) for x in a.betas.split(",")]:
    ww = np.minimum(np.exp(bt * z), a.clip)
    e = float(ww[tr_i].sum() ** 2 / (len(tr_i) * (ww[tr_i] ** 2).sum()))
    if e >= a.ess_min:
      beta, ess, w = bt, e, ww
      break
  if beta is None:
    sys.exit("no beta reaches ess_min")
  print("selfplay rows", len(z), "train", len(tr_i), "held-out", len(ho_i), "beta", beta, "ess", round(ess, 3), "stats",
        stats, flush=True)

  Hn = np.load(a.human, allow_pickle=False)
  HA = {k: Hn[k] for k in KEYS}
  bh = Hn["battle_hash"]
  h_tr = np.where(bh % 50 != 0)[0]
  h_va = np.where((bh % 50 == 0) & HA["hog"].astype(bool))[0]
  print("human rows", len(bh), "train", len(h_tr), "val-hog", len(h_va), flush=True)

  ck = torch.load(EP / "out" / (a.init + ".pt"), map_location="cpu", weights_only=False)
  assert "bs" in ck, "init must be a BS checkpoint (bs_init.py)"
  margs = Namespace(**ck["args"])
  model = BM.build(ck, None, dev)
  newp = set(id(q) for q in model.new_params())
  opt = torch.optim.AdamW([{"params": [q for q in model.parameters() if id(q) not in newp], "lr": a.lr},
                           {"params": model.new_params(), "lr": a.lr_new}], weight_decay=margs.wd)
  sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr_new], total_steps=a.steps, pct_start=0.05)
  wt = torch.as_tensor(w, dtype=torch.float32)
  nh = a.batch // 2

  @torch.no_grad()
  def evaluate():
    model.eval()
    res = {}
    for nm, A, idx, ww, board in (("si_heldout", S, ho_i, wt, True), ("si_train_sub", S, tr_i[:20000], wt, True),
                                  ("human_val", HA, h_va, None, False)):
      tot_w = tot_u = sw = 0.0
      n = 0
      for j in range(0, len(idx), 2048):
        ii = idx[j:j + 2048]
        b = to_batch(A, ii, dev, board)
        tot_u += float(B.loss_fn(model, b, margs, dev)) * len(ii)
        if ww is not None:
          wb = ww[ii].to(dev)
          tot_w += float(B.loss_fn(model, b, margs, dev, w=wb)) * float(wb.sum())
          sw += float(wb.sum())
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
    hb, sb = to_batch(HA, hi, dev, False), to_batch(S, si, dev, True)
    if torch.rand(()) < 0.5:
      hb = T.mirror(hb)
    if torch.rand(()) < 0.5:
      sb = BM.bs_mirror(T.mirror(sb))
    loss = B.loss_fn(model, hb, margs, dev) + B.loss_fn(model, sb, margs, dev, w=wt[si].to(dev))
    if not torch.isfinite(loss):
      sys.exit("non-finite loss")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    if step % a.eval_every == 0 or step == a.steps:
      curve.append({"step": step, "loss": round(float(loss.detach()), 4), **evaluate(), "s": round(time.time() - t0)})
      print(curve[-1], flush=True)
  args = dict(ck["args"])
  args.update({"name": a.out, "bs_init": a.init, "si_runs": a.runs, "si_beta": beta, "si_ess": ess, "si_steps": a.steps,
               "si_lr": a.lr, "si_lr_new": a.lr_new, "si_crown_bonus": a.crown_bonus, "si_clip": a.clip})
  torch.save({"state": model.state_dict(), "vocab": ck["vocab"], "args": args, "bs": model.bs_cfg}, out_pt)
  mem = torch.cuda.max_memory_reserved() / 2**20 if torch.cuda.is_available() else 0
  rep = {"out": str(out_pt), "beta": beta, "ess": ess, "stats": stats, "rows": int(len(z)), "train_rows": int(len(tr_i)),
         "heldout_rows": int(len(ho_i)), "curve": curve, "cuda_max_reserved_mib": round(mem), "args": vars(a)}
  (HERE / "out" / "bsd" / (a.out + "_train.json")).write_text(json.dumps(rep))
  print("saved", out_pt, "cuda max reserved MiB", round(mem), flush=True)


if __name__ == "__main__":
  main()
