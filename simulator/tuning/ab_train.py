"""Filtered self-imitation for ab_ checkpoints (2026-12-07) = bsd_train.py + the ability head.

  python ab_train.py --runs DIR1,... --init AB.pt --out AB_OUT.pt [--steps 3000 --lr 1e-4 --lr_new 5e-4]
                     [--human_abl out/ab/abl_human_sub.npz]

Returns, standardisation and weights exactly as bsd_train: G = tower-HP differential / 1000 + 2 x crown difference
(seat 0 = learner), z per (opponent group, learner deck), w = min(exp(beta z), 20), beta = largest with ESS >= 30 %
(on card rows).  The same game weight w multiplies
  - the card / placement loss of every logged card play (bs_decisions.npz; human half from hf.npz as before), and
  - the ability loss of every logged look with an open ability slot (ab_looks.npz): BCE of p_W per open slot, target 1
    when the learner tapped that slot within W s after the look (games.jsonl "abl"), i.e. ability decisions are
    reweighted by game outcome exactly like card plays (taps AND non-taps).
Human anchor for the ability head: unweighted BCE on --human_abl rows (ab_pretrain --export), weight --lam_human.
Held out: games with seed % 20 == 0.  Saves AB_OUT.pt and out/ab/<stem>_train.json.
"""
import argparse
import json
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

EP = Path.home() / "katacr-reproduction" / "event_policy"
sys.path.insert(0, str(EP))
import train as T          # noqa: E402
import train_big as B      # noqa: E402
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bs_model as BM      # noqa: E402
import ab_model as AM      # noqa: E402
from si_train import game_returns   # noqa: E402

KEYS = sorted(B.T_KEYS)
LONG = set(B.INT) | {"u_row", "u_kind", "u_side", "h_abl", "i_card", "a_hero"}
XKEYS = list(BM.BOARD_KEYS) + list(AM.INFO_KEYS) + ["h_abl", "a_hero", "a_hf", "a_sf", "a_avail"]


def to_batch(A, idx, dev, extra=True):
  b = {}
  for k in KEYS + (XKEYS if extra else []):
    if k not in A:
      continue
    x = torch.as_tensor(np.asarray(A[k][idx])).to(dev, non_blocking=True)
    b[k] = x.long() if k in LONG else (x.bool() if k in ("hog", "a_avail") else x.float())
  if "h_var" in b:
    b["h_var"] = torch.zeros_like(b["h_var"])
  if "hand_var" in b:
    b["hand_var"] = torch.zeros_like(b["hand_var"])
  return b


def mirror(b):
  """train.mirror for rows that may lack a placement label (ability looks), then the ab_ / board keys."""
  b = dict(b)
  hx = b["h_x"]
  b["h_x"] = torch.where(hx > 0, AM.W + 1 - hx, hx)
  if "x" in b:
    b["x"] = AM.W - 1 - b["x"]
  return AM.ab_mirror(b)


def abl_bce(model, b, y, w=None):
  model.encode(b)
  lo = model.ability_logits(b)
  m = b["a_avail"]
  l = F.binary_cross_entropy_with_logits(lo, y, reduction="none") * m.float()
  per = l.sum(1) / m.float().sum(1).clamp(min=1.0)
  if w is None:
    return per.mean()
  return (per * w).sum() / w.sum().clamp(min=1e-9)


def look_labels(L, R, w_abl):
  """(n, 2) target: the learner (seat 0) tapped slot j within [t_look, t_look + W)."""
  y = np.zeros((len(L["seed"]), 2), np.float32)
  fires = {}
  for s, (G, g) in R.items():
    fires[s] = g.get("abl", [[], []])[0]
  for i, (s, t) in enumerate(zip(L["seed"], L["t_look"])):
    for tf, j, _ in fires.get(int(s), ()):
      if t - 1e-6 <= tf < t + w_abl:
        y[i, int(j)] = 1.0
  return y


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--runs", required=True)
  p.add_argument("--init", required=True)
  p.add_argument("--out", required=True)
  p.add_argument("--human", default=str(EP / "cache" / "hf.npz"))
  p.add_argument("--human_abl", default=str(HERE / "out" / "ab" / "abl_human_sub.npz"))
  p.add_argument("--lam_human", type=float, default=0.5)
  p.add_argument("--lam_abl", type=float, default=1.0)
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
  p.add_argument("--max_human", type=int, default=0, help="smoke: first N human rows only")
  p.add_argument("--device", default="cuda")
  a = p.parse_args()
  dev = torch.device(a.device)
  torch.manual_seed(a.seed)
  rs = np.random.default_rng(a.seed)
  out_pt = Path(a.out)
  if out_pt.exists():
    sys.exit("refusing to overwrite " + str(out_pt))
  ck = torch.load(a.init, map_location="cpu", weights_only=False)
  assert "ab" in ck, "init must be an ab_ checkpoint"
  w_abl = float(ck["ab"].get("w_abl", AM.W_ABL))

  runs = []
  for d in a.runs.split(","):
    d = Path(d)
    opp = d.name.rsplit("__", 1)[1]
    info = json.loads((d / "ab_run.json").read_text())
    if opp in ("self", "vs"):
      opp = "self:" + Path(info["card1"]).stem
    used = json.loads((d / "bsd_decks_used.json").read_text())
    L = dict(np.load(d / "ab_looks.npz")) if (d / "ab_looks.npz").is_file() else None
    runs.append((d, opp, used, game_returns(d, a.crown_bonus), dict(np.load(d / "bs_decisions.npz")), L))
  keyG = {}
  for d, opp, used, R, D, L in runs:
    for s, (G, g) in R.items():
      keyG.setdefault(opp + "|deck" + str(used[str(s)][0]), []).append(G)
  musd = {k: (float(np.mean(v)), float(np.std(v) + 1e-9)) for k, v in keyG.items()}
  stats = {k: {"games": len(v), "mean_G": round(musd[k][0], 3), "sd_G": round(musd[k][1], 3)} for k, v in sorted(keyG.items())}

  def zof(R, used, opp, seeds):
    return np.array([(R[s][0] - musd[opp + "|deck" + str(used[str(s)][0])][0]) / musd[opp + "|deck" + str(used[str(s)][0])][1]
                     if s in R else 0.0 for s in seeds], np.float32)

  parts, zs, lparts, lzs, ly = [], [], [], [], []
  fires_n = games_n = 0
  for d, opp, used, R, D, L in runs:
    keep = np.array([s in R for s in D["seed"]], bool)
    parts.append({k: D[k][keep] for k in D})
    zs.append(zof(R, used, opp, D["seed"])[keep])
    games_n += len(R)
    fires_n += sum(len(g.get("abl", [[]])[0]) for _, g in R.values())
    if L is not None and len(L["seed"]):
      L = {k: v[L["seat"] == 0] for k, v in L.items()}
      kl = np.array([s in R for s in L["seed"]], bool)
      L = {k: v[kl] for k, v in L.items()}
      lparts.append(L)
      lzs.append(zof(R, used, opp, L["seed"]))
      ly.append(look_labels(L, R, w_abl))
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
  have_l = bool(lparts)
  if have_l:
    LA = {k: np.concatenate([q[k] for q in lparts]) for k in set.intersection(*[set(q) for q in lparts])}
    LY = np.concatenate(ly)
    lw = np.minimum(np.exp(beta * np.concatenate(lzs)), a.clip).astype(np.float32)
    lho = (LA["seed"] % 20) == 0
    l_tr, l_ho = np.where(~lho)[0], np.where(lho)[0]
    lstats = {"look_rows": int(len(LY)), "open_slots": int(LA["a_avail"].sum()),
              "pos_rate_open": float(LY[LA["a_avail"].astype(bool)].mean()) if LA["a_avail"].any() else None}
  else:
    lstats = {"look_rows": 0}
  lstats.update({"games": games_n, "learner_fires_per_game": fires_n / max(games_n, 1)})
  print("selfplay rows", len(z), "beta", beta, "ess", round(ess, 3), "looks", lstats, flush=True)

  Hn = np.load(a.human, allow_pickle=False)
  nh_ = len(Hn["battle_hash"]) if not a.max_human else min(a.max_human, len(Hn["battle_hash"]))
  HA = {k: Hn[k][:nh_] for k in KEYS}
  bh = Hn["battle_hash"][:nh_]
  h_tr = np.where(bh % 50 != 0)[0]
  HL = None
  if a.lam_human > 0 and Path(a.human_abl).is_file():
    Q = np.load(a.human_abl)
    HL = {k: Q[k] for k in Q.files}
    HL["h_var"] = np.zeros_like(HL["h_card"])
    HL["hand_var"] = np.zeros_like(HL["hand"])
    HL["label"] = HL["label"].clip(0, 3)
    print("human ability rows", len(HL["a_y"]), flush=True)

  margs = Namespace(**ck["args"])
  model = AM.build(ck, dev)
  newp = set(id(q) for q in model.ab_params())
  opt = torch.optim.AdamW([{"params": [q for q in model.parameters() if id(q) not in newp], "lr": a.lr},
                           {"params": model.ab_params(), "lr": a.lr_new}], weight_decay=margs.wd)
  sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr_new], total_steps=a.steps, pct_start=0.05)
  wt = torch.as_tensor(w, dtype=torch.float32)
  nh = a.batch // 2

  @torch.no_grad()
  def evaluate():
    model.eval()
    res = {}
    for nm, idx in (("si_heldout", ho_i), ("si_train_sub", tr_i[:20000])):
      tw = sw = 0.0
      for j in range(0, len(idx), 2048):
        ii = idx[j:j + 2048]
        wb = wt[ii].to(dev)
        tw += float(B.loss_fn(model, to_batch(S, ii, dev), margs, dev, w=wb)) * float(wb.sum())
        sw += float(wb.sum())
      res[nm] = {"wloss": round(tw / max(sw, 1e-9), 4)}
    if have_l:
      for nm, idx in (("abl_heldout", l_ho), ("abl_train_sub", l_tr[:20000])):
        tw = tu = sw = 0.0
        for j in range(0, len(idx), 2048):
          ii = idx[j:j + 2048]
          b = to_batch(LA, ii, dev)
          yb = torch.as_tensor(LY[ii]).to(dev)
          wb = torch.as_tensor(lw[ii]).to(dev)
          tw += float(abl_bce(model, b, yb, wb)) * float(wb.sum())
          tu += float(abl_bce(model, b, yb)) * len(ii)
          sw += float(wb.sum())
        res[nm] = {"wbce": round(tw / max(sw, 1e-9), 4), "bce": round(tu / max(len(idx), 1), 4)}
    model.train()
    return res

  curve = [{"step": 0, **evaluate()}]
  print(curve[-1], flush=True)
  t0 = time.time()
  model.train()
  for step in range(1, a.steps + 1):
    hi = h_tr[rs.integers(len(h_tr), size=nh)]
    si = tr_i[rs.integers(len(tr_i), size=a.batch - nh)]
    hb, sb = to_batch(HA, hi, dev, False), to_batch(S, si, dev)
    if torch.rand(()) < 0.5:
      hb = T.mirror(hb)
    if torch.rand(()) < 0.5:
      sb = AM.ab_mirror(T.mirror(sb))
    loss = B.loss_fn(model, hb, margs, dev) + B.loss_fn(model, sb, margs, dev, w=wt[si].to(dev))
    if have_l:
      li = l_tr[rs.integers(len(l_tr), size=nh)]
      lb = to_batch(LA, li, dev)
      if torch.rand(()) < 0.5:
        lb = mirror(lb)
      loss = loss + a.lam_abl * abl_bce(model, lb, torch.as_tensor(LY[li]).to(dev), torch.as_tensor(lw[li]).to(dev))
    if HL is not None:
      qi = rs.integers(len(HL["a_y"]), size=nh // 2)
      qb = to_batch(HL, qi, dev)
      if torch.rand(()) < 0.5:
        qb = mirror(qb)
      loss = loss + a.lam_human * abl_bce(model, qb, torch.as_tensor(HL["a_y"][qi].astype(np.float32)).to(dev))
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
  AM.save(model, ck, out_pt, {"name": out_pt.stem, "ab_si_init": a.init, "si_runs": a.runs, "si_beta": beta,
                              "si_ess": ess, "si_steps": a.steps, "si_lr": a.lr, "si_lr_new": a.lr_new})
  mem = torch.cuda.max_memory_reserved() / 2**20 if torch.cuda.is_available() else 0
  rep = {"out": str(out_pt), "beta": beta, "ess": ess, "stats": stats, "looks": lstats, "rows": int(len(z)),
         "curve": curve, "cuda_max_reserved_mib": round(mem), "args": vars(a)}
  (HERE / "out" / "ab").mkdir(parents=True, exist_ok=True)
  (HERE / "out" / "ab" / (out_pt.stem + "_train.json")).write_text(json.dumps(rep))
  print("saved", out_pt, "cuda max reserved MiB", round(mem), flush=True)


if __name__ == "__main__":
  main()
