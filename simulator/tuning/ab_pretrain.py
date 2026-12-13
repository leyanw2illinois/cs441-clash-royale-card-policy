"""ab_ pre-training on human hero-ability labels (event_policy/cache/abl_hf.npz, ABILITY_DATA.md), 2026-12-07.

  python ab_pretrain.py --init AB_WARM.pt --out AB_OUT.pt [--steps 20000 --batch 1024 --lr 1e-3 --device cuda]
                        [--max_rows N (smoke: first N rows only)] [--export out/ab/abl_human_sub.npz]

The BS part of the model is FROZEN (so card / placement outputs without ability tokens stay exactly the warm start's).
Trained: the ability head (a_mlp, a_hf) and the ability-token embedding (a_hist).
  ability loss  BCE of p_W (fire within W = 2 s) per OPEN slot.  Rows = every FirstLight decision of a hero side; slot j
                open = hero j deployed, last deployment <= 30 s ago, its charge not used since (no own ability token of
                that hero after the deployment).  Target 1 when the side's next activation of hero j is within W s
                (the activation row itself included).
  card loss     cross-entropy + placement NLL (event_policy train_big.loss_fn) on play rows (label 0-3) whose history
                holds ability tokens: teaches a_hist what an ability token means for the next card.
Split: val = battle_hash % 50 == 0 (as fl_prep / fl_train).  Mirror augmentation p 0.5.
Report: out/ab/<out stem>_pretrain.json (val logloss / AUC / base rate of the ability head, card NLL on rows with
ability tokens with vs without a_hist, human activations per hero deployment).  --export writes a compact random
subset of TRAIN rows with an open slot (default 1.5 M) for the human half of ab_train.py's ability batches.
"""
import argparse
import json
import sys
import time
import zipfile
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
import ab_model as AM      # noqa: E402

HKEYS = ("h_card", "h_who", "h_age", "h_x", "h_y", "h_rank", "h_agef", "h_abl", "hand", "next", "ctx", "label", "x", "y")
MKEYS = ("heroes", "hero_n", "hero_dt", "abl_hero", "battle_hash", "side", "t_tick")
INTK = set(B.INT) | {"h_abl", "a_hero"}


def npz_map(path):
  """Memory maps of the arrays of an uncompressed .npz (np.savez); falls back to np.load."""
  out = {}
  with zipfile.ZipFile(path) as z, open(path, "rb") as f:
    for info in z.infolist():
      if info.compress_type != zipfile.ZIP_STORED:
        return dict(np.load(path))
      f.seek(info.header_offset)
      h = f.read(30)
      off = info.header_offset + 30 + int.from_bytes(h[26:28], "little") + int.from_bytes(h[28:30], "little")
      f.seek(off)
      ver = np.lib.format.read_magic(f)
      shape, fortran, dtype = (np.lib.format.read_array_header_1_0(f) if ver == (1, 0) else
                               np.lib.format.read_array_header_2_0(f))
      out[info.filename[:-4]] = np.memmap(path, dtype=dtype, mode="r", offset=f.tell(), shape=shape,
                                          order="F" if fortran else "C")
  return out


def load_rows(path, max_rows):
  M = npz_map(path)
  n = len(M["label"]) if not max_rows else min(max_rows, len(M["label"]))
  t0 = time.time()
  D = {k: np.array(M[k][:n]) for k in HKEYS + MKEYS}            # read into RAM (sequential)
  print("loaded", n, "rows in", round(time.time() - t0), "s", flush=True)
  return D


def avail_all(D, chunk=1 << 20):
  n = len(D["label"])
  av = np.zeros((n, 2), bool)
  for s in range(0, n, chunk):
    idx = np.arange(s, min(n, s + chunk))
    av[idx] = AM.human_rows(D, idx)["a_avail"]
  return av


def batch(D, idx, dev, with_abl=True):
  b = {}
  for k in HKEYS:
    x = torch.as_tensor(D[k][idx])
    b[k] = x.long() if k in INTK else x.float()
  b["h_var"] = torch.zeros_like(b["h_card"])
  b["hand_var"] = torch.zeros_like(b["hand"])
  b["label"] = b["label"].clamp(0, 3)
  if with_abl:
    R = AM.human_rows(D, idx)
    b["a_hero"] = torch.as_tensor(R["a_hero"]).long()
    b["a_hf"] = torch.as_tensor(R["a_hf"])
    b["a_avail"] = torch.as_tensor(R["a_avail"])
    b["a_y"] = torch.as_tensor(R["a_y"])
  return {k: v.to(dev, non_blocking=True) for k, v in b.items()}


def auc(y, p):
  o = np.argsort(p)
  r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1)
  n1 = y.sum(); n0 = len(y) - n1
  return float((r[y > 0].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--init", required=True)
  p.add_argument("--out", required=True)
  p.add_argument("--data", default=str(EP / "cache" / "abl_hf.npz"))
  p.add_argument("--steps", type=int, default=20000)
  p.add_argument("--batch", type=int, default=1024)
  p.add_argument("--lr", type=float, default=1e-3)
  p.add_argument("--lam_card", type=float, default=0.5)
  p.add_argument("--eval_every", type=int, default=2000)
  p.add_argument("--max_rows", type=int, default=0)
  p.add_argument("--export", default="")
  p.add_argument("--export_rows", type=int, default=1500000)
  p.add_argument("--device", default="cuda")
  p.add_argument("--seed", type=int, default=0)
  a = p.parse_args()
  dev = torch.device(a.device)
  torch.manual_seed(a.seed)
  rs = np.random.default_rng(a.seed)
  out = Path(a.out)
  if out.exists():
    sys.exit("refusing to overwrite " + str(out))
  D = load_rows(a.data, a.max_rows)
  D["_next_abl"] = AM.next_ability_time(D)
  av = avail_all(D)
  va = (D["battle_hash"].astype(np.int64) % 50) == 0
  anyav = av.any(1)
  tok = D["h_abl"].any(1) & (D["label"] < 4)
  ab_tr, ab_va = np.flatnonzero(anyav & ~va), np.flatnonzero(anyav & va)
  c_tr, c_va = np.flatnonzero(tok & ~va), np.flatnonzero(tok & va)
  y_all = (D["_next_abl"] < AM.W_ABL)
  # human activations per hero deployment (calibration reference for the simulator)
  bh, sd = D["battle_hash"].astype(np.int64), D["side"].astype(np.int64)
  last = np.flatnonzero(np.concatenate([(bh[1:] != bh[:-1]) | (sd[1:] != sd[:-1]), [True]]))
  deploys = float(D["hero_n"][last].astype(np.int64).clip(0).sum())
  acts = float((D["label"] == 4).sum())
  stats = {"rows": int(len(av)), "rows_open_slot": int(anyav.sum()), "open_slots": int(av.sum()),
           "pos_rate_open_slots": float(y_all[av].mean()) if av.any() else None,
           "rows_with_abl_tokens_play": int(tok.sum()), "train_abl_rows": int(len(ab_tr)), "val_abl_rows": int(len(ab_va)),
           "human_activations": acts, "human_hero_deployments_approx": deploys,
           "human_act_per_deploy": acts / max(deploys, 1.0)}
  print(json.dumps(stats), flush=True)

  ck = torch.load(a.init, map_location="cpu", weights_only=False)
  margs = Namespace(**ck["args"])
  model = AM.build(ck, dev)
  model.a_tok.fill_(1.0)                                    # ability tokens become real history tokens from here on
  for q in model.parameters():
    q.requires_grad_(False)
  train_p = list(model.a_mlp.parameters()) + list(model.a_hf.parameters()) + [model.a_hist.weight]
  for q in train_p:
    q.requires_grad_(True)
  model.eval()                                              # frozen BS part: no dropout; heads have none
  opt = torch.optim.AdamW(train_p, lr=a.lr, weight_decay=0.01)
  sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
  base = AM.build(ck, dev).eval()                           # reference without a_hist for the card NLL

  def abl_loss(b):
    model.encode(b)
    lo = model.ability_logits(b)
    m = b["a_avail"]
    return F.binary_cross_entropy_with_logits(lo[m], b["a_y"][m]) if bool(m.any()) else lo.sum() * 0.0, lo

  @torch.no_grad()
  def evaluate(nmax=200000):
    res = {}
    ii = ab_va[:nmax]
    ys, ps = [], []
    for s in range(0, len(ii), 4096):
      b = batch(D, ii[s:s + 4096], dev)
      _, lo = abl_loss(b)
      m = b["a_avail"]
      ys.append(b["a_y"][m].cpu().numpy()); ps.append(torch.sigmoid(lo[m]).cpu().numpy())
    if ys:
      y, pp = np.concatenate(ys), np.concatenate(ps)
      pc = np.clip(pp, 1e-6, 1 - 1e-6)
      res["abl_val"] = {"n": int(len(y)), "base_rate": float(y.mean()), "mean_p": float(pp.mean()), "auc": auc(y, pp),
                        "logloss": float(-(y * np.log(pc) + (1 - y) * np.log(1 - pc)).mean()),
                        "logloss_const": float(-(y * np.log(max(y.mean(), 1e-6)) + (1 - y) * np.log(max(1 - y.mean(), 1e-6))).mean())}
    jj = c_va[:nmax]
    l_ab = l_no = 0.0
    for s in range(0, len(jj), 4096):
      b = batch(D, jj[s:s + 4096], dev, with_abl=False)
      l_ab += float(B.loss_fn(model, b, margs, dev)) * len(b["label"])
      l_no += float(B.loss_fn(base, {k: v for k, v in b.items() if k != "h_abl"}, margs, dev)) * len(b["label"])
    if len(jj):
      res["card_val_rows_with_abl_tokens"] = {"n": int(len(jj)), "loss_with_a_hist": l_ab / len(jj),
                                              "loss_bs_no_abl_flag": l_no / len(jj)}
    return res

  curve = [{"step": 0, **evaluate()}]
  print(json.dumps(curve[-1]), flush=True)
  t0 = time.time()
  nb = a.batch
  for step in range(1, a.steps + 1):
    b = batch(D, ab_tr[rs.integers(len(ab_tr), size=nb)], dev)
    if torch.rand(()) < 0.5:
      b = T.mirror(b)
    la, _ = abl_loss(b)
    loss = la
    if len(c_tr) and a.lam_card > 0:
      bc = batch(D, c_tr[rs.integers(len(c_tr), size=nb)], dev, with_abl=False)
      if torch.rand(()) < 0.5:
        bc = T.mirror(bc)
      loss = loss + a.lam_card * B.loss_fn(model, bc, margs, dev)
    if not torch.isfinite(loss):
      sys.exit("non-finite loss")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(train_p, 1.0)
    opt.step()
    sched.step()
    if step % a.eval_every == 0 or step == a.steps:
      curve.append({"step": step, "loss": round(float(loss.detach()), 4), "abl_loss": round(float(la.detach()), 4), **evaluate(),
                    "s": round(time.time() - t0)})
      print(json.dumps(curve[-1]), flush=True)
  for q in model.parameters():
    q.requires_grad_(True)
  AM.save(model, ck, out, {"name": out.stem, "ab_pretrain": a.data, "ab_pretrain_steps": a.steps,
                           "human_act_per_deploy": stats["human_act_per_deploy"]})
  rep = {"out": str(out), "init": a.init, "stats": stats, "curve": curve, "args": vars(a)}
  (HERE / "out" / "ab").mkdir(parents=True, exist_ok=True)
  (HERE / "out" / "ab" / (out.stem + "_pretrain.json")).write_text(json.dumps(rep, indent=1))
  if a.export:
    k = min(a.export_rows, len(ab_tr))
    ii = np.sort(rs.choice(ab_tr, size=k, replace=False))
    R = AM.human_rows(D, ii)
    E = {q: D[q][ii] for q in HKEYS}
    E.update({"a_hero": R["a_hero"].astype(np.int16), "a_hf": R["a_hf"].astype(np.float16), "a_avail": R["a_avail"],
              "a_y": R["a_y"].astype(np.int8)})
    np.savez(a.export, **E)
    print("exported", k, "rows to", a.export, flush=True)
  print("saved", out, flush=True)


if __name__ == "__main__":
  main()
