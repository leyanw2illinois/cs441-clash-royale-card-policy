"""Big run (server GPU): pre-train on the public HF corpus, test on our self-collected battles.

  pretrain : train on cache/hf.npz (all decks; Hog 2.6 decisions oversampled to --hog-share of each batch),
             monitor on a 2 % battle hold-out of the HF corpus, then evaluate ZERO-SHOT on every Hog 2.6
             decision of our own scrape (never used for training or checkpoint selection) -> out/NAME_zeroshot.*
  finetune : 5-fold CV on our own scrape starting from the pre-trained weights (same folds as train.py)
             -> out/NAME_ft.* ; with --init none this is the from-scratch control at the same model size.

Result files have the same layout as train.py's, so compare.py gives paired battle-bootstrap differences.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import train as T
from data import Vocab, cost_of
from model import EventPolicy, W, H

HERE = Path(__file__).resolve().parent
INT = ("h_card", "h_who", "h_var", "h_age", "h_x", "h_y", "h_rank", "hand", "hand_var", "next", "label", "x", "y")


def load_npz(path, dev, keys=None):
  d = np.load(path, allow_pickle=False)
  A = {k: torch.as_tensor(d[k]).to(dev) for k in d.files if k in T_KEYS}
  extra = {k: d[k] for k in d.files if k not in T_KEYS}
  return A, extra


T_KEYS = set(INT) | {"h_agef", "ctx", "hog"}


def batch_of(A, idx, zero_var=False):
  b = {}
  for k, v in A.items():
    x = v[idx]
    b[k] = x.long() if k in INT else (x if k == "hog" else x.float())
  if zero_var:
    b["h_var"] = torch.zeros_like(b["h_var"]); b["hand_var"] = torch.zeros_like(b["hand_var"])
  return b


def make_model(n_vocab, cards, a, dev):
  cost = [0, 3] + [cost_of(c) for c in cards[2:]]
  return EventPolicy(n_vocab, cost, d=a.d, layers=a.layers, heads=a.heads, drop=a.drop).to(dev)


def loss_fn(model, b, a, dev, w=None):
  with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(getattr(a, "amp", False))):
    logits, logp = model(b)
  logits = logits.float()
  l_card = F.cross_entropy(logits, b["label"], reduction="none", label_smoothing=a.ls)
  l_pos = -(T.gaussian_targets(b["x"], b["y"], a.sigma, dev) * logp).sum(1)
  l = l_card + l_pos
  return (l * w).sum() / w.sum() if w is not None else l.mean()


@torch.no_grad()
def evaluate(model, A, idx, dev, zero_var=False):
  model.eval()
  out = {k: [] for k in ("p_card", "pos_tf_arg", "pos_tf_win", "pos_pred_win", "pos_tf_nll")}
  for s in range(0, len(idx), 2048):
    b = batch_of(A, torch.as_tensor(idx[s:s + 2048], device=dev), zero_var)
    logits, lp_all = model.all_placements(b)
    p = logits.softmax(-1)
    ar = torch.arange(len(p), device=dev)
    lp_tf, lp_pr = lp_all[ar, b["label"]], lp_all[ar, p.argmax(1)]
    out["p_card"].append(p.cpu().numpy()); out["pos_tf_arg"].append(lp_tf.argmax(1).cpu().numpy())
    out["pos_tf_win"].append(T.window_decode(lp_tf).cpu().numpy())
    out["pos_pred_win"].append(T.window_decode(lp_pr).cpu().numpy())
    out["pos_tf_nll"].append(-lp_tf[ar, b["y"] * W + b["x"]].cpu().numpy())
  return {k: np.concatenate(v) for k, v in out.items()}


def save_result(name, R, A_np, idx, battle, args):
  res, per = T.summarize(R, A_np, idx, battle[idx])
  res["args"] = vars(args)
  out = HERE / "out"; out.mkdir(exist_ok=True)
  (out / f"{name}.json").write_text(json.dumps(res, indent=1))
  np.savez_compressed(out / f"{name}.npz", idx=idx, battle=battle[idx], **R, **{f"m_{k}": v for k, v in per.items()})
  print(name, json.dumps({k: [v["mean"], v["lo"], v["hi"]] for k, v in res.items() if isinstance(v, dict) and "mean" in v}), flush=True)


def quick(R, A_np, idx):
  lab, x, y = A_np["label"][idx], A_np["x"][idx].astype(int), A_np["y"][idx].astype(int)
  ok = R["p_card"].argmax(1) == lab
  return (round(float(ok.mean()), 4), round(float(T.within1(R["pos_tf_win"], x, y).mean()), 4),
          round(float((ok & T.within1(R["pos_pred_win"], x, y)).mean()), 4))


def main():
  p = argparse.ArgumentParser()
  p.add_argument("mode", choices=["pretrain", "finetune"])
  p.add_argument("--name", required=True)
  p.add_argument("--cache", default=str(HERE / "cache"))
  p.add_argument("--d", type=int, default=256)
  p.add_argument("--layers", type=int, default=5)
  p.add_argument("--heads", type=int, default=8)
  p.add_argument("--drop", type=float, default=0.1)
  p.add_argument("--ls", type=float, default=0.05)
  p.add_argument("--sigma", type=float, default=0.7)
  p.add_argument("--batch", type=int, default=1024)
  p.add_argument("--lr", type=float, default=6e-4)
  p.add_argument("--wd", type=float, default=0.05)
  p.add_argument("--steps", type=int, default=40000)
  p.add_argument("--hog-share", type=float, default=0.2)
  p.add_argument("--init", default="", help="finetune: pre-trained checkpoint, or 'none' for from-scratch")
  p.add_argument("--epochs", type=int, default=8)
  p.add_argument("--other-weight", type=float, default=0.5)
  p.add_argument("--hf-hog-mix", type=float, default=0.0, help="finetune: share of each batch drawn from HF Hog 2.6 decisions")
  p.add_argument("--by", default="battle", choices=["battle", "player"])
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--device", default="cuda")
  p.add_argument("--amp", action="store_true", help="bfloat16 autocast for the forward pass (training only)")
  p.add_argument("--eval-every", type=int, default=2500)
  p.add_argument("--noisy-mix", type=float, default=0.0,
                 help="pretrain: share of each batch whose opponent plays come from the simulated detector (cache/hf_n.npz)")
  a = p.parse_args()
  dev = torch.device(a.device)
  torch.backends.cuda.matmul.allow_tf32 = True
  torch.backends.cudnn.allow_tf32 = True
  torch.manual_seed(a.seed); np.random.seed(a.seed)
  cache = Path(a.cache)
  cards = json.loads((cache / "vocab.json").read_text())
  own, own_x = load_npz(cache / "own.npz", dev)
  own_np = {k: (v.cpu().numpy().astype(np.int64) if k in INT else v.cpu().numpy()) for k, v in own.items()}
  battle = own_x["battle"]
  hog_idx = np.where(own_np["hog"])[0]
  t0 = time.time()
  out = HERE / "out"; out.mkdir(exist_ok=True)

  if a.mode == "pretrain":
    hf, hf_x = load_npz(cache / "hf.npz", dev)
    bh = torch.as_tensor(hf_x["battle_hash"]).to(dev)
    val_mask = (bh % 50) == 0
    tr_all = torch.where(~val_mask)[0]
    tr_hog = torch.where(~val_mask & hf["hog"])[0]
    va_hog = torch.where(val_mask & hf["hog"])[0].cpu().numpy()
    hf_np_lab = {k: hf[k].cpu().numpy().astype(np.int64) for k in ("label", "x", "y")}
    hf_n = None
    if a.noisy_mix > 0:
      hf_n, _ = load_npz(cache / "hf_n.npz", dev)
      assert bool((hf_n["label"] == hf["label"]).all()) and bool((hf_n["hand"] == hf["hand"]).all()), "noisy cache is not row-aligned"
    print(f"hf train {len(tr_all)} (hog {len(tr_hog)}) val-hog {len(va_hog)}  own hog {len(hog_idx)}", flush=True)
    model = make_model(len(cards), cards, a, dev)
    print("params", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    n_hog = int(a.batch * a.hog_share)
    model.train()
    for step in range(1, a.steps + 1):
      idx = torch.cat([tr_all[torch.randint(len(tr_all), (a.batch - n_hog,), device=dev)],
                       tr_hog[torch.randint(len(tr_hog), (n_hog,), device=dev)]])
      b = batch_of(hf, idx)
      if hf_n is not None:
        noisy = torch.rand(len(idx), device=dev) < a.noisy_mix
        bn = batch_of(hf_n, idx)
        b = {k: (torch.where(noisy.view(-1, *([1] * (v.dim() - 1))), bn[k], v) if k.startswith("h_") or k == "ctx" else v)
             for k, v in b.items()}
      if torch.rand(()) < 0.5:
        b = T.mirror(b)
      loss = loss_fn(model, b, a, dev)
      if not torch.isfinite(loss):
        raise SystemExit("non-finite loss")
      opt.zero_grad(set_to_none=True); loss.backward()
      torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
      if step % a.eval_every == 0 or step == a.steps:
        Rv = evaluate(model, hf, va_hog, dev)
        print(f"step {step} loss {float(loss):.3f} hf-val-hog card/pos/joint {quick(Rv, hf_np_lab, va_hog)} ({time.time() - t0:.0f}s)", flush=True)
        model.train()
    torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()}, "vocab": cards, "args": vars(a)}, out / f"{a.name}.pt")
    R = evaluate(model, own, hog_idx, dev, zero_var=True)
    save_result(f"{a.name}_zeroshot", R, own_np, hog_idx, battle, a)
    return

  # ---- finetune / from-scratch control: 5-fold CV on our own scrape
  fold = own_x["fold_battle"] if a.by == "battle" else own_x["fold_player"]
  ck = None if a.init in ("", "none") else torch.load(a.init, map_location="cpu")
  if ck is not None:
    for k in ("d", "layers", "heads"):
      setattr(a, k, ck["args"][k])
  hf_hog = None
  if a.hf_hog_mix > 0:
    hf, _ = load_npz(cache / "hf.npz", dev)
    hf_hog = torch.where(hf["hog"])[0]
  pooled, test_idx = {}, []
  for k in range(5):
    te = np.where((fold == k) & own_np["hog"])[0]
    tr_mask = fold != k
    if a.by == "player":
      tr_mask &= ~np.isin(battle, np.unique(battle[fold == k]))
    tr = torch.as_tensor(np.where(tr_mask)[0], device=dev)
    torch.manual_seed(a.seed + k)
    model = make_model(len(cards), cards, a, dev)
    if ck is not None:
      model.load_state_dict(ck["state"])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    n_mix = int(a.batch * a.hf_hog_mix)
    steps_per = max(1, len(tr) // (a.batch - n_mix))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps_per * a.epochs, pct_start=0.1)
    w_all = torch.where(own["hog"], 1.0, a.other_weight)
    for ep in range(a.epochs):
      model.train()
      perm = tr[torch.randperm(len(tr), device=dev)]
      for s in range(steps_per):
        idx = perm[s * (a.batch - n_mix):(s + 1) * (a.batch - n_mix)]
        b = batch_of(own, idx); w = w_all[idx]
        if n_mix:
          b2 = batch_of(hf, hf_hog[torch.randint(len(hf_hog), (n_mix,), device=dev)])
          b = {kk: torch.cat([b[kk], b2[kk]]) for kk in b}
          w = torch.cat([w, torch.ones(n_mix, device=dev)])
        if torch.rand(()) < 0.5:
          b = T.mirror(b)
        loss = loss_fn(model, b, a, dev, w)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    R = evaluate(model, own, te, dev)
    for key, v in R.items():
      pooled.setdefault(key, []).append(v)
    test_idx.append(te)
    print(f"fold {k}: train {len(tr)} test {len(te)} card/pos/joint {quick(R, own_np, te)} ({time.time() - t0:.0f}s)", flush=True)
  idx = np.concatenate(test_idx)
  save_result(a.name, {k: np.concatenate(v) for k, v in pooled.items()}, own_np, idx, battle, a)


if __name__ == "__main__":
  main()
