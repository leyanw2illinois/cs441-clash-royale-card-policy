"""(round 2: --won-only, held-out split by winner/loser side, checkpoint = {state, vocab, args} as pre_v3)
Pre-train on cochon and/or FirstLight caches (same recipe as train_big.py pretrain), monitor on the 2 % battle hold-out
(battle_hash % 50 == 0) of EVERY corpus in --val (Hog 2.6 decisions), keep the checkpoint with the best pooled held-out
card-and-within-1, then evaluate it zero-shot on our own Hog 2.6 decisions -> out/NAME_zeroshot.{json,npz}.
Own data is never used for training or selection.  --keep-var keeps evolution/hero slot flags (else zeroed as pre_v3)."""
import argparse, copy, json, time
from pathlib import Path
import numpy as np
import torch
import train as T
import train_big as B

HERE = Path(__file__).resolve().parent


def load_np(path):
  d = np.load(path, allow_pickle=False)
  won = d["won"] if "won" in d.files else None
  wf = Path(str(path).replace(".npz", "_won.npy")).with_name("fl2_" + Path(path).stem + "_won.npy")
  if won is None and wf.exists():
    won = np.load(wf)
  return {k: d[k] for k in d.files if k in B.T_KEYS}, d["battle_hash"], won


def to_dev(A, dev):
  return {k: torch.as_tensor(v).to(dev) for k, v in A.items()}


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--name", required=True)
  p.add_argument("--cache", default=str(HERE / "cache"))
  p.add_argument("--train", default="fl_hf.npz")
  p.add_argument("--val", default="hf.npz,fl_hf.npz")
  p.add_argument("--d", type=int, default=256)
  p.add_argument("--layers", type=int, default=5)
  p.add_argument("--heads", type=int, default=8)
  p.add_argument("--drop", type=float, default=0.1)
  p.add_argument("--ls", type=float, default=0.05)
  p.add_argument("--sigma", type=float, default=0.7)
  p.add_argument("--batch", type=int, default=1024)
  p.add_argument("--lr", type=float, default=6e-4)
  p.add_argument("--wd", type=float, default=0.05)
  p.add_argument("--steps", type=int, default=8000)
  p.add_argument("--hog-share", type=float, default=0.1)
  p.add_argument("--keep-var", action="store_true")
  p.add_argument("--won-only", action="store_true", help="train only on decisions of the side that won")
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--device", default="cuda")
  p.add_argument("--amp", action="store_true")
  p.add_argument("--eval-every", type=int, default=1000)
  a = p.parse_args()
  dev = torch.device(a.device); zv = not a.keep_var
  torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
  torch.manual_seed(a.seed); np.random.seed(a.seed)
  cache = Path(a.cache)
  cards = json.loads((cache / "vocab.json").read_text())
  own, own_x = B.load_npz(cache / "own.npz", dev)
  own_np = {k: (v.cpu().numpy().astype(np.int64) if k in B.INT else v.cpu().numpy()) for k, v in own.items()}
  battle = own_x["battle"]; hog_idx = np.where(own_np["hog"])[0]
  tr_names = a.train.split(","); va_names = a.val.split(",")
  VAL, TRP, VW = {}, [], {}
  for nm in dict.fromkeys(va_names + tr_names):
    A, bh, won = load_np(cache / nm)
    vm = (bh % 50) == 0
    if nm in va_names and (vm & A["hog"]).any():
      vi = np.where(vm & A["hog"])[0]
      VAL[nm] = to_dev({k: v[vi] for k, v in A.items()}, dev)
      if won is not None:
        VW[nm] = won[vi]
    if nm in tr_names:
      if a.won_only:
        assert won is not None, nm + " has no outcome"
      ti = np.where(~vm & (won == 1))[0] if a.won_only else np.where(~vm)[0]
      print(nm, "train rows", len(ti), flush=True)
      TRP.append({k: v[ti] for k, v in A.items()})
    del A
  TR = to_dev({k: np.concatenate([q[k] for q in TRP]) for k in TRP[0]}, dev); del TRP
  tr_all = torch.arange(len(TR["label"]), device=dev); tr_hog = torch.where(TR["hog"])[0]
  VLAB = {nm: {k: V[k].cpu().numpy().astype(np.int64) for k in ("label", "x", "y")} for nm, V in VAL.items()}
  print("train", len(tr_all), "hog", len(tr_hog), "val-hog", {nm: len(v["label"]) for nm, v in VAL.items()}, "own hog", len(hog_idx), flush=True)
  model = B.make_model(len(cards), cards, a, dev)
  print("params", sum(q.numel() for q in model.parameters()), flush=True)
  opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
  sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
  n_hog = int(a.batch * a.hog_share)
  t0 = time.time(); curve = []; best = (-1.0, 0, None)
  model.train()
  for step in range(1, a.steps + 1):
    idx = torch.cat([tr_all[torch.randint(len(tr_all), (a.batch - n_hog,), device=dev)],
                     tr_hog[torch.randint(len(tr_hog), (n_hog,), device=dev)]])
    b = B.batch_of(TR, idx, zv)
    if torch.rand(()) < 0.5:
      b = T.mirror(b)
    loss = B.loss_fn(model, b, a, dev)
    if not torch.isfinite(loss):
      raise SystemExit("non-finite loss")
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    if step % a.eval_every == 0 or step == a.steps:
      row = {"step": step, "loss": round(float(loss.detach()), 4)}; tot = np.zeros(3); n = 0
      for nm, V in VAL.items():
        vi = np.arange(len(VLAB[nm]["label"]))
        Rv = B.evaluate(model, V, vi, dev, zv)
        q = B.quick(Rv, VLAB[nm], vi)
        if nm in VW:
          for lab_, w_ in (("won", 1), ("lost", 0)):
            mk = VW[nm] == w_
            row[nm + ":" + lab_] = B.quick({k: v[mk] for k, v in Rv.items()}, VLAB[nm], vi[mk])
        row[nm] = q; tot += np.array(q) * len(vi); n += len(vi)
      row["pooled"] = [round(float(v), 4) for v in tot / n]
      curve.append(row)
      if row["pooled"][2] > best[0]:
        best = (row["pooled"][2], step, copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}))
      print("step", step, json.dumps(row), round(time.time() - t0), "s", flush=True)
      model.train()
  out = HERE / "out"
  torch.save({"state": best[2], "vocab": cards, "args": vars(a)}, out / f"{a.name}.pt")
  (out / f"{a.name}_curve.json").write_text(json.dumps({"best_step": best[1], "curve": curve, "args": vars(a)}, indent=1))
  print("selected step", best[1], "pooled held-out joint", best[0], "gpu GB", round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
  model.load_state_dict(best[2])
  R = B.evaluate(model, own, hog_idx, dev, zero_var=zv)
  B.save_result(f"{a.name}_zeroshot", R, own_np, hog_idx, battle, a)
  print("TRAINDONE", a.name, round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
  main()
