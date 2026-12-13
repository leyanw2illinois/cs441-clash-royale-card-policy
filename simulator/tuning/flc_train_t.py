"""flc (2026-12-10): fine-tune the timing model t_pre_bin_kin_init on FirstLight timing rows (flc_prep_t.py) mixed with
the human-replay timing rows it was trained on (event_policy/cache/hf_t.npz), with the vendored train_t.py model, loss
(binary: P(next own play within 0.5 s)), mirror augmentation and metrics.  Batch = share x FL rows + (1 - share) x human
rows (human part drawn like train_t.py pretrain: hog_share of it from Hog 2.6 sides).
  python flc_train_t.py --fl A.npz,B.npz --out flc_t_s05 --share 0.5 [--steps 3000 --lr 1e-4 --teacher -1|0|1]
Validation: FL rows with seed % 20 == 0 (never trained on); human = train_t.py's hold-out (battle_hash % 50 == 0, Hog 2.6).
Final weights (no checkpoint selection) -> event_policy/out/<out>.pt in train_t.py's format; curve -> out/flc/<out>_train.json.
"""
import argparse
import json
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "vendor" / "event_policy"))
from train_t import INT, FLT, TimingNet, loss_fn, batch_of, mirror, predict, auc, logloss, load_npz   # noqa: E402

EP = Path.home() / "katacr-reproduction" / "event_policy"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fl", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--init", default=str(EP / "out" / "t_pre_bin_kin_init.pt"))
    p.add_argument("--share", type=float, default=0.5)
    p.add_argument("--teacher", type=int, default=-1)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    c = p.parse_args()
    assert c.out.startswith("flc_")
    dst = EP / "out" / (c.out + ".pt")
    assert not dst.exists(), "refusing to overwrite " + str(dst)
    dev = torch.device("cuda")
    torch.manual_seed(c.seed); np.random.seed(c.seed)
    ck = torch.load(c.init, map_location="cpu", weights_only=False)
    a = Namespace(**ck["args"])
    cards = ck["vocab"]
    model = TimingNet(cards, a).to(dev)
    model.load_state_dict(ck["state"])
    # human rows
    hf, hf_x = load_npz(EP / "cache" / "hf_t.npz", dev)
    bh = torch.as_tensor(hf_x["battle_hash"]).to(dev)
    vm = (bh % 50) == 0
    tr_all = torch.where(~vm)[0]
    tr_hog = torch.where(~vm & hf["hog"])[0]
    va = torch.where(vm & hf["hog"])[0].cpu().numpy()
    yv = (hf["tbin"][va].cpu().numpy() == 0).astype(np.float32)
    # FL rows
    parts = [np.load(f) for f in c.fl.split(",") if f]
    keys = [k for k in parts[0].files if k in INT or k in FLT or k == "hog"]
    FLd = {k: torch.as_tensor(np.concatenate([q[k] for q in parts])).to(dev) for k in keys}
    seed = np.concatenate([q["seed"] for q in parts])
    teach = np.concatenate([q["teacher"] for q in parts])
    use = (teach == c.teacher) if c.teacher >= 0 else np.ones(len(seed), bool)
    fva = np.where((seed % 20 == 0) & use)[0]
    ftr = torch.as_tensor(np.where((seed % 20 != 0) & use)[0], device=dev)
    fyv = (FLd["tbin"][fva].cpu().numpy() == 0).astype(np.float32)
    print("FLC_T data: FL rows %d (train %d, val %d, teachers %s), FL play rate %.4f | human train %d (hog %d), val-hog %d"
          % (len(seed), len(ftr), len(fva), dict(zip(*np.unique(teach, return_counts=True))), float(fyv.mean()),
             len(tr_all), len(tr_hog), len(va)), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=c.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=c.lr, total_steps=c.steps, pct_start=0.05)
    n_fl = int(round(c.batch * c.share))
    n_h = c.batch - n_fl
    n_hog = int(n_h * a.hog_share)
    curve = []
    t0 = time.time()

    def evaluate(step, loss):
        pv = predict(model, hf, va, dev)[:, 0]
        pf = predict(model, FLd, fva, dev)[:, 0]
        r = {"step": step, "loss": loss, "human_val_hog": {"auc": round(auc(yv, pv), 4), "logloss": round(logloss(yv, pv), 4),
                                                           "p_mean": round(float(pv.mean()), 4), "y_mean": round(float(yv.mean()), 4)},
             "fl_val": {"auc": round(auc(fyv, pf), 4), "logloss": round(logloss(fyv, pf), 4), "p_mean": round(float(pf.mean()), 4),
                        "y_mean": round(float(fyv.mean()), 4)}, "s": round(time.time() - t0)}
        for t in (0, 1):
            m = teach[fva] == t
            if m.sum() > 100:
                r["fl_val"]["auc_t%d" % t] = round(auc(fyv[m], pf[m]), 4)
                r["fl_val"]["logloss_t%d" % t] = round(logloss(fyv[m], pf[m]), 4)
        curve.append(r)
        print(json.dumps(r), flush=True)
        model.train()

    evaluate(0, None)
    model.train()
    for step in range(1, c.steps + 1):
        bs = []
        if n_h:
            ih = torch.cat([tr_all[torch.randint(len(tr_all), (n_h - n_hog,), device=dev)],
                            tr_hog[torch.randint(len(tr_hog), (n_hog,), device=dev)]])
            bs.append(batch_of(hf, ih))
        if n_fl:
            bs.append(batch_of(FLd, ftr[torch.randint(len(ftr), (n_fl,), device=dev)]))
        b = {k: torch.cat([q[k] for q in bs]) for k in bs[0]}
        if torch.rand(()) < 0.5:
            b = mirror(b)
        loss = loss_fn(model, b, a)
        if not torch.isfinite(loss):
            raise SystemExit("non-finite loss")
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step % c.eval_every == 0 or step == c.steps:
            evaluate(step, round(float(loss), 4))
    args = dict(vars(a)); args["flc"] = vars(c)
    torch.save({"state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "vocab": cards, "args": args}, dst)
    (HERE / "out" / "flc" / (c.out + "_train.json")).write_text(json.dumps(curve, indent=1))
    print("FLC_T_SAVED", dst, "cuda max reserved MiB", torch.cuda.max_memory_reserved() // 2 ** 20, flush=True)


if __name__ == "__main__":
    main()
