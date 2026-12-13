"""fli (2026-12-09): fine-tune the card / placement model by imitation of FirstLight's plays (NEW file).

  python fli_train.py --data A.npz[,B.npz] --out fli_NAME [--init pre_v3 --steps 3000 --lr 1e-4 --batch 1024
                      --human_share 0.5 --teacher -1|0|1 --max_games N --eval_every 500]

Data: fli_prep.py rows (the human-replay format of cache/hf.npz: one row per FL play, hand from the card cycle).
Init: a plain event-policy checkpoint (default pre_v3 = event_policy/out/pre_v3.pt); output is the same plain format
({"state", "vocab", "args"}), so bs_policy.BSBatchPolicy / bsd_run / flt_run load it like pre_v3 (no board path).
Leash to pre_v3: every batch = (1 - human_share) FL rows + human_share rows of the original human-replay cache
(cache/hf.npz, battle_hash % 50 != 0), loss = mean over the FL half + mean over the human half, same loss as pre_v3's
training (train_big.loss_fn: card cross-entropy with label smoothing + Gaussian-target placement NLL, pre_v3's own
ls / sigma).  Left-right mirror p 0.5 per half; h_var / hand_var zeroed (as in the sim).  FL rows of games with
seed % 20 == 0 are held out (fl_val); human_val = Hog 2.6 rows with battle_hash % 50 == 0 (pre_v3's validation split).
--teacher keeps rows of one teacher (0 general, 1 everlight); --max_games keeps the first N games (by seed) per teacher.
Saves event_policy/out/OUT.pt (refuses to overwrite; OUT must start with "fli_") and sim/tuning/out/fli/OUT_train.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

EP = Path.home() / "katacr-reproduction" / "event_policy"
sys.path.insert(0, str(EP))
import train as T                     # noqa: E402
import train_big as B                 # noqa: E402
from eval_external import load_model  # noqa: E402

HERE = Path(__file__).resolve().parent
KEYS = sorted(B.T_KEYS)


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
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--init", default="pre_v3")
    p.add_argument("--human", default=str(EP / "cache" / "hf.npz"))
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--human_share", type=float, default=0.5)
    p.add_argument("--teacher", type=int, default=-1)
    p.add_argument("--max_games", type=int, default=0)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    assert a.out.startswith("fli_"), "fli checkpoints are event_policy/out/fli_*.pt"
    out_pt = EP / "out" / (a.out + ".pt")
    if out_pt.exists():
        sys.exit("refusing to overwrite " + str(out_pt))
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    rs = np.random.default_rng(a.seed)

    parts = [dict(np.load(f)) for f in a.data.split(",") if f]
    F = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    keep = np.ones(len(F["seed"]), bool)
    if a.teacher >= 0:
        keep &= F["teacher"] == a.teacher
    if a.max_games:
        for tch in np.unique(F["teacher"]):
            ss = np.unique(F["seed"][F["teacher"] == tch])[:a.max_games]
            keep &= ~((F["teacher"] == tch) & ~np.isin(F["seed"], ss))
    F = {k: v[keep] for k, v in F.items()}
    ho = (F["seed"] % 20) == 0
    f_tr, f_va = np.where(~ho)[0], np.where(ho)[0]
    n_games = int(len(np.unique(F["seed"] * 2 + F["teacher"])))
    print("FLI data rows", len(F["seed"]), "games", n_games, "train", len(f_tr), "val", len(f_va),
          "teachers", {int(t): int((F["teacher"] == t).sum()) for t in np.unique(F["teacher"])},
          "decks", {int(d): int((F["deck"] == d).sum()) for d in np.unique(F["deck"])}, flush=True)
    assert len(f_tr) > 0

    Hn = np.load(a.human, allow_pickle=False)
    HA = {k: Hn[k] for k in KEYS}
    bh = Hn["battle_hash"]
    h_tr = np.where(bh % 50 != 0)[0]
    h_va = np.where((bh % 50 == 0) & HA["hog"].astype(bool))[0]
    print("human rows", len(bh), "train", len(h_tr), "val-hog", len(h_va), flush=True)

    ck = torch.load(EP / "out" / (a.init + ".pt"), map_location="cpu", weights_only=False)
    assert "bs" not in ck, "init must be a plain event-policy checkpoint (pre_v3 format)"
    margs = argparse.Namespace(**ck["args"])
    model, _ = load_model(str(EP / "out" / (a.init + ".pt")), dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=margs.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(a.steps, 2), pct_start=0.05)
    nh = int(round(a.batch * a.human_share))
    nf = a.batch - nh

    @torch.no_grad()
    def metrics(A, idx):
        model.eval()
        L = acc = w1 = both = 0.0
        for j in range(0, len(idx), 2048):
            ii = idx[j:j + 2048]
            b = to_batch(A, ii, dev)
            L += float(B.loss_fn(model, b, margs, dev)) * len(ii)
            logits, lp_all = model.all_placements(b)
            ar = torch.arange(len(ii), device=dev)
            ok = (logits.argmax(1) == b["label"]).cpu().numpy()
            win = T.window_decode(lp_all[ar, b["label"]]).cpu().numpy()
            near = T.within1(win, A["x"][ii].astype(int), A["y"][ii].astype(int))
            acc += ok.sum(); w1 += near.sum(); both += (ok & near).sum()
        model.train()
        n = max(1, len(idx))
        return {"loss": round(L / n, 4), "card": round(acc / n, 4), "cell1": round(w1 / n, 4), "both": round(both / n, 4)}

    def evaluate():
        return {"fl_val": metrics(F, f_va), "human_val": metrics(HA, h_va)}

    curve = [{"step": 0, **evaluate()}]
    print(curve[-1], flush=True)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        fi = f_tr[rs.integers(len(f_tr), size=nf)]
        fb = to_batch(F, fi, dev)
        if torch.rand(()) < 0.5:
            fb = T.mirror(fb)
        loss = B.loss_fn(model, fb, margs, dev)
        if nh:
            hi = h_tr[rs.integers(len(h_tr), size=nh)]
            hb = to_batch(HA, hi, dev)
            if torch.rand(()) < 0.5:
                hb = T.mirror(hb)
            loss = loss + B.loss_fn(model, hb, margs, dev)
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
    args.update({"name": a.out, "fli_init": a.init, "fli_data": a.data, "fli_steps": a.steps, "fli_lr": a.lr,
                 "fli_human_share": a.human_share, "fli_teacher": a.teacher, "fli_max_games": a.max_games,
                 "fli_rows": int(len(F["seed"]))})
    torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()}, "vocab": ck["vocab"], "args": args}, out_pt)
    mem = torch.cuda.max_memory_reserved() / 2**20 if torch.cuda.is_available() else 0
    rep = {"out": str(out_pt), "rows": int(len(F["seed"])), "games": n_games, "train_rows": int(len(f_tr)),
           "val_rows": int(len(f_va)), "curve": curve, "cuda_max_reserved_mib": round(mem), "args": vars(a)}
    (HERE / "out" / "fli").mkdir(parents=True, exist_ok=True)
    (HERE / "out" / "fli" / (a.out + "_train.json")).write_text(json.dumps(rep))
    print("saved", out_pt, "cuda max reserved MiB", round(mem), flush=True)


if __name__ == "__main__":
    main()
