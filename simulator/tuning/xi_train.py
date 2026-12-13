"""xi (2026-12-09): distil the rollout search into the card / placement model (NEW file, modelled on fli_train.py).

  python xi_train.py --data A/labels.npz,B/labels.npz --out xi_rN --init pre_v3|xi_rM [--steps 0 (auto) --lr 1e-4
                     --batch 1024 --human_share 0.5 --epochs 8]

Rows: xi_gen.py labels (the policy's model input at a searched decision; label = hand slot of the searched card, x / y =
searched cell).  WAIT rows (label -1) are NOT used: the play / wait timing model (t_pre_bin_kin_init) stays fixed in v1.
Leash: every batch = (1 - human_share) search rows + human_share rows of the human-replay cache (cache/hf.npz,
battle_hash % 50 != 0), loss = mean over each half (train_big.loss_fn, the init checkpoint's ls / sigma), left-right
mirror p 0.5 per half, h_var / hand_var zeroed (as in the sim) -- exactly fli_train.py's recipe.
Held out: search rows of games with seed % 20 == 0 (xi_val; also split by group mirror / fl); human_val = Hog 2.6 rows
with battle_hash % 50 == 0.  --steps 0 = auto: epochs x train rows / search rows per batch, clipped to [200, 3000].
Saves CKPT_DIR/OUT.pt (default event_policy/out; --init may be a .pt path) (refuses to overwrite; OUT must start with "xi_") and sim/tuning/out/xi/OUT_train.json.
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
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--epochs", type=float, default=8.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--human_share", type=float, default=0.5)
    p.add_argument("--eval_every", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--report_dir", default=str(HERE / "out" / "xi"))
    p.add_argument("--ckpt_dir", default=str(EP / "out"))
    a = p.parse_args()
    assert a.out.startswith("xi_"), "xi checkpoints are event_policy/out/xi_*.pt"
    out_pt = Path(a.ckpt_dir) / (a.out + ".pt")
    init_pt = Path(a.init) if a.init.endswith(".pt") else EP / "out" / (a.init + ".pt")
    if out_pt.exists():
        sys.exit("refusing to overwrite " + str(out_pt))
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    rs = np.random.default_rng(a.seed)

    parts = []
    for f in a.data.split(","):
        if not f:
            continue
        q = dict(np.load(f))
        if "h_card" not in q:            # a run without searched decisions
            continue
        parts.append(q)
    assert parts, "no label rows"
    F = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    n_all = len(F["label"])
    keep = F["label"] >= 0
    F = {k: v[keep] for k, v in F.items()}
    ho = (F["seed"] % 20) == 0
    f_tr, f_va = np.where(~ho)[0], np.where(ho)[0]
    nh = int(round(a.batch * a.human_share))
    nf = a.batch - nh
    steps = a.steps or int(np.clip(round(a.epochs * len(f_tr) / max(1, nf)), 200, 3000))
    ev = a.eval_every or max(1, steps // 4)
    agree = float(np.mean((F["label"] == F["pol_label"]) & (F["x"] == F["pol_x"]) & (F["y"] == F["pol_y"])))
    print("XI data rows %d (WAIT dropped %d) train %d val %d | group mirror %d fl %d | decks %s | searched==policy %.3f | steps %d" % (
        len(F["label"]), n_all - len(F["label"]), len(f_tr), len(f_va), int((F["group"] == 0).sum()), int((F["group"] == 1).sum()),
        {int(d): int((F["deck"] == d).sum()) for d in np.unique(F["deck"])}, agree, steps), flush=True)
    assert len(f_tr) > 0

    Hn = np.load(a.human, allow_pickle=False)
    HA = {k: Hn[k] for k in KEYS}
    bh = Hn["battle_hash"]
    h_tr = np.where(bh % 50 != 0)[0]
    h_va = np.where((bh % 50 == 0) & HA["hog"].astype(bool))[0]

    ck = torch.load(init_pt, map_location="cpu", weights_only=False)
    assert "bs" not in ck, "init must be a plain event-policy checkpoint (pre_v3 format)"
    margs = argparse.Namespace(**ck["args"])
    model, _ = load_model(str(init_pt), dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=margs.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(steps, 2), pct_start=max(0.05, 3.0 / max(steps, 2)))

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
        return {"n": int(len(idx)), "loss": round(L / n, 4), "card": round(acc / n, 4), "cell1": round(w1 / n, 4), "both": round(both / n, 4)}

    def evaluate():
        r = {"xi_val": metrics(F, f_va), "human_val": metrics(HA, h_va)}
        for gname, gv in (("mirror", 0), ("fl", 1)):
            ii = f_va[F["group"][f_va] == gv]
            if len(ii):
                r["xi_val_" + gname] = metrics(F, ii)
        return r

    curve = [{"step": 0, **evaluate()}]
    print(curve[-1], flush=True)
    t0 = time.time()
    for step in range(1, steps + 1):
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
        if step % ev == 0 or step == steps:
            curve.append({"step": step, "loss": round(float(loss.detach()), 4), **evaluate(), "s": round(time.time() - t0)})
            print(curve[-1], flush=True)
    args = dict(ck["args"])
    args.update({"name": a.out, "xi_init": a.init, "xi_data": a.data, "xi_steps": steps, "xi_lr": a.lr,
                 "xi_human_share": a.human_share, "xi_rows": int(len(F["label"]))})
    torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()}, "vocab": ck["vocab"], "args": args}, out_pt)
    mem = torch.cuda.max_memory_reserved() / 2**20 if torch.cuda.is_available() else 0
    rep = {"out": str(out_pt), "rows": int(len(F["label"])), "wait_rows_dropped": int(n_all - len(F["label"])),
           "train_rows": int(len(f_tr)), "val_rows": int(len(f_va)), "steps": steps, "curve": curve,
           "cuda_max_reserved_mib": round(mem), "args": vars(a)}
    Path(a.report_dir).mkdir(parents=True, exist_ok=True)
    (Path(a.report_dir) / (a.out + "_train.json")).write_text(json.dumps(rep))
    print("XI_TRAIN_DONE", out_pt, "steps", steps, "cuda max reserved MiB", round(mem), flush=True)


if __name__ == "__main__":
    main()
