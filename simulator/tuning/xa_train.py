"""xa (2026-12-09): better distillation of the xi rollout search (NEW file, modelled on xi_train.py; nothing is edited).

  python xa_train.py --out xa_NAME [--rounds r1,r2,r3] [--init pre_v3] [--target hard|soft] [--T 0.1] [--epochs 8]
                     [--steps 0] [--fl PATH --fl_share 0.25] [--probe]

Rows: the AGGREGATED xi generation rows out/xi/full/gen/<round>/*/labels.npz where the search chose a play (WAIT rows
dropped; timing model fixed).  Each labels.npz row i is aligned with line i of the job's searches.jsonl (checked:
seat, t and best must match) which holds the searched candidates (card, x, y) and their rollout values ("vals", last =
WAIT; value = tower-HP diff / 1000 + 2 x crowns + 0.2 x elixir diff + 0.2 x board, one rollout per option).
  hard: label / x / y = the searched choice (as xi_train).
  soft: each step every sampled row draws ONE candidate c with probability softmax(vals[c] / T) over its play
        candidates (WAIT excluded); label / x / y = that candidate (an unbiased sample of the soft cross-entropy).
Batch: (1 - human_share) search rows + human_share rows of cache/hf.npz (battle_hash % 50 != 0), loss = sum of the
two halves' train_big.loss_fn means (as xi_train); with --fl, an EXTRA --fl_share x batch rows of the fli FirstLight rows
(seed % 20 != 0) with loss weight fl_share / (1 - human_share).  Mirror p 0.5 per part, h_var / hand_var zeroed.
Held out: search rows with seed % 20 == 0 (agreement with the search: card, cell within 1, both) and human_val (Hog 2.6,
battle_hash % 50 == 0).  --steps 0 = epochs x train rows / search rows per batch.  lr 1e-4 OneCycle (as xi_train).
--probe: only print data checks and the soft-target entropy for several T, no training.
Saves CKPT_DIR/OUT.pt (default out/xa/ckpt; refuses to overwrite) and out/xa/train/OUT.json.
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
GEN = HERE / "out" / "xi" / "full" / "gen"
KMAX = 6


def to_batch(A, idx, dev, lab=None):
    b = {}
    for k in KEYS:
        if lab is not None and k in lab:
            x = torch.as_tensor(lab[k]).to(dev)
        else:
            x = torch.as_tensor(A[k][idx]).to(dev, non_blocking=True)
        b[k] = x.long() if k in B.INT else (x if k == "hog" else x.float())
    b["h_var"] = torch.zeros_like(b["h_var"])
    b["hand_var"] = torch.zeros_like(b["hand_var"])
    return b


def load_rows(rounds, vocab):
    """Search rows (play choices only) + per-row candidates (slot, x, y, value)."""
    nid = {n: i for i, n in enumerate(vocab)}
    parts, C = [], []
    bad = n_all = 0
    for r in rounds:
        for f in sorted((GEN / r).glob("*/labels.npz")):
            q = dict(np.load(f))
            if "h_card" not in q:
                continue
            logs = [json.loads(l) for l in open(f.parent / "searches.jsonl")]
            n = len(q["label"])
            assert len(logs) == n, "%s: %d rows vs %d searches" % (f, n, len(logs))
            cs = np.full((n, KMAX), -1, np.int64); cx = np.zeros((n, KMAX), np.int64); cy = np.zeros((n, KMAX), np.int64)
            cv = np.full((n, KMAX), -np.inf, np.float64)
            for i, L in enumerate(logs):
                assert L["seat"] == int(q["seat"][i]) and int(L["best"]) == int(q["best"][i]) and abs(L["t"] - float(q["t"][i])) < 0.02, \
                    "%s row %d not aligned with searches.jsonl" % (f, i)
                hand = [int(h) for h in q["hand"][i]]
                for c, (card, x, y) in enumerate(L["cands"][:KMAX]):
                    if nid.get(card) in hand:
                        cs[i, c] = hand.index(nid[card]); cx[i, c] = x; cy[i, c] = y; cv[i, c] = L["vals"][c]
                    else:
                        bad += 1
                lb = int(q["label"][i])
                if lb >= 0:
                    b_ = int(q["best"][i])
                    if not (cs[i, b_] == lb and cx[i, b_] == int(q["x"][i]) and cy[i, b_] == int(q["y"][i])):
                        bad += 1
            q.update({"c_slot": cs, "c_x": cx, "c_y": cy, "c_val": cv,
                      "rnd": np.full(n, int(r[1:]), np.int64)})
            n_all += n
            parts.append(q)
    F = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    keep = F["label"] >= 0
    F = {k: v[keep] for k, v in F.items()}
    return F, n_all, bad


def soft_w(cv, Tt):
    z = np.where(np.isfinite(cv), cv / Tt, -np.inf)
    z = z - z.max(1, keepdims=True)
    w = np.exp(z)
    return w / w.sum(1, keepdims=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--rounds", default="r1,r2,r3")
    p.add_argument("--init", default="pre_v3")
    p.add_argument("--target", default="hard", choices=["hard", "soft"])
    p.add_argument("--T", type=float, default=0.1)
    p.add_argument("--human", default=str(EP / "cache" / "hf.npz"))
    p.add_argument("--fl", default="")
    p.add_argument("--fl_share", type=float, default=0.25)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--epochs", type=float, default=8.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--human_share", type=float, default=0.5)
    p.add_argument("--evals", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--ckpt_dir", default=str(HERE / "out" / "xa" / "ckpt"))
    p.add_argument("--probe", action="store_true")
    a = p.parse_args()
    assert a.out.startswith("xa_"), "xa checkpoints are named xa_*"
    out_pt = Path(a.ckpt_dir) / (a.out + ".pt")
    rep_p = HERE / "out" / "xa" / "train" / (a.out + ".json")
    init_pt = Path(a.init) if a.init.endswith(".pt") else EP / "out" / (a.init + ".pt")
    if not a.probe and (out_pt.exists() or rep_p.exists()):
        sys.exit("refusing to overwrite " + str(out_pt))
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    rs = np.random.default_rng(a.seed)
    ck = torch.load(init_pt, map_location="cpu", weights_only=False)
    assert "bs" not in ck, "init must be a plain event-policy checkpoint (pre_v3 format)"

    t0 = time.time()
    F, n_all, bad = load_rows(a.rounds.split(","), ck["vocab"])
    ho = (F["seed"] % 20) == 0
    f_tr, f_va = np.where(~ho)[0], np.where(ho)[0]
    ncand = np.isfinite(F["c_val"]).sum(1)
    spread = np.nanmax(np.where(np.isfinite(F["c_val"]), F["c_val"], np.nan), 1) - np.nanmin(np.where(np.isfinite(F["c_val"]), F["c_val"], np.nan), 1)
    print("XA data rows %d play (of %d searched) | train %d val %d | rounds %s | misaligned/unmapped %d | cands/row %.2f | "
          "value spread max-min median %.3f mean %.3f | %.0fs" % (
              len(F["label"]), n_all, len(f_tr), len(f_va), {int(r): int((F["rnd"] == r).sum()) for r in np.unique(F["rnd"])},
              bad, ncand.mean(), float(np.median(spread)), float(spread.mean()), time.time() - t0), flush=True)
    for Tt in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
        w = soft_w(F["c_val"], Tt)
        H = -(np.where(w > 0, w * np.log(np.maximum(w, 1e-30)), 0)).sum(1)
        print("XA soft T %.2f: mean entropy %.3f nats (%.2f of log n) | mean weight of searched choice %.3f | mean max weight %.3f" % (
            Tt, H.mean(), float(np.mean(H / np.log(np.maximum(ncand, 2)))), float(w[np.arange(len(w)), F["best"]].mean()),
            float(w.max(1).mean())), flush=True)
    if a.probe:
        return
    W = soft_w(F["c_val"], a.T) if a.target == "soft" else None

    nh = int(round(a.batch * a.human_share))
    nf = a.batch - nh
    steps = a.steps or int(round(a.epochs * len(f_tr) / max(1, nf)))
    ev = max(1, steps // a.evals)
    Hn = np.load(a.human, allow_pickle=False)
    HA = {k: Hn[k] for k in KEYS}
    bh = Hn["battle_hash"]
    h_tr = np.where(bh % 50 != 0)[0]
    h_va = np.where((bh % 50 == 0) & HA["hog"].astype(bool))[0]
    FL = None
    if a.fl:
        Fz = np.load(a.fl, allow_pickle=False)
        FL = {k: Fz[k] for k in KEYS}
        fl_tr = np.where(Fz["seed"] % 20 != 0)[0]
        fl_va = np.where(Fz["seed"] % 20 == 0)[0][:20000]
        n_fl = int(round(a.batch * a.fl_share))
        w_fl = a.fl_share / (1 - a.human_share)
    print("XA train target %s T %s steps %d (epochs %.1f) human %d search %d fl %s | human rows %d" % (
        a.target, a.T if a.target == "soft" else "-", steps, steps * nf / max(1, len(f_tr)), nh, nf,
        (n_fl if FL is not None else 0), len(h_tr)), flush=True)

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
        r = {"search_val": metrics(F, f_va), "human_val": metrics(HA, h_va)}
        for rr in np.unique(F["rnd"]):
            ii = f_va[F["rnd"][f_va] == rr]
            r["search_val_r%d" % rr] = metrics(F, ii)["both"]
        if FL is not None:
            r["fl_val"] = metrics(FL, fl_va)
        return r

    curve = [{"step": 0, **evaluate()}]
    print(json.dumps(curve[-1]), flush=True)
    t1 = time.time()
    for step in range(1, steps + 1):
        fi = f_tr[rs.integers(len(f_tr), size=nf)]
        lab = None
        if W is not None:
            u = rs.random(len(fi))[:, None]
            c = np.minimum((np.cumsum(W[fi], 1) < u).sum(1), KMAX - 1)
            ok = F["c_slot"][fi, c] >= 0                      # guard: fall back to the searched choice
            c = np.where(ok, c, F["best"][fi])
            lab = {"label": F["c_slot"][fi, c], "x": F["c_x"][fi, c], "y": F["c_y"][fi, c]}
        fb = to_batch(F, fi, dev, lab)
        if torch.rand(()) < 0.5:
            fb = T.mirror(fb)
        loss = B.loss_fn(model, fb, margs, dev)
        if nh:
            hi = h_tr[rs.integers(len(h_tr), size=nh)]
            hb = to_batch(HA, hi, dev)
            if torch.rand(()) < 0.5:
                hb = T.mirror(hb)
            loss = loss + B.loss_fn(model, hb, margs, dev)
        if FL is not None:
            li = fl_tr[rs.integers(len(fl_tr), size=n_fl)]
            lb = to_batch(FL, li, dev)
            if torch.rand(()) < 0.5:
                lb = T.mirror(lb)
            loss = loss + w_fl * B.loss_fn(model, lb, margs, dev)
        if not torch.isfinite(loss):
            sys.exit("non-finite loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % ev == 0 or step == steps:
            curve.append({"step": step, "loss": round(float(loss.detach()), 4), **evaluate(), "s": round(time.time() - t1)})
            print(json.dumps(curve[-1]), flush=True)
    args = dict(ck["args"])
    args.update({"name": a.out, "xa_init": a.init, "xa_rounds": a.rounds, "xa_target": a.target, "xa_T": a.T, "xa_steps": steps,
                 "xa_lr": a.lr, "xa_human_share": a.human_share, "xa_fl": a.fl, "xa_fl_share": a.fl_share if a.fl else 0.0,
                 "xa_rows": int(len(F["label"]))})
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()}, "vocab": ck["vocab"], "args": args}, out_pt)
    mem = torch.cuda.max_memory_reserved() / 2**20 if torch.cuda.is_available() else 0
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text(json.dumps({"out": str(out_pt), "rows": int(len(F["label"])), "steps": steps, "curve": curve,
                                 "cuda_max_reserved_mib": round(mem), "args": vars(a)}))
    print("XA_TRAIN_DONE", out_pt, "steps", steps, "cuda max reserved MiB", round(mem), flush=True)


if __name__ == "__main__":
    main()
