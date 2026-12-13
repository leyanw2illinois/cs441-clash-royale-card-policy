"""xt (2026-12-09): fine-tune the timing model (t_pre_bin_kin_init, binary "play within 0.5 s" head) on the xi search's
play / WAIT choices, half of every batch from the human timing corpus as a leash (NEW file; train_t is only imported).

  python xt_train.py --out NAME [--rounds r1,r2] [--lr 3e-5] [--steps 1500] [--tol 0.003] [--ckpt_dir DIR]

Data
  search rows : out/xi/full/gen/<round>/*/labels.npz (every searched decision = a state where p_play >= tau and a card
                was affordable).  y = 1 if the search played (kept or another card), 0 if it chose WAIT.  Held out:
                seed % 20 == 0 (as xi_train).
  human rows  : event_policy/cache/hf_t.npz, y = (tbin == 0).  Train: battle_hash % 50 != 0; held out: battle_hash % 50
                == 0 and Hog 2.6 (train_t pretrain's hold-out), capped at 60k rows.
Loss
  human : BCE(logit, y)                      (train_t's binary loss, unchanged)
  search (--xloss bce):   BCE(logit - logit(tau), y): the label is a decision AT THE PLAY THRESHOLD tau (0.055).
  search (--xloss hinge, default): play rows relu(logit(tau) + m - logit), WAIT rows relu(logit - logit(tau) + m): only
         the decision at tau is trained; play rows already above the threshold give no gradient (no upward push), so the
         search rows can only move searched states from play to WAIT (and keep play states from dropping below tau).
Input = bs_policy.SAVE_KEYS only, h_var / hand_var zeroed, nlab / tbin zero (exactly the live input); h_x mirror with
probability 1/2 per batch (train_t).  AdamW, warmup 5 %, cosine; eval every --eval_every steps.
Selection: lowest held-out search loss among evals whose held-out human logloss <= base + --tol (step 0 = the base model
always qualifies).  Writes DIR/NAME.pt ({state, vocab, args} like train_t, loadable by live_policy.load_timing_model)
and out/xt/train/NAME.json; refuses to overwrite.
"""
import argparse
import json
import math
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
EP = Path.home() / "katacr-reproduction" / "event_policy"
sys.path.insert(0, str(EP))
from train_t import TimingNet, mirror      # noqa: E402

KEYS = ("h_card", "h_who", "h_var", "h_age", "h_agef", "h_x", "h_y", "h_rank", "hand", "hand_var", "next", "ctx", "hog")
FLOATS = ("h_agef", "ctx")
GEN = HERE / "out" / "xi" / "full" / "gen"


def to_batch(D, idx, dev):
    b = {}
    for k in KEYS:
        x = torch.as_tensor(D[k][idx]).to(dev, non_blocking=True)
        b[k] = x if k == "hog" else (x.float() if k in FLOATS else x.long())
    b["h_var"] = torch.zeros_like(b["h_var"])
    b["hand_var"] = torch.zeros_like(b["hand_var"])
    n = len(idx)
    b["nlab"] = torch.zeros(n, dtype=torch.long, device=dev)
    b["tbin"] = b["nlab"]
    return b


def load_search(rounds):
    parts, ys, seeds, grp, t = {k: [] for k in KEYS}, [], [], [], []
    for r in rounds:
        for f in sorted((GEN / r).glob("*/labels.npz")):
            L = np.load(f)
            for k in KEYS:
                parts[k].append(L[k])
            ys.append((L["label"] >= 0).astype(np.float32))
            seeds.append(L["seed"]); grp.append(L["group"]); t.append(L["t"])
    D = {k: np.concatenate(v) for k, v in parts.items()}
    return D, np.concatenate(ys), np.concatenate(seeds), np.concatenate(grp), np.concatenate(t)


@torch.no_grad()
def logits_of(model, D, idx, dev, bs=4096):
    model.eval()
    out = []
    for s in range(0, len(idx), bs):
        out.append(model(to_batch(D, idx[s:s + bs], dev))[0].squeeze(-1).float().cpu())
    model.train()
    return torch.cat(out).numpy()


def xloss(z, y, zt, kind, m):
    """z, y torch tensors; search-row loss (mean)."""
    if kind == "bce":
        return F.binary_cross_entropy_with_logits(z - zt, y)
    return torch.where(y > 0.5, F.relu(zt + m - z), F.relu(z - zt + m)).mean()


def bce(z, y):
    z = torch.as_tensor(z, dtype=torch.float64)
    return float(F.binary_cross_entropy_with_logits(z, torch.as_tensor(y, dtype=torch.float64)))


def evaluate(model, S, ys, sva, H, yh, hva, dev, zt, kind="bce", m=0.25):
    zs = logits_of(model, S, sva, dev)
    zh = logits_of(model, H, hva, dev)
    play_s = zs >= zt
    wr, pr = float(play_s[ys[sva] < 0.5].mean()), float(play_s[ys[sva] > 0.5].mean())
    return {"search_val": round(float(xloss(torch.as_tensor(zs, dtype=torch.float64), torch.as_tensor(ys[sva], dtype=torch.float64), zt, kind, m)), 5),
            "search_val_bce": round(bce(zs - zt, ys[sva]), 5), "search_val_balacc": round(0.5 * (1 - wr + pr), 4),
            "search_val_acc": round(float((play_s == (ys[sva] > 0.5)).mean()), 4),
            "search_val_playrate_on_WAIT": round(float(play_s[ys[sva] < 0.5].mean()), 4),
            "search_val_playrate_on_PLAY": round(float(play_s[ys[sva] > 0.5].mean()), 4),
            "human_val": round(bce(zh, yh[hva]), 5),
            "human_val_above_tau": round(float((zh >= zt).mean()), 4)}


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--out", required=True)
    p.add_argument("--init", default=str(EP / "out" / "t_pre_bin_kin_init.pt"))
    p.add_argument("--rounds", default="r1,r2")
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--tau", type=float, default=0.055)
    p.add_argument("--tol", type=float, default=0.003)
    p.add_argument("--xloss", default="hinge", choices=["hinge", "bce"])
    p.add_argument("--margin", type=float, default=0.25)
    p.add_argument("--select", default="rule", choices=["rule", "last"], help="last = keep the final step (no leash rule)")
    p.add_argument("--eval_every", type=int, default=100)
    p.add_argument("--hval_cap", type=int, default=60000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt_dir", default=str(HERE / "out" / "xt" / "ckpt"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    assert a.out.startswith("xt_"), "out name must start with xt_"
    ck_path = Path(a.ckpt_dir) / (a.out + ".pt")
    rep = HERE / "out" / "xt" / "train" / (a.out + ".json")
    assert not ck_path.exists() and not rep.exists(), "refusing to overwrite %s" % ck_path
    rep.parent.mkdir(parents=True, exist_ok=True)
    ck_path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device(a.device)
    t0 = time.time()

    S, ys, sseed, sgrp, st = load_search(a.rounds.split(","))
    sva = np.where(sseed % 20 == 0)[0]
    str_ = np.where(sseed % 20 != 0)[0]
    Hz = np.load(EP / "cache" / "hf_t.npz")
    H = {k: Hz[k] for k in KEYS}
    yh = (Hz["tbin"] == 0).astype(np.float32)
    bh = Hz["battle_hash"]
    hva = np.where((bh % 50 == 0) & H["hog"].astype(bool))[0]
    if len(hva) > a.hval_cap:
        hva = np.sort(rng.choice(hva, a.hval_cap, replace=False))
    htr = np.where(bh % 50 != 0)[0]
    print("XT data search train %d val %d (WAIT share %.3f / %.3f; mirror %d fl %d) | human train %d val %d (play %.3f) | %.0fs" % (
        len(str_), len(sva), 1 - ys[str_].mean(), 1 - ys[sva].mean(), int((sgrp == 0).sum()), int((sgrp == 1).sum()),
        len(htr), len(hva), yh[hva].mean(), time.time() - t0), flush=True)

    ck = torch.load(a.init, map_location="cpu", weights_only=False)
    model = TimingNet(ck["vocab"], Namespace(**ck["args"])).to(dev)
    model.load_state_dict(ck["state"])
    assert model.mode == "bin", "xt expects the binary timing head"
    zt = math.log(a.tau / (1 - a.tau))
    base = evaluate(model, S, ys, sva, H, yh, hva, dev, zt, a.xloss, a.margin)
    print("XT eval step 0", json.dumps(base), flush=True)
    best = (base["search_val"], 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, base)
    hist = [{"step": 0, **base}]
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    warm = max(1, int(0.05 * a.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    half = a.batch // 2
    model.train()
    for step in range(1, a.steps + 1):
        i_s = str_[rng.integers(len(str_), size=half)]
        i_h = np.sort(htr[rng.integers(len(htr), size=a.batch - half)])
        bs, bh_ = to_batch(S, i_s, dev), to_batch(H, i_h, dev)
        if rng.random() < 0.5:
            bs, bh_ = mirror(bs), mirror(bh_)
        zs = model(bs)[0].squeeze(-1)
        zh = model(bh_)[0].squeeze(-1)
        l_s = xloss(zs, torch.as_tensor(ys[i_s], device=dev), zt, a.xloss, a.margin)
        l_h = F.binary_cross_entropy_with_logits(zh, torch.as_tensor(yh[i_h], device=dev))
        loss = 0.5 * (l_s + l_h)
        if not torch.isfinite(loss):
            raise SystemExit("non-finite loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            ev = evaluate(model, S, ys, sva, H, yh, hva, dev, zt, a.xloss, a.margin)
            hist.append({"step": step, "train_search": round(float(l_s), 4), "train_human": round(float(l_h), 4), **ev})
            ok = ev["human_val"] <= base["human_val"] + a.tol
            if (ok and ev["search_val"] < best[0]) or (a.select == "last" and step == a.steps):
                best = (ev["search_val"], step, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ev)
            print("XT eval step %d %s %s (%.0fs)" % (step, json.dumps(ev), "ok" if ok else "human-leash-violated",
                                                    time.time() - t0), flush=True)
    args = dict(ck["args"])
    args.update({"xt_init": str(a.init), "xt_rounds": a.rounds, "xt_lr": a.lr, "xt_steps": a.steps, "xt_best_step": best[1],
                 "xt_tau": a.tau, "xt_tol": a.tol, "xt_xloss": a.xloss, "xt_margin": a.margin, "xt_select": a.select})
    torch.save({"state": best[2], "vocab": ck["vocab"], "args": args, "best_step": best[1]}, ck_path)
    mem = round(torch.cuda.max_memory_reserved() / 2 ** 20) if torch.cuda.is_available() else 0
    rep.write_text(json.dumps({"out": str(ck_path), "args": vars(a), "base": base, "best_step": best[1], "best": best[3],
                               "history": hist, "cuda_max_reserved_mib": mem, "wall_s": round(time.time() - t0, 1)}))
    print("XT_TRAIN_DONE %s best_step %d best %s base %s cuda MiB %d" % (ck_path, best[1], json.dumps(best[3]),
                                                                        json.dumps(base), mem), flush=True)


if __name__ == "__main__":
    main()
