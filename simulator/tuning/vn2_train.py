"""vn2 (2026-12-10) steps 2-3: sanity model and fixed value net (NEW file).

  python vn2_train.py --out vn2_mlp --model mlp            # sanity: hand features only (vn2_common.feats)
  python vn2_train.py --out vn2_v2 --model v2              # frozen xi_r1 trunk embedding + hand features
  python vn2_train.py --out vn2_v2f --model v2f            # same, trunk fine-tuned (lr 2e-5, L-R mirror aug)

All models predict a residual on the fitted baseline (final G ~ a + b G_so_far per group (FL / mirror) and time
bucket, fit on the train split) plus W/D/L; opponent-is-FL flag is an input.  Splits by game seed: % 10 == 0 report
(held out, only used for the table), == 1 early-stopping validation, rest train.  Early stopping on validation MSE.
Data: out/vn2/gen/* (+ out/vn2/genx/* extra mirror games if present).  Writes out/vn2/ckpt/OUT.pt, OUT_report.json,
pred_rep_OUT.npy and appends to out/vn2/summary_a2.txt."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vn_train as VT          # noqa: E402
import vn2_common as C         # noqa: E402

O = HERE / "out" / "vn2"


def load_data(gen):
    parts = [VT.load_all(gen)]
    if Path(gen) == O / "gen" and any((O / "genx").glob("*/vn_done.json")):
        parts.append(VT.load_all(O / "genx"))
    A = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    tw = A["towers"].astype(np.float32)
    A["F"], A["gso"] = C.feats(tw[:, :6], A["ctx"][:, 5] * 10, A["ctx"][:, 6] * 10, A["t"], A["grp"], tw[:, 10:18])
    A["y"] = np.clip(A["G"], -8, 8).astype(np.float32)
    return A


class Head(nn.Module):
    def __init__(self, nin, drop=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(nin, 256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, 256), nn.GELU(),
                                 nn.Dropout(drop), nn.Linear(256, 4))

    def forward(self, x):
        o = self.net(x)
        return 4.0 * o[:, 0], o[:, 1:]


class Leaf(nn.Module):
    """model in {mlp, v2, v2f}; forward(b or None, F (n, NF), base (n,)) -> (V in G units, wdl logits)."""

    def __init__(self, model, trunk=None, d=0, edrop=0.2):
        super().__init__()
        self.model, self.trunk = model, trunk
        self.ln = nn.LayerNorm(3 * d) if model != "mlp" else None
        self.edrop = nn.Dropout(edrop)
        self.head = Head(C.NF + (3 * d if model != "mlp" else 0))

    def embed(self, b):
        g, hand = self.trunk.encode(b)
        return torch.cat([g, hand.mean(1), hand.max(1).values], -1).float()

    def forward(self, b, Fx, base, emb=None):
        z = [Fx]
        if self.model != "mlp":
            e = emb if emb is not None else self.embed(b)
            z.insert(0, self.edrop(self.ln(e)))
        v, wl = self.head(torch.cat(z, -1))
        return base + v, wl


def mirror_F(Fx):
    Fx = Fx.clone()
    Fx[:, [0, 1, 3, 4]] = Fx[:, [1, 0, 4, 3]]
    return Fx


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True, choices=["mlp", "v2", "v2f"])
    ap.add_argument("--init", default=str(VT.EP / "out" / "xi_r1.pt"))
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gen", default=str(O / "gen"))
    ap.add_argument("--summary", default="summary_a2.txt")
    ap.add_argument("--split", default="mod", choices=["mod", "hash"])   # hash: split decoupled from the mirror deck
    a = ap.parse_args()
    assert a.out.startswith("vn2_")
    (O / "ckpt").mkdir(parents=True, exist_ok=True)
    ck_path = O / "ckpt" / (a.out + ".pt")
    assert not ck_path.exists(), "refusing to overwrite"
    dev = torch.device("cuda")
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    t0 = time.time()
    A = load_data(a.gen)
    n = len(A["y"])
    sm = A["seed"] % 10 if a.split == "mod" else ((A["seed"].astype(np.int64) * 2654435761) % 4294967296) % 10
    rep, val, tr = np.where(sm == 0)[0], np.where(sm == 1)[0], np.where(sm >= 2)[0]
    coef = C.fit_base(A["grp"][tr], A["t"][tr], A["gso"][tr], A["y"][tr])
    base = C.base_pred(coef, A["grp"], A["t"], A["gso"]).astype(np.float32)
    ng = {gn: len(set(zip(A["seed"][A["grp"] == gv].tolist(), A["seat"][A["grp"] == gv].tolist())))
          for gn, gv in (("FL", 1), ("mirror", 0))}
    print("VN2 rows %d train %d val %d rep %d | seat-games %s | %.0fs" % (n, len(tr), len(val), len(rep), ng, time.time() - t0), flush=True)
    d = 0
    trunk = None
    if a.model != "mlp":
        trunk, _ = VT.load_model(a.init, dev)
        d = int(torch.load(a.init, map_location="cpu", weights_only=False)["args"]["d"])
    model = Leaf(a.model, trunk, d).to(dev)
    Fg = torch.as_tensor(A["F"], device=dev)
    yg = torch.as_tensor(A["y"], device=dev)
    bg = torch.as_tensor(base, device=dev)
    wg = torch.as_tensor(A["wdl"], device=dev)
    E = None
    if a.model == "v2":
        trunk.eval()
        for p_ in trunk.parameters():
            p_.requires_grad_(False)
        es = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, n, 4096):
                es.append(model.embed(VT.to_batch(A, np.arange(s, min(n, s + 4096)), dev)).half())
        E = torch.cat(es)
        print("VN2 embeddings %s (%.0fs)" % (tuple(E.shape), time.time() - t0), flush=True)
    if a.model == "v2f":
        params = [{"params": model.trunk.parameters(), "lr": 2e-5},
                  {"params": [p_ for nm, p_ in model.named_parameters() if not nm.startswith("trunk.")], "lr": 5e-4}]
        max_steps, every, pat = a.max_steps or 4000, 250, 4
    else:
        params = [{"params": [p_ for nm, p_ in model.named_parameters() if not nm.startswith("trunk.")], "lr": 1e-3}]
        max_steps, every, pat = a.max_steps or 30000, 250, 12
    opt = torch.optim.AdamW(params, weight_decay=1e-2)

    def run(idx, train=False):
        ii = torch.as_tensor(idx, device=dev)
        Fx = Fg[ii]
        b = None
        emb = None
        if a.model == "v2":
            emb = E[ii].float()
        elif a.model == "v2f":
            b = VT.to_batch(A, idx, dev)
        if train and a.model == "v2f" and rng.random() < 0.5:
            b = VT.T.mirror(b); Fx = mirror_F(Fx)
        elif train and a.model == "mlp" and rng.random() < 0.5:
            Fx = mirror_F(Fx)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.model == "v2f"):
            return model(b, Fx, bg[ii], emb)

    @torch.no_grad()
    def predict(idx):
        model.eval()
        out = [run(idx[s:s + 4096])[0].float().cpu().numpy() for s in range(0, len(idx), 4096)]
        model.train()
        if a.model == "v2" and trunk is not None:
            trunk.eval()
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    best, best_state, bad, curve = 1e9, None, 0, []
    model.train()
    if a.model == "v2":
        trunk.eval()
    for step in range(1, max_steps + 1):
        idx = tr[rng.integers(len(tr), size=a.batch)]
        v, wl = run(idx, train=True)
        ii = torch.as_tensor(idx, device=dev)
        loss = F.mse_loss(v.float() / 4.0, yg[ii] / 4.0) + 0.25 * F.cross_entropy(wl.float(), wg[ii])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % every == 0:
            pv = predict(val)
            mv = float(np.mean((A["y"][val] - pv) ** 2))
            curve.append((step, round(float(loss), 4), round(mv, 4)))
            if mv < best - 1e-4:
                best, bad = mv, 0
                best_state = {k: v_.detach().cpu().clone() for k, v_ in model.state_dict().items()}
            else:
                bad += 1
            if step % (every * 4) == 0:
                print("VN2 step %d loss %.4f val mse %.4f best %.4f (%.0fs)" % (step, float(loss), mv, best, time.time() - t0), flush=True)
            if bad >= pat:
                break
    model.load_state_dict(best_state)
    torch.save({"model": a.model, "state": best_state, "coef": coef.tolist(), "init": a.init, "d": d, "nf": C.NF}, ck_path)
    # ---- report
    P = {nm: predict(ix) for nm, ix in (("val", val), ("rep", rep))}
    trs = tr[rng.choice(len(tr), min(len(tr), 30000), replace=False)]
    P["train"] = predict(trs)
    np.save(O / ("pred_rep_%s.npy" % a.out), P["rep"])
    sanity = None
    sp = O / ("pred_rep_vn2_mlp%s.npy" % ("_h" if a.split == "hash" else ""))
    if not a.out.startswith("vn2_mlp") and sp.is_file():
        sanity = np.load(sp)
    y, t, gs = A["y"], A["t"], A["gso"]
    rep_j = {"out": str(ck_path), "model": a.model, "rows": n, "seat_games": ng, "curve": curve, "best_val_mse": best,
             "fit": {}, "table": {}}
    L = ["%s (model %s, split %s)  rows %d, seat-games %s, early stop at %d steps (best val MSE %.3f)" % (
        a.out, a.model, a.split, n, ng, curve[-1][0] if curve else 0, best)]
    for gn, gv in (("FL", 1), ("mirror", 0)):
        q = []
        for nm, ix in (("train", trs), ("val", val), ("rep", rep)):
            k = A["grp"][ix] == gv
            mse = float(np.mean((y[ix][k] - P[nm][k]) ** 2))
            q.append("%s %.2f" % (nm, mse))
            rep_j["fit"]["%s %s" % (gn, nm)] = mse
        L.append("  fit %s: MSE %s" % (gn, ", ".join(q)))
    k60 = (A["grp"][val] == 1) & (t[val] >= 60) & (t[val] < 180)
    rep_j["val_fl_60_180_mse"] = float(np.mean((y[val][k60] - P["val"][k60]) ** 2))
    L.append("  val FL 60-180 MSE %.3f (model selection)" % rep_j["val_fl_60_180_mse"])
    L.append("  report split: group bucket n games | V corr mse | G-so-far corr mse | fitted corr mse | dMSE V-fitted [95% CI]" +
             (" | sanity mse, dMSE V-sanity [95% CI]" if sanity is not None else ""))
    go = {}
    for gn, gv in (("FL", 1), ("mirror", 0)):
        for bi, (lo, hi, bn) in enumerate(C.BUCKETS):
            km = (A["grp"][rep] == gv) & (t[rep] >= lo) & (t[rep] < hi)
            ix = rep[km]
            if len(ix) < 10:
                continue
            yy, pv, fit, g0 = y[ix], P["rep"][km], base[ix], gs[ix]
            seeds = A["seed"][ix] * 2 + A["seat"][ix]
            us = np.unique(seeds)
            by = {s: np.where(seeds == s)[0] for s in us}
            cmp = [("fitted", fit)] + ([("sanity", sanity[km])] if sanity is not None else [])
            cis = {}
            for nm, ref in cmp:
                bs = []
                for _ in range(500):
                    pk = np.concatenate([by[s] for s in rng.choice(us, len(us))])
                    bs.append(np.mean((yy[pk] - pv[pk]) ** 2) - np.mean((yy[pk] - ref[pk]) ** 2))
                cis[nm] = (float(np.mean((yy - pv) ** 2) - np.mean((yy - ref) ** 2)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
            row = {"n": int(len(ix)), "games": int(len(us)), "V": [corr(yy, pv), float(np.mean((yy - pv) ** 2))],
                   "gso": [corr(yy, g0), float(np.mean((yy - g0) ** 2))], "fitted": [corr(yy, fit), float(np.mean((yy - fit) ** 2))],
                   "ci": cis}
            if sanity is not None:
                row["sanity"] = [corr(yy, sanity[km]), float(np.mean((yy - sanity[km]) ** 2))]
            rep_j["table"]["%s %s" % (gn, bn)] = row
            s = "  %s %s %d %d | %.3f %.3f | %.3f %.3f | %.3f %.3f | %+.3f [%+.3f, %+.3f]" % (
                gn, bn, len(ix), len(us), row["V"][0], row["V"][1], row["gso"][0], row["gso"][1], row["fitted"][0],
                row["fitted"][1], *cis["fitted"])
            if sanity is not None:
                s += " | %.3f, %+.3f [%+.3f, %+.3f]" % (row["sanity"][1], *cis["sanity"])
            L.append(s)
            if gn == "FL" and bn in ("60-120", "120-180"):
                go[bn] = cis["fitted"][2] < 0 and row["V"][0] > row["fitted"][0]
    rep_j["go"] = bool(go) and all(go.values())
    L.append("  GO vs fitted (FL 60-120 and 120-180: dMSE CI below 0 and higher corr): %s" % rep_j["go"])
    (O / (a.out + "_report.json")).write_text(json.dumps(rep_j, indent=1))
    with open(O / a.summary, "a") as f:
        f.write("\n".join(L) + "\n\n")
    print("\n".join(L), flush=True)
    print("VN2_TRAIN_DONE", ck_path, "go", rep_j["go"], flush=True)


if __name__ == "__main__":
    main()
