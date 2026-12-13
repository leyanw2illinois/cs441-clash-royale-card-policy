"""vn (2026-12-10) stage A: value net V(state) on traced games + held-out report (NEW file).

  python vn_train.py --out vn_v1 [--towers 1] [--steps 4000] [--init EP/out/xi_r1.pt]

Rows: out/vn/gen/*/rows.npz (vn_gen.py), outcome joined from each run's games.jsonl (seat frame).  Target: final G
from the row's seat ((own - enemy tower HP) / 1000 + 2 x crown diff, clipped to [-8, 8]) and win / draw / loss.
Input: the xi_r1 model input (SAVE_KEYS, h_var / hand_var zeroed) through a COPY of the xi_r1 trunk (encode), plus with
--towers 1 ten tower features of the current tick (own / enemy L, R, K hp / max, crowns / 3, G so far / 8).  Head:
MLP -> G / 4 (MSE) and W/D/L logits (CE).  Left-right mirror p 0.5 (towers L <-> R swapped).  Split: game seed % 10 ==
0 held out.  Report (held-out, FL and mirror separately, buckets 0-60, 60-120, 120-180, OT): corr and MSE of V vs final
G, of the baseline "G so far" and of that baseline fitted per bucket by linear regression on the train rows (final G ~
a + b G_so_far); paired bootstrap (by game, 300) 95 % CI of MSE(V) - MSE(fitted).  Saves out/vn/ckpt/OUT.pt (never
event_policy/out), out/vn/OUT_report.json and appends the table to out/vn/summary_a.txt."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EP = Path.home() / "katacr-reproduction" / "event_policy"
sys.path.insert(0, str(EP))
import train as T                     # noqa: E402  (mirror)
from eval_external import load_model  # noqa: E402

HERE = Path(__file__).resolve().parent
O = HERE / "out" / "vn"
KEYS = ("h_card", "h_who", "h_var", "h_age", "h_agef", "h_x", "h_y", "h_rank", "hand", "hand_var", "next", "ctx", "hog")
INTK = ("h_card", "h_who", "h_var", "h_age", "h_x", "h_y", "h_rank", "hand", "hand_var", "next")
PMAX, KMAX = 3052.0, 4824.0
BUCKETS = ((0, 60, "0-60"), (60, 120, "60-120"), (120, 180, "120-180"), (180, 1e9, "OT"))


def crowns(l, r, k):
    return 3 if k <= 0 else int(l <= 0) + int(r <= 0)


def gso(tw):
    """G so far from a towers row (own L R K, enemy L R K, ...) in the seat frame."""
    own, en = np.maximum(tw[:, 0:3], 0), np.maximum(tw[:, 3:6], 0)
    co = np.array([crowns(*x) for x in tw[:, 0:3]]); ce = np.array([crowns(*x) for x in tw[:, 3:6]])
    return (own.sum(1) - en.sum(1)) / 1000.0 + 2.0 * (ce - co), co, ce


def tower_feats(tw):
    g, co, ce = gso(tw)
    m = np.array([PMAX, PMAX, KMAX, PMAX, PMAX, KMAX], np.float32)
    f = np.concatenate([np.clip(tw[:, 0:6] / m, 0, 1), (co / 3.0)[:, None], (ce / 3.0)[:, None], (g / 8.0)[:, None],
                        np.ones((len(tw), 1))], 1)
    return f.astype(np.float32)


def outcome(g, seat):
    te = g["towers_end"]
    G = (te["own_left_hp"] + te["own_right_hp"] + te["own_king_hp"] - te["enemy_left_hp"] - te["enemy_right_hp"]
         - te["enemy_king_hp"]) / 1000.0 + 2.0 * (g["crowns_for"] - g["crowns_against"])
    w = g["winner"]
    r = 0 if w == 0 else (2 if w == 1 else 1)          # 0 win 1 draw 2 loss, seat-0 frame
    if seat == 1:
        G, r = -G, 2 - r
    return G, r


def load_all(gen):
    parts = []
    for d in sorted(Path(gen).glob("*/vn_done.json")):
        d = d.parent
        q = dict(np.load(d / "rows.npz"))
        res = {}
        for line in open(d / "games.jsonl"):
            g = json.loads(line)
            if not g.get("fault"):
                res[int(g["seed"])] = g
        keep = np.array([int(s) in res for s in q["seed"]])
        q = {k: v[keep] for k, v in q.items()}
        Gf, R = zip(*[outcome(res[int(s)], int(st)) for s, st in zip(q["seed"], q["seat"])]) if len(q["seed"]) else ((), ())
        q["G"] = np.array(Gf, np.float32); q["wdl"] = np.array(R, np.int64)
        q["grp"] = np.full(len(q["G"]), 1 if d.name.startswith("f") else 0, np.int64)
        parts.append(q)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


class VNet(nn.Module):
    def __init__(self, trunk, d, towers):
        super().__init__()
        self.trunk, self.towers = trunk, towers
        nin = 3 * d + (10 if towers else 0)
        self.head = nn.Sequential(nn.Linear(nin, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 4))

    def forward(self, b, tf):
        g, hand = self.trunk.encode(b)
        z = [g, hand.mean(1), hand.max(1).values]
        if self.towers:
            z.append(tf)
        o = self.head(torch.cat(z, -1).float())
        return 4.0 * o[:, 0], o[:, 1:]


def to_batch(A, idx, dev):
    b = {}
    for k in KEYS:
        x = torch.as_tensor(A[k][idx]).to(dev)
        b[k] = x.long() if k in INTK else (x if k == "hog" else x.float())
    b["h_var"] = torch.zeros_like(b["h_var"]); b["hand_var"] = torch.zeros_like(b["hand_var"])
    n = len(idx)
    for k in ("label", "x", "y", "nlab", "tbin"):
        b[k] = torch.zeros(n, dtype=torch.long, device=dev)
    return b


def mirror_tf(tf):
    tf = tf.clone()
    tf[:, [0, 1, 3, 4]] = tf[:, [1, 0, 4, 3]]
    return tf


@torch.no_grad()
def predict(model, A, TF, idx, dev):
    model.eval()
    out = []
    for s in range(0, len(idx), 4096):
        ii = idx[s:s + 4096]
        out.append(model(to_batch(A, ii, dev), torch.as_tensor(TF[ii], device=dev))[0].float().cpu().numpy())
    model.train()
    return np.concatenate(out)


def stats(y, p):
    if len(y) < 3:
        return None
    return {"n": int(len(y)), "corr": round(float(np.corrcoef(y, p)[0, 1]), 4), "mse": round(float(np.mean((y - p) ** 2)), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--towers", type=int, default=1)
    ap.add_argument("--init", default=str(EP / "out" / "xi_r1.pt"))
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gen", default=str(O / "gen"))
    ap.add_argument("--summary", default="summary_a.txt")
    a = ap.parse_args()
    assert a.out.startswith("vn_")
    ck_path = O / "ckpt" / (a.out + ".pt")
    assert not ck_path.exists(), "refusing to overwrite"
    (O / "ckpt").mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    t0 = time.time()
    A = load_all(a.gen)
    TF = tower_feats(A["towers"].astype(np.float32))
    Gc = np.clip(A["G"], -8, 8).astype(np.float32)
    ho = (A["seed"] % 10) == 0
    tr, va = np.where(~ho)[0], np.where(ho)[0]
    print("VN data rows %d (fl %d mirror %d) games %d | train %d val %d | %.0fs" % (
        len(Gc), int((A["grp"] == 1).sum()), int((A["grp"] == 0).sum()), len(set(zip(A["seed"].tolist(), A["grp"].tolist()))),
        len(tr), len(va), time.time() - t0), flush=True)
    trunk, _ = load_model(a.init, dev)
    d = int(torch.load(a.init, map_location="cpu", weights_only=False)["args"]["d"])
    model = VNet(trunk, d, bool(a.towers)).to(dev)
    with torch.no_grad():
        model(to_batch(A, tr[:4], dev), torch.as_tensor(TF[tr[:4]], device=dev))
    opt = torch.optim.AdamW([{"params": model.trunk.parameters(), "lr": a.lr}, {"params": model.head.parameters(), "lr": 5 * a.lr}],
                            weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, 5 * a.lr], total_steps=a.steps, pct_start=0.05)
    model.train()
    for step in range(1, a.steps + 1):
        ii = tr[rng.integers(len(tr), size=a.batch)]
        b = to_batch(A, ii, dev)
        tf = torch.as_tensor(TF[ii], device=dev)
        if rng.random() < 0.5:
            b = T.mirror(b); tf = mirror_tf(tf)
        v, wl = model(b, tf)
        loss = F.mse_loss(v / 4.0, torch.as_tensor(Gc[ii], device=dev) / 4.0) + F.cross_entropy(wl, torch.as_tensor(A["wdl"][ii], device=dev))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step % 500 == 0 or step == a.steps:
            pv = predict(model, A, TF, va[:20000], dev)
            print("VN step %d loss %.4f val corr %.4f mse %.4f (%.0fs)" % (step, float(loss), np.corrcoef(Gc[va[:20000]], pv)[0, 1],
                                                                        np.mean((Gc[va[:20000]] - pv) ** 2), time.time() - t0), flush=True)
    torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()}, "init": a.init, "towers": int(a.towers), "d": d,
                "pmax": PMAX, "kmax": KMAX}, ck_path)
    # ---- report
    pv = predict(model, A, TF, va, dev)
    gs, _, _ = gso(A["towers"].astype(np.float32))
    t = A["t"].astype(np.float64)
    rep = {"out": str(ck_path), "towers": a.towers, "rows": int(len(Gc)), "val_rows": int(len(va)), "table": {}}
    lines = ["%s (towers %d)  held-out games seed %% 10 == 0" % (a.out, a.towers),
             "group bucket n | V corr mse | G-so-far corr mse | fitted corr mse | dMSE V-fitted [95% CI]"]
    go = {}
    for gname, gv in (("FL", 1), ("mirror", 0)):
        for lo, hi, bn in BUCKETS:
            mtr = tr[(A["grp"][tr] == gv) & (t[tr] >= lo) & (t[tr] < hi)]
            mva_mask = (A["grp"][va] == gv) & (t[va] >= lo) & (t[va] < hi)
            mva = va[mva_mask]
            if len(mtr) < 10 or len(mva) < 10:
                continue
            X = np.stack([np.ones(len(mtr)), gs[mtr]], 1)
            coef = np.linalg.lstsq(X, Gc[mtr], rcond=None)[0]
            fit = coef[0] + coef[1] * gs[mva]
            y, p = Gc[mva], pv[mva_mask]
            sv, sb, sf = stats(y, p), stats(y, gs[mva]), stats(y, fit)
            seeds = A["seed"][mva]
            us = np.unique(seeds)
            idx_by = {s: np.where(seeds == s)[0] for s in us}
            bs = []
            for _ in range(300):
                pick = np.concatenate([idx_by[s] for s in rng.choice(us, len(us))])
                bs.append(np.mean((y[pick] - p[pick]) ** 2) - np.mean((y[pick] - fit[pick]) ** 2))
            dm = float(np.mean((y - p) ** 2) - np.mean((y - fit) ** 2))
            ci = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
            rep["table"]["%s %s" % (gname, bn)] = {"V": sv, "gso": sb, "fitted": sf, "coef": [float(c) for c in coef],
                                                   "dmse": round(dm, 4), "ci": [round(ci[0], 4), round(ci[1], 4)], "games": int(len(us))}
            lines.append("%s %s %d | %.3f %.3f | %.3f %.3f | %.3f %.3f | %+.3f [%+.3f, %+.3f]" % (
                gname, bn, len(mva), sv["corr"], sv["mse"], sb["corr"], sb["mse"], sf["corr"], sf["mse"], dm, ci[0], ci[1]))
            if gname == "FL" and bn in ("60-120", "120-180"):
                go[bn] = ci[1] < 0 and sv["corr"] > sf["corr"]
    rep["go"] = bool(go) and all(go.values())
    lines.append("GO (FL 60-120 and 120-180: MSE(V) < MSE(fitted) with the 95%% CI below 0, and higher corr): %s" % rep["go"])
    (O / (a.out + "_report.json")).write_text(json.dumps(rep, indent=1))
    with open(O / a.summary, "a") as f:
        f.write("\n".join(lines) + "\n\n")
    print("\n".join(lines), flush=True)
    print("VN_TRAIN_DONE", ck_path, "go", rep["go"], flush=True)


if __name__ == "__main__":
    main()
