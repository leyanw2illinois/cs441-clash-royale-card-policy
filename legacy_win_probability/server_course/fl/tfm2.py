"""Small Transformer over decks + event sequence. One model for all cutoffs (cutoff sampled per example).
Perspective augmentation + reconciliation as in the course code. Epoch chosen on corpus val log loss at 60 s.
Usage: tfm.py [SUBSAMPLE] [EPOCHS]"""
import json
import math
import os
import pickle
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from common import CACHE, FL, base_card
GRID = list(range(0, 241, 15))
HEAD = [0, 30, 60, 90, 120, 180, 240]
CUTOFFS = GRID
from evalx import metrics

SUB = int(sys.argv[1]) if len(sys.argv) > 1 else 0
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 30
PATIENCE = 4
TAG = "_smoke" if SUB else ""
MAXE, MAXT = 224, 240.0
torch.manual_seed(0)
torch.set_num_threads(2)
dev = "cuda"
t0 = time.time()
D = pickle.load(open(CACHE / "corpus.pkl", "rb"))
B, split = D["battles"], D["split"]
idx = {s: np.where(split == k)[0] for k, s in enumerate(["train", "val", "test"])}
if SUB:
    rng = np.random.default_rng(0)
    idx = {s: rng.choice(v, min(len(v), SUB if s == "train" else SUB // 5), replace=False) for s, v in idx.items()}
TESTS = pickle.load(open(CACHE / "tests.pkl", "rb"))

vocab = {"<pad>": 0, "<unk>": 1, "<ability>": 2}
for i in idx["train"]:
    _, _, td, od, ev, _ = B[i]
    for c in td + od:
        vocab.setdefault(c, len(vocab))
    for s, c, ab, tk, x, y in ev:
        if not ab and c:
            vocab.setdefault(c, len(vocab))


def tok(c, ab):
    if ab:
        return 2
    return vocab.get(c, vocab.get(base_card(c), 1))


def encode(items):
    """items: list of (team_deck, opp_deck, events[(side, card, ab, tick, x, y)], label)"""
    n = len(items)
    deck = np.zeros((n, 16), np.int64)
    etok = np.zeros((n, MAXE), np.int64)
    eside = np.zeros((n, MAXE), np.int64)
    ecnt = np.zeros((n, MAXE, 4), np.float32)  # t_sec, x, y, has_pos ; x,y in [0,1] course frame (team at top)
    etime = np.full((n, MAXE), 1e9, np.float32)
    lab = np.zeros(n, np.float32)
    for r, (td, od, ev, y) in enumerate(items):
        lab[r] = y
        for j, c in enumerate(td[:8]):
            deck[r, j] = tok(c, False)
        for j, c in enumerate(od[:8]):
            deck[r, 8 + j] = tok(c, False)
        k = 0
        for s, c, ab, tk, x, yy in sorted(ev, key=lambda e: e[3]):
            t = tk / 20.0
            if t > MAXT or k >= MAXE:
                break
            etok[r, k] = tok(c, ab)
            eside[r, k] = s
            etime[r, k] = t
            if x is not None and yy is not None:
                ecnt[r, k] = (t, x / 18000.0, yy / 32000.0, 1.0)
            else:
                ecnt[r, k] = (t, 0.5, 0.5, 0.0)
            k += 1
    T = lambda a: torch.from_numpy(a).to(dev)
    return {"deck": T(deck), "etok": T(etok), "eside": T(eside), "ecnt": T(ecnt), "etime": T(etime), "y": T(lab)}


def corpus_items(ids):
    return [(B[i][2], B[i][3], B[i][4], B[i][1]) for i in ids]


def test_items(bs):
    out = []
    for b in bs:
        ev = [(0 if e["side"] == "team" else 1, e["card"], e["is_ability"], e["t_tick"], e["x"], e["y"]) for e in b["events"]]
        out.append((b["team_deck"], b["opponent_deck"], ev, int(b["winner"] == "team")))
    return out


data = {s: encode(corpus_items(idx[s])) for s in idx}
tags = {s: [B[i][0] for i in idx[s]] for s in idx}
for name, bs in TESTS.items():
    data[name] = encode(test_items(bs))
    tags[name] = [b["battle_tag"] for b in bs]
print("encoded", len(vocab), "tokens", round(time.time() - t0), "s", flush=True)


class Net(nn.Module):
    def __init__(self, V, d=128, L=4, H=4):
        super().__init__()
        self.emb = nn.Embedding(V, d, padding_idx=0)
        self.typ = nn.Embedding(5, d)
        self.freq = nn.Parameter(torch.tensor([1 / 180, 1 / 60, 1 / 20, 1 / 6, 1 / 2]) * 2 * math.pi, requires_grad=False)
        self.cont = nn.Linear(10 + 4, d)
        layer = nn.TransformerEncoderLayer(d, H, 2 * d, 0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, L)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, b, persp, cutoff):
        # persp: (n,) 0 team / 1 opponent ; cutoff: (n,) seconds
        n = b["deck"].shape[0]
        flip = persp.view(-1, 1).bool()
        deck = torch.where(flip, torch.cat([b["deck"][:, 8:], b["deck"][:, :8]], 1), b["deck"])
        own_ev = (b["eside"] == persp.view(-1, 1))
        x = b["ecnt"][..., 1]
        y = b["ecnt"][..., 2]
        x = torch.where(flip, 1 - x, x)
        y = torch.where(flip, 1 - y, y)
        depth = 1 - y  # 0 = own back line, 1 = enemy back line
        t = b["ecnt"][..., 0]
        cf = (cutoff / MAXT).view(-1, 1).expand_as(t)
        tt = t.unsqueeze(-1) * self.freq
        cont = torch.cat([torch.sin(tt), torch.cos(tt), torch.stack([x, depth, b["ecnt"][..., 3], cf], -1)], -1)
        etype = torch.where(own_ev, 3, 4)
        ev = self.emb(b["etok"]) + self.typ(etype) + self.cont(cont)
        dk = self.emb(deck) + self.typ(torch.cat([torch.ones(n, 8, dtype=torch.long, device=dev), torch.full((n, 8), 2, dtype=torch.long, device=dev)], 1))
        cls = self.cls.expand(n, 1, -1) + self.typ(torch.zeros(n, 1, dtype=torch.long, device=dev))
        h = torch.cat([cls, dk, ev], 1)
        pad_ev = (b["etok"] == 0) | (b["etime"] > cutoff.view(-1, 1))
        pad = torch.cat([torch.zeros(n, 1, dtype=torch.bool, device=dev), deck == 0, pad_ev], 1)
        h = self.enc(h, src_key_padding_mask=pad)
        return self.out(h[:, 0]).squeeze(-1)


def sub(b, i):
    return {k: v[i] for k, v in b.items()}


@torch.no_grad()
def predict(net, b, cutoff, bs=2048):
    net.eval()
    n = b["y"].shape[0]
    out = []
    for s in range(0, n, bs):
        bb = sub(b, slice(s, s + bs))
        m = bb["y"].shape[0]
        c = torch.full((m,), float(cutoff), device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pt = torch.sigmoid(net(bb, torch.zeros(m, dtype=torch.long, device=dev), c).float())
            po = torch.sigmoid(net(bb, torch.ones(m, dtype=torch.long, device=dev), c).float())
        out.append((0.5 * (pt + 1 - po)).cpu().numpy())
    net.train()
    return np.concatenate(out)


net = Net(len(vocab)).to(dev)
nparam = sum(p.numel() for p in net.parameters())
opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=0.01)
tr = data["train"]
N = tr["y"].shape[0]
BS = 512
steps = EPOCHS * (N // BS)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=steps, pct_start=0.05)
cut_t = torch.tensor(CUTOFFS, dtype=torch.float32, device=dev)
yv = data["val"]["y"].cpu().numpy()
hist, best = [], (1e9, -1)
os.makedirs(FL / "models", exist_ok=True)
for ep in range(EPOCHS):
    perm = torch.randperm(N, device=dev)
    tot = 0.0
    for s in range(N // BS):
        i = perm[s * BS:(s + 1) * BS]
        bb = sub(tr, i)
        persp = torch.randint(0, 2, (BS,), device=dev)
        cutoff = cut_t[torch.randint(0, len(CUTOFFS), (BS,), device=dev)]
        y = torch.where(persp.bool(), 1 - bb["y"], bb["y"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.binary_cross_entropy_with_logits(net(bb, persp, cutoff).float(), y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        tot += loss.item()
    vl = {c: metrics(yv, predict(net, data["val"], c))["log_loss"] for c in HEAD}
    hist.append({"epoch": ep, "train_loss": tot / (N // BS), "val_log_loss": vl})
    print(ep, round(tot / (N // BS), 4), {c: round(v, 4) for c, v in vl.items()}, round(time.time() - t0), flush=True)
    if vl[60] < best[0]:
        best = (vl[60], ep)
        torch.save({"state": net.state_dict(), "vocab": vocab, "cfg": {"d": 128, "L": 4, "H": 4, "MAXE": MAXE}}, FL / "models" / ("tfm2" + TAG + ".pt"))
    if ep - best[1] >= PATIENCE:
        break
ck = torch.load(FL / "models" / ("tfm2" + TAG + ".pt"))
net.load_state_dict(ck["state"])
os.makedirs(FL / "preds", exist_ok=True)
for c in CUTOFFS:
    out = {"cfg": {"d": 128, "L": 4, "H": 4, "epoch": best[1], "params": nparam}, "val_log_loss": metrics(yv, predict(net, data["val"], c))["log_loss"], "sets": {}}
    for s in data:
        out["sets"][s] = {"tags": tags[s], "y": data[s]["y"].cpu().numpy(), "p": predict(net, data[s], c)}
    pickle.dump(out, open(FL / "preds" / ("tfm2_" + str(c) + TAG + ".pkl"), "wb"))
json.dump({"history": hist, "best_epoch": best[1], "params": nparam,
           "size_bytes": os.path.getsize(FL / "models" / ("tfm2" + TAG + ".pt"))}, open(CACHE / ("val_tfm2" + TAG + ".json"), "w"), indent=1)
print("TFM2_DONE", round(time.time() - t0), "s")
