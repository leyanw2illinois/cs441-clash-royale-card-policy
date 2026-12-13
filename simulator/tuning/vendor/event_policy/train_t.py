"""WHEN to play, v2 (server GPU).  Evaluation is always on the Hog 2.6 grid samples of our self-collected battles.

  base     : classical baselines, 5-fold CV on our own data (elixir-only logistic, logistic / MLP on hand-made
             features, the same + dead-reckoning threat features)                        -> out/t_base_*.npz
  cv       : transformer trained on our own data only, 5-fold CV by battle (the old protocol) -> out/NAME.npz
  pretrain : transformer trained on the public corpus only (cache/hf_t.npz), checkpoint chosen on a 2 % hold-out
             of that corpus, then evaluated ZERO-SHOT on every own Hog 2.6 sample      -> out/NAME.pt, out/NAME.npz

Design switches (each one is an ablation): --kin (dead-reckoning features, kin.py), --binary (single "play in the
next 0.5 s" logit instead of the 9-bin time-to-next-play distribution), --cum (one logit per horizon), --init CKPT (start the trunk from the
card model), --aux-card W (also predict WHICH card comes next).
Result files: idx (row in own_t.npz), battle, y, p = P(play within 0.5 s), dt_opp.  compare_t.py gives paired tests.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import HOG26, cost_of
from kin import Kin, aggregates
from model import EventPolicy, W
from tdata import N_BINS

HERE = Path(__file__).resolve().parent
INT = ("h_card", "h_who", "h_var", "h_age", "h_x", "h_y", "h_rank", "hand", "hand_var", "next", "label", "x", "y",
       "tbin", "nlab")
FLT = ("h_agef", "ctx", "dt_opp")
RESP = 4.0                      # "response window": the opponent played within the last RESP seconds


def load_npz(path, dev):
  d = np.load(path, allow_pickle=False)
  A = {k: torch.as_tensor(d[k]).to(dev) for k in d.files if k in INT or k in FLT or k == "hog"}
  return A, {k: d[k] for k in d.files if k in ("battle", "player", "fold_battle", "battle_hash")}


def batch_of(A, idx, zero_var=False):
  b = {}
  for k, v in A.items():
    x = v[idx]
    b[k] = x.long() if k in INT else (x if k == "hog" else x.float())
  if zero_var:
    b["h_var"] = torch.zeros_like(b["h_var"]); b["hand_var"] = torch.zeros_like(b["hand_var"])
  return b


def mirror(b):
  b = dict(b)
  hx = b["h_x"]
  b["h_x"] = torch.where(hx > 0, W + 1 - hx, hx)
  return b


class TimingNet(nn.Module):
  def __init__(self, cards, a):
    super().__init__()
    cost = [0, 3] + [cost_of(c) for c in cards[2:]]
    self.trunk = EventPolicy(len(cards), cost, d=a.d, layers=a.layers, heads=a.heads, drop=a.drop,
                             kin=Kin(cards) if a.kin else None)
    self.mode = "bin" if a.binary else "cum" if getattr(a, "cum", False) else "surv"
    self.nb = {"bin": 1, "cum": N_BINS - 1, "surv": N_BINS}[self.mode]
    self.head = nn.Sequential(nn.Linear(3 * a.d, a.d), nn.GELU(), nn.Dropout(a.drop), nn.Linear(a.d, self.nb))

  def forward(self, b):
    g, hand = self.trunk.encode(b)
    z = torch.cat([g, hand.mean(1), hand.max(1).values], -1)
    card = self.trunk.card_head(torch.cat([hand, g.unsqueeze(1).expand_as(hand)], -1)).squeeze(-1)
    return self.head(z).float(), card.float()

  def probs(self, logits):
    """(B, 9) distribution over time-to-next-play bins; in binary mode only column 0 is meaningful."""
    if self.mode == "bin":
      p = torch.sigmoid(logits)
      return torch.cat([p, (1 - p).expand(-1, N_BINS - 1) / (N_BINS - 1)], 1)
    if self.mode == "cum":                                  # P(next play within each horizon), made monotone
      c = torch.cummax(torch.sigmoid(logits), 1).values
      return torch.cat([c[:, :1], c[:, 1:] - c[:, :-1], 1 - c[:, -1:]], 1)
    return logits.softmax(-1)


def loss_fn(model, b, a):
  with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(a.amp)):
    logits, card = model(b)
  if model.mode == "bin":
    l = F.binary_cross_entropy_with_logits(logits.squeeze(-1), (b["tbin"] == 0).float())
  elif model.mode == "cum":                                 # one yes/no per horizon; the 0.5 s horizon is the main task
    tgt = (b["tbin"].unsqueeze(1) <= torch.arange(N_BINS - 1, device=logits.device).unsqueeze(0)).float()
    per = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none").mean(0)
    l = per[0] + a.cum_w * per[1:].sum()
  else:
    l = F.cross_entropy(logits, b["tbin"])
  if a.aux_card > 0:
    ok = b["nlab"] >= 0
    if ok.any():
      l = l + a.aux_card * F.cross_entropy(card[ok], b["nlab"][ok])
  return l


@torch.no_grad()
def predict(model, A, idx, dev, zero_var=False):
  model.eval()
  out = []
  for s in range(0, len(idx), 4096):
    b = batch_of(A, torch.as_tensor(idx[s:s + 4096], device=dev), zero_var)
    out.append(model.probs(model(b)[0]).cpu().numpy())
  return np.concatenate(out).astype(np.float32)


# ------------------------------------------------------------------------------------------------ metrics
def auc(y, s):
  o = np.argsort(s, kind="mergesort")
  ss, yy = s[o], y[o]
  r = np.arange(1, len(s) + 1, dtype=np.float64)
  new = np.r_[True, ss[1:] != ss[:-1]]                       # average ranks over ties
  g = np.cumsum(new) - 1
  r = (np.bincount(g, r) / np.bincount(g))[g]
  n1 = yy.sum(); n0 = len(yy) - n1
  return float((r[yy == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def avg_precision(y, s):
  yy = y[np.argsort(-s, kind="mergesort")]
  tp = np.cumsum(yy)
  return float((tp / np.arange(1, len(yy) + 1))[yy == 1].mean()) if yy.sum() else float("nan")


def logloss(y, p):
  p = np.clip(p, 1e-6, 1 - 1e-6)
  return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


METRICS = {"auc": auc, "ap": avg_precision, "logloss": logloss}


def summarize(y, p, battle, dt_opp, n_boot=200, seed=0):
  rng = np.random.default_rng(seed)
  ug, inv = np.unique(battle, return_inverse=True)
  by = [np.where(inv == g)[0] for g in range(len(ug))]
  boots = [np.concatenate([by[g] for g in rng.integers(0, len(ug), len(ug))]) for _ in range(n_boot)]
  res = {"n": int(len(y)), "battles": int(len(ug)), "play_rate": round(float(y.mean()), 4)}
  subsets = {"all": np.ones(len(y), bool), "resp": dt_opp <= RESP, "idle": dt_opp > RESP}
  for sn, m in subsets.items():
    res[sn] = {"n": int(m.sum()), "play_rate": round(float(y[m].mean()), 4)}
    for mn, fn in METRICS.items():
      bs = [fn(y[b][m[b]], p[b][m[b]]) for b in boots]
      res[sn][mn] = [round(fn(y[m], p[m]), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
  return res


def save(name, idx, P, own, own_x, a, t0):
  y = (own["tbin"][idx].cpu().numpy() == 0).astype(np.float32)
  dt = own["dt_opp"][idx].float().cpu().numpy()
  battle = own_x["battle"][idx]
  res = summarize(y, P[:, 0], battle, dt)
  res["args"] = vars(a); res["seconds"] = round(time.time() - t0)
  out = HERE / "out"; out.mkdir(exist_ok=True)
  (out / f"{name}.json").write_text(json.dumps(res, indent=1))
  np.savez_compressed(out / f"{name}.npz", idx=idx, battle=battle, y=y, p=P[:, 0], pbins=P.astype(np.float16), dt_opp=dt)
  print("RESULT", name, json.dumps({k: {m: v[m] for m in METRICS} for k, v in res.items() if isinstance(v, dict) and "auc" in v}), flush=True)


# ------------------------------------------------------------------------------------------------ baselines
def basic_features(A, cards, dev):
  """The hand-made features of the first timing experiment (timing.py), rebuilt from the cached tensors."""
  cost = torch.tensor([0.0, 3.0] + [cost_of(c) for c in cards[2:]], device=dev)
  hog_ids = torch.tensor([cards.index(c) for c in HOG26], device=dev)
  hand = A["hand"].long()
  e = A["ctx"][:, 5].float() * 10.0
  in_hand = (hand.unsqueeze(2) == hog_ids.view(1, 1, -1)).any(1).float()                 # (N, 8)
  aff = in_hand * (e.unsqueeze(1) >= cost[hog_ids].unsqueeze(0)).float()
  who, K = A["h_who"].long(), A["h_who"].shape[1]
  pos = torch.where(who == 2, torch.arange(K, device=dev).unsqueeze(0), torch.full_like(who, -1)).max(1).values
  has = (pos >= 0).float()
  pc = pos.clamp(min=0).unsqueeze(1)
  oy = (A["h_y"].long().gather(1, pc).squeeze(1).float() - 1) / 31.0 * has
  oc = cost[A["h_card"].long().gather(1, pc).squeeze(1)] / 10.0 * has
  age = torch.where(has > 0, A["dt_opp"].float(), torch.full_like(e, 60.0))
  t = A["ctx"][:, 0].float() * 300.0
  X = torch.cat([in_hand, aff, torch.stack([
    e / 10, (e >= 9.5).float(), (e >= 8).float(), (e / 10) ** 2, A["ctx"][:, 6].float(), A["ctx"][:, 7].float() * 1.5,
    age.clamp(max=20) / 20, (age < 2).float(), (age < 4).float(), oy, oc, t / 300, (t >= 120).float(), (t >= 240).float(),
    torch.ones_like(e)], 1)], 1)
  return X                                                                              # elixir-only = columns 16..19


def fit_linear(X, y, dev, epochs=500):
  lin = nn.Linear(X.shape[1], 1).to(dev)
  opt = torch.optim.Adam(lin.parameters(), lr=0.05)
  for _ in range(epochs):
    loss = F.binary_cross_entropy_with_logits(lin(X).squeeze(-1), y) + 1e-4 * (lin.weight ** 2).sum()
    opt.zero_grad(); loss.backward(); opt.step()
  return lin


def fit_mlp(X, y, dev, epochs=30, seed=0):
  torch.manual_seed(seed)
  net = nn.Sequential(nn.Linear(X.shape[1], 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 1)).to(dev)
  opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
  steps = epochs * (len(X) // 1024)
  sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.1)
  for _ in range(epochs):
    perm = torch.randperm(len(X), device=dev)
    for s in range(len(X) // 1024):
      i = perm[s * 1024:(s + 1) * 1024]
      loss = F.binary_cross_entropy_with_logits(net(X[i]).squeeze(-1), y[i])
      opt.zero_grad(); loss.backward(); opt.step(); sched.step()
  return net.eval()


def run_base(own, own_x, cards, a, dev, t0):
  hog = own["hog"].cpu().numpy()
  fold = own_x["fold_battle"]
  kin = Kin(cards).to(dev)
  Xb = basic_features(own, cards, dev)
  with torch.no_grad():
    Xk = torch.cat([aggregates(kin, batch_of(own, torch.arange(s, min(s + 8192, len(hog)), device=dev)))
                    for s in range(0, len(hog), 8192)])
  y = (own["tbin"] == 0).float()
  sets = {"elixir": Xb[:, 16:20], "feat": Xb, "feat_kin": torch.cat([Xb, Xk], 1)}
  P = {f"t_base_{n}": np.zeros((len(hog), 1), np.float32) for n in ("elixir_lin", "feat_lin", "feat_kin_lin", "feat_mlp", "feat_kin_mlp")}
  for k in range(5):
    tr = torch.as_tensor(np.where((fold != k) & hog)[0], device=dev)
    te = torch.as_tensor(np.where((fold == k) & hog)[0], device=dev)
    for n, X in sets.items():
      mu, sd = X[tr].mean(0, keepdim=True), X[tr].std(0, keepdim=True).clamp(min=1e-3)
      Z = (X - mu) / sd
      lin = fit_linear(Z[tr], y[tr], dev)
      with torch.no_grad():
        P[f"t_base_{n}_lin"][te.cpu().numpy(), 0] = torch.sigmoid(lin(Z[te]).squeeze(-1)).cpu().numpy()
      if n != "elixir":
        net = fit_mlp(Z[tr], y[tr], dev, seed=k)
        with torch.no_grad():
          P[f"t_base_{n}_mlp"][te.cpu().numpy(), 0] = torch.sigmoid(net(Z[te]).squeeze(-1)).cpu().numpy()
    print(f"base fold {k} done ({time.time() - t0:.0f}s)", flush=True)
  idx = np.where(hog)[0]
  for n, p in P.items():
    save(n, idx, np.repeat(p[idx], N_BINS, 1), own, own_x, a, t0)


# ------------------------------------------------------------------------------------------------ main
def main():
  p = argparse.ArgumentParser()
  p.add_argument("mode", choices=["base", "cv", "pretrain", "fit"])
  p.add_argument("--name", default="t_base")
  p.add_argument("--cache", default=str(HERE / "cache"))
  p.add_argument("--d", type=int, default=256)
  p.add_argument("--layers", type=int, default=5)
  p.add_argument("--heads", type=int, default=8)
  p.add_argument("--drop", type=float, default=0.1)
  p.add_argument("--batch", type=int, default=1024)
  p.add_argument("--lr", type=float, default=6e-4)
  p.add_argument("--wd", type=float, default=0.05)
  p.add_argument("--steps", type=int, default=12000)
  p.add_argument("--epochs", type=int, default=6)
  p.add_argument("--hog-share", type=float, default=0.15)
  p.add_argument("--train-decks", default="hog", choices=["hog", "all"])
  p.add_argument("--kin", action="store_true")
  p.add_argument("--binary", action="store_true")
  p.add_argument("--cum", action="store_true", help="one sigmoid per horizon (0.5 ... 8 s) instead of a softmax over bins")
  p.add_argument("--cum-w", type=float, default=0.2)
  p.add_argument("--aux-card", type=float, default=0.0)
  p.add_argument("--init", default="", help="card-model checkpoint for the trunk")
  p.add_argument("--init-t", default="", help="cv: timing checkpoint to fine-tune")
  p.add_argument("--fold-list", default="")
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
  p.add_argument("--amp", action="store_true")
  p.add_argument("--eval-every", type=int, default=1000)
  p.add_argument("--noisy-mix", type=float, default=0.0,
                 help="pretrain: share of each batch whose opponent plays come from the simulated detector (cache/hf_t_n.npz)")
  a = p.parse_args()
  dev = torch.device(a.device)
  torch.backends.cuda.matmul.allow_tf32 = True
  torch.backends.cudnn.allow_tf32 = True
  torch.manual_seed(a.seed); np.random.seed(a.seed)
  cache = Path(a.cache)
  cards = json.loads((cache / "vocab.json").read_text())
  own, own_x = load_npz(cache / "own_t.npz", dev)
  hog = own["hog"].cpu().numpy()
  hog_idx = np.where(hog)[0]
  t0 = time.time()
  out = HERE / "out"; out.mkdir(exist_ok=True)
  if a.mode == "base":
    return run_base(own, own_x, cards, a, dev, t0)

  ck = torch.load(a.init, map_location="cpu") if a.init else None
  ckt = torch.load(a.init_t, map_location="cpu") if a.init_t else None
  for c in (ck, ckt):
    if c is not None:
      for k in ("d", "layers", "heads"):
        setattr(a, k, c["args"][k])
  if ckt is not None:
    a.kin, a.binary, a.cum = ckt["args"]["kin"], ckt["args"]["binary"], ckt["args"].get("cum", False)

  def make():
    m = TimingNet(cards, a).to(dev)
    if ck is not None:
      miss = m.trunk.load_state_dict(ck["state"], strict=False)
      assert all(k.startswith("kin") for k in miss.missing_keys) and not miss.unexpected_keys, miss
    if ckt is not None:
      m.load_state_dict(ckt["state"])
    return m

  if a.mode == "fit":                          # own-only model trained on ALL own samples (frozen baseline, no evaluation)
    tr = torch.as_tensor(np.where(hog if a.train_decks == "hog" else np.ones_like(hog))[0], device=dev)
    model = make()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_per = len(tr) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps_per * a.epochs, pct_start=0.1)
    for ep in range(a.epochs):
      model.train()
      perm = tr[torch.randperm(len(tr), device=dev)]
      for s_ in range(steps_per):
        b = batch_of(own, perm[s_ * a.batch:(s_ + 1) * a.batch])
        if torch.rand(()) < 0.5:
          b = mirror(b)
        loss = loss_fn(model, b, a)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
      print(f"epoch {ep + 1} loss {float(loss):.4f} ({time.time() - t0:.0f}s)", flush=True)
    torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()}, "vocab": cards, "args": vars(a)}, out / f"{a.name}.pt")
    print("FITDONE", a.name, flush=True)
    return

  if a.mode == "cv":
    fold = own_x["fold_battle"]
    folds = [int(v) for v in a.fold_list.split(",")] if a.fold_list else list(range(5))
    P = np.zeros((len(hog), N_BINS), np.float32)
    done = np.zeros(len(hog), bool)
    zero_var = ckt is not None or ck is not None                      # weights from the public corpus never saw variants
    for k in folds:
      tr_mask = (fold != k) & (hog if a.train_decks == "hog" else True)
      tr = torch.as_tensor(np.where(tr_mask)[0], device=dev)
      te = np.where((fold == k) & hog)[0]
      torch.manual_seed(a.seed + k)
      model = make()
      opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
      steps_per = len(tr) // a.batch
      sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps_per * a.epochs, pct_start=0.1)
      for ep in range(a.epochs):
        model.train()
        perm = tr[torch.randperm(len(tr), device=dev)]
        for s in range(steps_per):
          b = batch_of(own, perm[s * a.batch:(s + 1) * a.batch], zero_var)
          if torch.rand(()) < 0.5:
            b = mirror(b)
          loss = loss_fn(model, b, a)
          opt.zero_grad(set_to_none=True); loss.backward()
          torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
      P[te] = predict(model, own, te, dev, zero_var)
      done[te] = True
      y = (own["tbin"][te].cpu().numpy() == 0).astype(np.float32)
      print(f"fold {k}: train {len(tr)} test {len(te)} auc {auc(y, P[te, 0]):.4f} logloss {logloss(y, P[te, 0]):.4f} ({time.time() - t0:.0f}s)", flush=True)
    idx = np.where(done)[0]
    return save(a.name, idx, P[idx], own, own_x, a, t0)

  # ---- pretrain on the public corpus, zero-shot on our own data
  hf, hf_x = load_npz(cache / "hf_t.npz", dev)
  bh = torch.as_tensor(hf_x["battle_hash"]).to(dev)
  val_mask = (bh % 50) == 0
  tr_all = torch.where(~val_mask)[0]
  tr_hog = torch.where(~val_mask & hf["hog"])[0]
  va = torch.where(val_mask & hf["hog"])[0].cpu().numpy()
  yv = (hf["tbin"][va].cpu().numpy() == 0).astype(np.float32)
  print(f"hf train {len(tr_all)} (hog {len(tr_hog)}) val-hog {len(va)} own hog {len(hog_idx)}", flush=True)
  hf_n = None
  if a.noisy_mix > 0:
    hf_n, _ = load_npz(cache / "hf_t_n.npz", dev)
    assert bool((hf_n["tbin"] == hf["tbin"]).all()) and bool((hf_n["hand"] == hf["hand"]).all()), "noisy cache is not row-aligned"
  model = make()
  print("params", sum(q.numel() for q in model.parameters()), "unknown cards", (model.trunk.kin.unknown if a.kin else "-"), flush=True)
  opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
  sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
  n_hog = int(a.batch * a.hog_share)
  best, best_state, best_step = 1e9, None, 0
  model.train()
  for step in range(1, a.steps + 1):
    idx = torch.cat([tr_all[torch.randint(len(tr_all), (a.batch - n_hog,), device=dev)],
                     tr_hog[torch.randint(len(tr_hog), (n_hog,), device=dev)]])
    b = batch_of(hf, idx)
    if hf_n is not None:
      noisy = torch.rand(len(idx), device=dev) < a.noisy_mix
      bn = batch_of(hf_n, idx)
      b = {k: (torch.where(noisy.view(-1, *([1] * (v.dim() - 1))), bn[k], v) if k.startswith("h_") or k in ("ctx", "dt_opp") else v)
           for k, v in b.items()}
    if torch.rand(()) < 0.5:
      b = mirror(b)
    loss = loss_fn(model, b, a)
    if not torch.isfinite(loss):
      raise SystemExit("non-finite loss")
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    if step % a.eval_every == 0 or step == a.steps:
      pv = predict(model, hf, va, dev)[:, 0]
      ll = logloss(yv, pv)
      if hf_n is not None:                                  # robust model: choose on clean + detector-noise hold-out
        ll_n = logloss(yv, predict(model, hf_n, va, dev)[:, 0])
        print(f"   hold-out logloss clean {ll:.4f} detector-noise {ll_n:.4f}", flush=True)
        ll = 0.5 * (ll + ll_n)
      if ll < best:
        best, best_step = ll, step
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
      print(f"step {step} loss {float(loss):.4f} hf-val-hog auc {auc(yv, pv):.4f} logloss {ll:.4f} best@{best_step} ({time.time() - t0:.0f}s)", flush=True)
      model.train()
  model.load_state_dict(best_state)
  torch.save({"state": best_state, "vocab": cards, "args": vars(a), "best_step": best_step, "hf_val_logloss": best}, out / f"{a.name}.pt")
  save(a.name, hog_idx, predict(model, own, hog_idx, dev, zero_var=True), own, own_x, a, t0)


if __name__ == "__main__":
  main()
