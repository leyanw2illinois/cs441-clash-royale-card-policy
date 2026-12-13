"""The whole policy at once: does it play the RIGHT CARD in the RIGHT PLACE at the RIGHT MOMENT?

The card / placement model and the timing model are separate networks.  Here they are run together on every 0.5 s
step of our self-collected Hog 2.6 games.  The state always comes from the real game (teacher forcing), so the unit
of evaluation is one PLAY OF THE PLAYER together with the steps leading up to it (since the player's previous play):
the model "would have played" at the FIRST of those steps where P(play in the next 0.5 s) >= tau, with the card
model's top card and decoded cell at that step.  For every play of the player the outcome is one of
  on time : the model fires at most T seconds before the player's play
  early   : it fires more than T seconds before
  late    : it never fires before the player plays
and "everything right" = on time + same card + cell within one tile.

  cards --ckpt CKPT --name G     card model at every own Hog step (zero-shot)                     -> out/G.npz
  cards --cv --name G            small own-only card model, 5 folds (same folds as the timing CV)  -> out/G.npz
  tau CKPT                       threshold for a timing checkpoint, chosen on the public-corpus hold-out
                                 (maximises the on-time rate at T = 1 s)                          -> out/tau_*.json
  eval --card G --timing T --name J [--tau X]   combined metrics; without --tau the best threshold on the
                                 evaluated data itself is used (an optimistic "oracle" setting, for baselines)
  cmp J1 J2 [...]                paired battle bootstrap of J1 - J2
"""
import argparse
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

import train as T
from data import Vocab
from eval_external import load_model
from train_t import TimingNet, batch_of, load_npz, logloss

HERE = Path(__file__).resolve().parent
TOL = (0.5, 1.0, 2.0)
CARD_KEYS = ("h_card", "h_who", "h_var", "h_age", "h_x", "h_y", "h_rank", "h_agef", "hand", "hand_var", "next", "ctx",
             "label", "x", "y", "hog")


def segments(battle, t):
  return np.cumsum(np.r_[True, (battle[1:] != battle[:-1]) | (t[1:] < t[:-1])]) - 1


def intervals(play, dtn, t, seg):
  """For every step: index of the step just before the player's next play (same side), and whether it is valid."""
  n = len(play)
  nxt = np.where(play, np.arange(n), n + 1)
  nxt = np.minimum.accumulate(nxt[::-1])[::-1]
  j = np.minimum(nxt, n - 1)
  valid = (nxt <= n) & (seg[j] == seg) & (np.abs((t[j] + dtn[j]) - (t + dtn)) < 0.02)
  return nxt, valid


def first_fire(fire, nxt, valid, plays, n):
  """Row of the first firing step before each play (-1 = the model never fires before the player plays)."""
  first = np.full(n + 2, n + 5)
  m = valid & fire
  np.minimum.at(first, nxt[m], np.arange(n)[m])
  f = first[plays]
  return np.where(f < n, f, -1)


def best_tau(p, dtn, nxt, valid, plays, tol=1.0):
  """Threshold maximising the on-time rate at ``tol`` seconds."""
  n = len(p)
  best = (-1.0, 0.5)
  for tau in np.quantile(p, np.linspace(0.3, 0.995, 200)):
    f = first_fire(p >= tau, nxt, valid, plays, n)
    best = max(best, (float(((f >= 0) & (dtn[np.maximum(f, 0)] <= tol)).mean()), float(tau)))
  return best[1], best[0]


@torch.no_grad()
def card_predict(model, own, rows, dev, zero_var):
  out = {k: [] for k in ("pred", "pmax", "cell_pred", "cell_tf")}
  model.eval()
  for s in range(0, len(rows), 2048):
    b = batch_of(own, torch.as_tensor(rows[s:s + 2048], device=dev), zero_var)
    logits, lp = model.all_placements(b)
    p = logits.softmax(-1)
    ar = torch.arange(len(p), device=dev)
    pred = p.argmax(1)
    out["pred"].append(pred.cpu().numpy()); out["pmax"].append(p.max(1).values.cpu().numpy())
    out["cell_pred"].append(T.window_decode(lp[ar, pred]).cpu().numpy())
    out["cell_tf"].append(T.window_decode(lp[ar, b["nlab"].clamp(min=0)]).cpu().numpy())
  return {k: np.concatenate(v) for k, v in out.items()}


def run_cards(a, dev):
  cache = Path(a.cache)
  own, own_x = load_npz(cache / "own_t.npz", dev)
  hog = own["hog"].cpu().numpy()
  rows = np.where(hog)[0]
  if not a.cv:
    model, _ = load_model(a.ckpt, dev)
    R = card_predict(model, own, rows, dev, zero_var=True)
  else:
    cards = json.loads((cache / "vocab.json").read_text())
    O = np.load(cache / "own.npz", allow_pickle=False)
    A = {k: (O[k].astype(np.float32) if O[k].dtype.kind == "f" else O[k] if O[k].dtype == bool else O[k].astype(np.int64))
         for k in CARD_KEYS}
    fm = dict(zip(own_x["battle"], own_x["fold_battle"]))
    fold_o = np.array([fm.get(b, -1) for b in O["battle"]])
    args = Namespace(d=128, layers=3, drop=0.15, epochs=30, batch=256, lr=1e-3, wd=0.05, ls=0.05, sigma=0.7, pos_weight=1.0,
                     pos_mode="joint", no_opp=False, no_pos=False, no_hist=False, no_mirror=False, tta=False,
                     other_weight=0.5, verbose=False)
    R = {k: np.zeros(len(rows), np.int64 if k != "pmax" else np.float32) for k in ("pred", "pmax", "cell_pred", "cell_tf")}
    pos = {r: i for i, r in enumerate(rows)}
    for k in range(5):
      tr = np.where(fold_o != k)[0]
      te = np.where(fold_o == k)[0][:64]
      _, model = T.run_fold(A, tr, te, Vocab(cards=cards), args, dev, seed=k)
      rk = np.where((own_x["fold_battle"] == k) & hog)[0]
      Rk = card_predict(model, own, rk, dev, zero_var=False)
      ii = np.array([pos[r] for r in rk])
      for key in R:
        R[key][ii] = Rk[key]
      print(f"fold {k}: train decisions {len(tr)} grid rows {len(rk)}", flush=True)
  np.savez_compressed(HERE / "out" / f"{a.name}.npz", idx=rows, **R)
  nlab = own["nlab"][rows].cpu().numpy(); soon = own["tbin"][rows].cpu().numpy() == 0
  x, y = own["x"][rows].cpu().numpy().astype(int), own["y"][rows].cpu().numpy().astype(int)
  ok = R["pred"] == nlab
  print("CARDS", a.name, "steps where the player plays within 0.5 s:", int(soon.sum()), "card", round(float(ok[soon].mean()), 4),
        "cell|card", round(float(T.within1(R["cell_tf"], x, y)[soon].mean()), 4),
        "both", round(float((ok & T.within1(R["cell_pred"], x, y))[soon].mean()), 4), flush=True)


def run_tau(a, dev):
  cache = Path(a.cache)
  ck = torch.load(a.ckpt, map_location="cpu")
  model = TimingNet(ck["vocab"], Namespace(**ck["args"])).to(dev)
  model.load_state_dict(ck["state"]); model.eval()
  hf, hf_x = load_npz(cache / "hf_t.npz", dev)
  bh = torch.as_tensor(hf_x["battle_hash"]).to(dev)
  va = torch.where(((bh % 50) == 0) & hf["hog"])[0]
  ps = []
  with torch.no_grad():
    for s in range(0, len(va), 4096):
      ps.append(model.probs(model(batch_of(hf, va[s:s + 4096]))[0])[:, 0].cpu().numpy())
  p = np.concatenate(ps)
  d = np.load(cache / "hf_t.npz", allow_pickle=False)
  rows = va.cpu().numpy()
  t, dtn = d["t"][rows], d["dtn"][rows].astype(np.float32)
  seg = segments(d["battle_hash"], d["t"])[rows]
  play = dtn <= 0.5
  nxt, valid = intervals(play, dtn, t, seg)
  plays = np.where(play)[0]
  tau, rate = best_tau(p, dtn, nxt, valid, plays)
  res = {"ckpt": a.ckpt, "val_steps": int(len(p)), "plays": int(len(plays)), "logloss": round(logloss(play.astype(np.float32), p), 4),
         "tau": round(tau, 4), "on_time@1.0": round(rate, 4)}
  print("TAU", json.dumps(res), flush=True)
  (HERE / "out" / f"tau_{Path(a.ckpt).stem}.json").write_text(json.dumps(res, indent=1))


def joint_arrays(card, timing, cache, tau=None):
  d = np.load(cache / "own_t.npz", allow_pickle=False)
  C, P = np.load(HERE / "out" / f"{card}.npz"), np.load(HERE / "out" / f"{timing}.npz")
  rows = C["idx"]
  assert (P["idx"] == rows).all()
  t_all, battle_all = d["t"], d["battle"]
  seg, battle, t = segments(battle_all, t_all)[rows], battle_all[rows], t_all[rows]
  dtn = d["dtn"][rows].astype(np.float32)
  nlab = d["nlab"][rows].astype(int)
  x, y = d["x"][rows].astype(int), d["y"][rows].astype(int)
  p = P["p"]
  play = dtn <= 0.5
  n = len(rows)
  nxt, valid = intervals(play, dtn, t, seg)
  plays = np.where(play)[0]
  if tau is None:
    tau, _ = best_tau(p, dtn, nxt, valid, plays)
  f = first_fire(p >= tau, nxt, valid, plays, n)
  fj = np.maximum(f, 0)
  card_ok = (C["pred"] == nlab) & (nlab >= 0)
  full_ok = card_ok & T.within1(C["cell_pred"], x, y)
  per_play = {"battle": battle[plays], "lead": np.where(f >= 0, dtn[fj], np.inf).astype(np.float32),
              "card_ok": (f >= 0) & card_ok[fj], "full_ok": (f >= 0) & full_ok[fj]}
  return tau, per_play


def metrics(q, sel=None):
  if sel is not None:
    q = {k: v[sel] for k, v in q.items()}
  lead = q["lead"]
  fired = np.isfinite(lead)
  m = {"late": float((~fired).mean()), "median_lead": float(np.median(lead[fired])) if fired.any() else float("nan")}
  for tol in TOL:
    on = lead <= tol
    m[f"on_time@{tol}"] = float(on.mean())
    m[f"early@{tol}"] = float((fired & ~on).mean())
    m[f"card@{tol}"] = float((on & q["card_ok"]).mean())
    m[f"full@{tol}"] = float((on & q["full_ok"]).mean())
  return m


def boots(battle, n_boot, seed=0):
  ug, inv = np.unique(battle, return_inverse=True)
  by = [np.where(inv == g)[0] for g in range(len(ug))]
  rng = np.random.default_rng(seed)
  for _ in range(n_boot):
    yield np.concatenate([by[k] for k in rng.integers(0, len(ug), len(ug))])


def run_eval(a):
  tau, q = joint_arrays(a.card, a.timing, Path(a.cache), a.tau)
  m = metrics(q)
  bs = [metrics(q, sel) for sel in boots(q["battle"], a.boot)]
  res = {"card": a.card, "timing": a.timing, "tau": round(tau, 4), "tau_source": "given" if a.tau is not None else "oracle",
         "plays": int(len(q["lead"])), "battles": int(len(np.unique(q["battle"]))),
         "metrics": {k: [round(v, 4), round(float(np.nanpercentile([b[k] for b in bs], 2.5)), 4),
                         round(float(np.nanpercentile([b[k] for b in bs], 97.5)), 4)] for k, v in m.items()}}
  (HERE / "out" / f"{a.name}.json").write_text(json.dumps(res, indent=1))
  np.savez_compressed(HERE / "out" / f"{a.name}.npz", **q)
  print("JOINT", a.name, f"tau {tau:.4f} ({res['tau_source']}) plays {res['plays']} battles {res['battles']}")
  for k, v in res["metrics"].items():
    print(f"   {k:14s} {v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}]")


def run_cmp(names, n_boot):
  for a, b in zip(names[::2], names[1::2]):
    qa, qb = dict(np.load(HERE / "out" / f"{a}.npz")), dict(np.load(HERE / "out" / f"{b}.npz"))
    assert (qa["battle"] == qb["battle"]).all()
    ma, mb = metrics(qa), metrics(qb)
    diffs = {k: [] for k in ma}
    for sel in boots(qa["battle"], n_boot):
      xa, xb = metrics(qa, sel), metrics(qb, sel)
      for k in diffs:
        diffs[k].append(xa[k] - xb[k])
    print(f"{a} vs {b}   [A, B, A-B, lo, hi, p]")
    for k in ("on_time@0.5", "on_time@1.0", "on_time@2.0", "early@1.0", "late", "card@1.0", "full@1.0", "full@2.0"):
      dv = np.array(diffs[k])
      p = max(2 * min((dv <= 0).mean(), (dv >= 0).mean()), 1.0 / n_boot)
      print(f"   {k:12s} ({ma[k]:.4f}, {mb[k]:.4f}, {ma[k] - mb[k]:+.4f}, {np.percentile(dv, 2.5):+.4f}, {np.percentile(dv, 97.5):+.4f}, {p:.4f})")


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("mode", choices=["cards", "tau", "eval", "cmp"])
  p.add_argument("names", nargs="*")
  p.add_argument("--ckpt", default="")
  p.add_argument("--cv", action="store_true")
  p.add_argument("--name", default="")
  p.add_argument("--card", default="")
  p.add_argument("--timing", default="")
  p.add_argument("--tau", type=float, default=None)
  p.add_argument("--boot", type=int, default=300)
  p.add_argument("--cache", default=str(HERE / "cache"))
  a = p.parse_args()
  dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  if a.mode == "cards":
    run_cards(a, dev)
  elif a.mode == "tau":
    a.ckpt = a.ckpt or a.names[0]
    run_tau(a, dev)
  elif a.mode == "eval":
    run_eval(a)
  else:
    run_cmp(a.names, a.boot)
