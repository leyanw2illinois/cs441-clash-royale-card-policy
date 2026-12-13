"""Does the timing model respond WHEN players respond?

  calib NAME [NAME ...] : on our own held-out Hog 2.6 samples, group the grid points by what the opponent played last
                          (Hog Rider at the bridge, Goblin Barrel, tank at the back, ...) and by the time since that
                          play; compare the players' actual play rate per 0.5 s with the model's mean prediction.
                          Also "first look" test: at the first grid point after an opponent play, does the model
                          know whether the player answers within 2 s?  (needs only out/NAME.npz + cache/own_t.npz)
  probe CKPT            : counterfactual - insert one synthetic opponent play into quiet real states and sweep the
                          time since it was played; report P(play in the next 0.5 s) and P(play within 2 s).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tdata import N_BINS

HERE = Path(__file__).resolve().parent
AGE_BINS = [0, 1, 2, 3, 4, 6, 8, 12]
TANKS = ["giant", "royal-giant", "golem", "electro-giant", "goblin-giant", "pekka", "mega-knight", "lava-hound"]
GROUPS = {   # name: (cards, y_lo, y_hi) in our frame (enemy king y = 0, river 15/16, our towers y = 25)
  "hog-rider at the bridge": (["hog-rider"], 11, 16),
  "goblin-barrel": (["goblin-barrel"], 17, 31),
  "balloon": (["balloon"], 0, 31),
  "miner on our side": (["miner"], 17, 31),
  "tank at the bridge": (TANKS, 11, 16),
  "tank at the back": (TANKS, 0, 5),
  "small spell (control)": (["the-log", "zap", "arrows", "giant-snowball", "barbarian-barrel"], 0, 31),
}


def last_opp(A, idx):
  who = A["h_who"][idx].astype(np.int64)
  K = who.shape[1]
  pos = np.where(who == 2, np.arange(K)[None], -1).max(1)
  has = pos >= 0
  pc = np.clip(pos, 0, None)[:, None]
  card = np.take_along_axis(A["h_card"][idx].astype(np.int64), pc, 1)[:, 0] * has
  y = np.take_along_axis(A["h_y"][idx].astype(np.int64), pc, 1)[:, 0] - 1
  return card, y, has


def calib(names, cache):
  A = np.load(cache / "own_t.npz", allow_pickle=False)
  A = {k: A[k] for k in ("h_who", "h_card", "h_y", "tbin", "dt_opp")}
  cards = json.loads((cache / "vocab.json").read_text())
  R = {n: np.load(HERE / "out" / f"{n}.npz") for n in names}
  idx = R[names[0]]["idx"]
  for n in names:
    assert (R[n]["idx"] == idx).all(), "result files must cover the same samples"
  card, y_cell, has = last_opp(A, idx)
  dt = A["dt_opp"][idx].astype(np.float32)
  y = R[names[0]]["y"]
  out = {"n": int(len(idx)), "groups": {}}
  print(f"samples {len(idx)}; columns: time since the opponent's play | n | players' play rate per 0.5 s | " + " | ".join(names))
  for g, (cs, lo, hi) in GROUPS.items():
    ids = [cards.index(c) for c in cs if c in cards]
    m = has & np.isin(card, ids) & (y_cell >= lo) & (y_cell <= hi)
    rows = []
    for a0, a1 in zip(AGE_BINS[:-1], AGE_BINS[1:]):
      mm = m & (dt >= a0) & (dt < a1)
      if mm.sum() < 30:
        continue
      rows.append([f"{a0}-{a1}s", int(mm.sum()), round(float(y[mm].mean()), 3)] + [round(float(R[n]["p"][mm].mean()), 3) for n in names])
    out["groups"][g] = rows
    print(f"\n{g}  (n {int(m.sum())})")
    for r in rows:
      print("   " + "  ".join(str(v) for v in r))
  # first look: first grid point after an opponent play -> does the player answer within 2 s?
  first = dt < 0.5
  y2 = (A["tbin"][idx] <= 3).astype(np.float32)
  from train_t import auc, logloss
  out["first_look"] = {"n": int(first.sum()), "answer_rate": round(float(y2[first].mean()), 4)}
  print(f"\nfirst grid point after an opponent play: n {int(first.sum())}, players answer within 2 s in {y2[first].mean():.3f}")
  for n in names:
    pb = R[n]["pbins"].astype(np.float32)
    binary = bool(np.allclose(pb[:50, 1], pb[:50, 2]))
    s = pb[:, 0] if binary else pb[:, :4].sum(1)
    r = {"auc_within2s": round(auc(y2[first], s[first]), 4)}
    if not binary:
      r["logloss_within2s"] = round(logloss(y2[first], s[first]), 4)
      for k, name in ((1, "within 1 s"), (3, "within 2 s"), (5, "within 4 s")):
        yy = (A["tbin"][idx] <= k).astype(np.float32)
        r[f"mean_pred_{name}"] = round(float(pb[:, :k + 1].sum(1).mean()), 4); r[f"actual_{name}"] = round(float(yy.mean()), 4)
    out["first_look"][n] = r
    print("  ", n, r)
  (HERE / "out" / f"t_calib_{names[0]}.json").write_text(json.dumps(out, indent=1))


def probe(ckpt, n_states, seed=0):
  import copy
  from argparse import Namespace
  from data import Vocab, load_battles, side_view, tensorize
  from probe_counter import AGES, SCEN, insert
  from tdata import grid_samples
  from train_t import TimingNet
  dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  ck = torch.load(ckpt, map_location="cpu")
  model = TimingNet(ck["vocab"], Namespace(**ck["args"])).to(dev)
  model.load_state_dict(ck["state"]); model.eval()
  vocab = Vocab(cards=ck["vocab"])
  rng = np.random.default_rng(seed)
  D = []
  for b in load_battles().values():
    for side in ("team", "opponent"):
      v = side_view(b, side)
      if v is not None and v["is_hog26"]:
        D += [d for d in grid_samples(v, 0.5, 0.1, rng) if d["dt_opp"] >= 6 and d["e_own"] >= 5]
  D = [D[i] for i in rng.permutation(len(D))[:n_states]]

  @torch.no_grad()
  def run(DD):
    A = tensorize(DD, vocab)
    A["h_var"][:] = 0; A["hand_var"][:] = 0
    b = {k: torch.as_tensor(v).to(dev) for k, v in A.items()}
    return model.probs(model(b)[0]).cpu().numpy()

  base = run(D)
  out = {"n_states": len(D), "ages": AGES, "baseline": {"p_0.5s": round(float(base[:, 0].mean()), 3), "p_2s": round(float(base[:, :4].sum(1).mean()), 3)},
         "scenarios": {}}
  print(f"quiet states {len(D)}: baseline P(play in 0.5 s) {base[:, 0].mean():.3f}, P(play within 2 s) {base[:, :4].sum(1).mean():.3f}")
  print("ages (s since the inserted play):", AGES)
  for name, (card, xs, y) in SCEN.items():
    p05, p2 = [], []
    for age in AGES:
      P = np.concatenate([run([insert(d, card, x, y, age) for d in D]) for x in xs])
      p05.append(round(float(P[:, 0].mean()), 3)); p2.append(round(float(P[:, :4].sum(1).mean()), 3))
    out["scenarios"][name] = {"p_0.5s": p05, "p_2s": p2}
    print(f"{name:36s} P(0.5s) {p05}   P(2s) {p2}")
  (HERE / "out" / f"t_probe_{Path(ckpt).stem}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("mode", choices=["calib", "probe"])
  p.add_argument("names", nargs="+")
  p.add_argument("--cache", default=str(HERE / "cache"))
  p.add_argument("--n", type=int, default=1500)
  a = p.parse_args()
  if a.mode == "calib":
    calib(a.names, Path(a.cache))
  else:
    probe(a.names[0], a.n)
