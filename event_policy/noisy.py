"""Opponent plays as the vision pipeline delivers them (for robustness training and evaluation).

In live play our own plays are exact, but the opponent's plays come from a unit detector (OppPlayDetectorV2).
Measured on our own recorded games against RoyaleAPI truth it finds about half of the plays (spells almost
never), reports plays the opponent never made (about 0.35 per real play), needs ~3 frames to confirm a play
(so the play becomes known 0.8-1.6 s after it happened) and is off by about a tile.

``simulate(view, rng)`` turns the true opponent plays of one side view into such a stream; ``apply(sample, own,
stream)`` rewrites a decision / grid sample (history, opponent elixir estimate, time since the last opponent play)
to what the policy would have known at that moment.  Own plays, hand and own elixir are never touched.

Caches:  noisy.py prep --own "data/raw/*.json" --hf PATH/battles.jsonl.gz --out cache
  own_n.npz / own_t_n.npz   our own data with simulated detector output   (rows aligned with own.npz / own_t.npz)
  own_0.npz / own_t_0.npz   our own data with NO opponent plays at all
  hf_n.npz / hf_t_n.npz     public corpus with simulated detector output  (rows aligned with hf.npz / hf_t.npz)
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from data import H, K_HIST, SPELLS, W, Vocab, compact_to_battle, cost_of, decisions_of, load_battles, shrink, side_view, tensorize
from tdata import gain, grid_samples, tensorize_t

DETECTABLE_SPELLS = {"barbarian-barrel", "graveyard", "poison", "goblin-barrel"}


def simulate(view, rng, fp_cards, level=None):
  """Detector-like opponent stream: list of (t_seen, t_known, card, x, y), sorted by t_known.
  ``level`` in [0, 1] scales how bad the detector is (None: random per game, so the model sees every regime)."""
  lv = rng.uniform(0.3, 1.0) if level is None else level
  p_miss, fp_rate = 0.15 + 0.45 * lv, 0.45 * lv
  ev = view["events"]
  opp = [e for e in ev if e[1] == 1]
  t_end = ev[-1][0] if ev else 0.0
  out = []
  for (t, _who, card, _var, x, y) in opp:
    pm = 0.95 if (card in SPELLS and card not in DETECTABLE_SPELLS) else p_miss
    if rng.random() < pm:
      continue
    seen = t + rng.uniform(0.0, 0.5)
    out.append((seen, seen + rng.uniform(0.8, 1.6), card, int(np.clip(round(x + rng.normal(0, 1.0)), 0, W - 1)),
                int(np.clip(round(y + rng.normal(0, 1.0)), 0, H - 1))))
  for _ in range(rng.poisson(fp_rate * len(opp))):
    seen = rng.uniform(0, t_end)
    out.append((seen, seen + rng.uniform(0.8, 1.6), fp_cards[rng.integers(len(fp_cards))], int(rng.integers(0, W)),
                int(rng.integers(0, 18))))
  out.sort(key=lambda e: e[1])
  return out


def apply(d, own_events, stream, k_hist=K_HIST):
  """``d`` as the policy would have seen it: opponent part of the history replaced by what was known at d["t"]."""
  t = d["t"]
  own = [e for e in d["hist"] if e[1] == 0]
  if len(own) < sum(1 for e in own_events if e[0] <= t) and len(d["hist"]) == k_hist:
    own = [e for e in own_events if e[0] <= t and (e[0] < t or e in own)][-k_hist:]     # history was truncated
  known = [(ts, 1, card, 0, x, y) for (ts, tk, card, x, y) in stream if tk <= t]
  hist = sorted(own + known, key=lambda e: e[0])[-k_hist:]
  el, tp = 5.0, 0.0
  for e in sorted(known, key=lambda e: e[0]):                 # opponent elixir estimated from the plays we know of
    el = max(0.0, min(10.0, el + gain(tp, e[0])) - cost_of(e[2])); tp = e[0]
  return {**d, "hist": hist, "e_opp": min(10.0, el + gain(tp, t)), "dt_opp": t - (max(e[0] for e in known) if known else 0.0),
          "n_opp": len(known)}


def views_of(battle):
  for side in ("team", "opponent"):
    v = side_view(battle, side)
    if v is not None:
      yield v


def noisy_samples(v, rng_noise, fp_cards, level, kind, rng_keep=None, keep=1.0):
  """kind: 'dec' (decisions) or 'grid' (0.5 s steps).  Returns (clean samples, samples with detector-like opponent)."""
  D = decisions_of(v) if kind == "dec" else grid_samples(v, 0.5, 1.0 if v["is_hog26"] else keep, rng_keep)
  if not D:
    return D, D
  own = [e for e in v["events"] if e[1] == 0]
  stream = [] if level == "none" else simulate(v, rng_noise, fp_cards, level)
  return D, [apply(d, own, stream) for d in D]


_V = _FP = None


def _init(cards, fp):
  global _V, _FP
  _V, _FP = Vocab(cards=cards), fp


def _work(args):
  lines, keep, seed = args
  rk, rn = np.random.default_rng(seed), np.random.default_rng(seed + 10_000_019)
  Dn, Gn = [], []
  for line in lines:
    b = compact_to_battle(json.loads(line))
    for v in views_of(b):
      Dn += noisy_samples(v, rn, _FP, None, "dec")[1]
      Gn += noisy_samples(v, rn, _FP, None, "grid", rk, keep)[1]
  A = shrink(tensorize(Dn, _V)) if Dn else None
  G = tensorize_t(Gn, _V) if Gn else None
  for X, S in ((A, Dn), (G, Gn)):
    if X is not None:
      X["battle_hash"] = np.array([zlib.crc32(d["battle"].encode()) & 0x7FFFFFFF for d in S], np.int32)
  return A, G


def main():
  p = argparse.ArgumentParser()
  p.add_argument("mode", choices=["prep"])
  p.add_argument("--own", required=True)
  p.add_argument("--hf", default="")
  p.add_argument("--out", required=True)
  p.add_argument("--keep-other", type=float, default=0.12)
  p.add_argument("--procs", type=int, default=14)
  p.add_argument("--level", type=float, default=0.75, help="detector badness for the OWN-data evaluation caches")
  a = p.parse_args()
  out = Path(a.out)
  cards = json.loads((out / "vocab.json").read_text())
  vocab = Vocab(cards=cards)
  fp = [c for c in cards[2:] if c not in SPELLS]
  B = load_battles(a.own)
  for tag, level in (("n", a.level), ("0", "none")):
    rn = np.random.default_rng(12345)
    Dn, Gn = [], []
    for b in B.values():
      for v in views_of(b):
        Dn += noisy_samples(v, rn, fp, level, "dec")[1]
        Gn += noisy_samples(v, rn, fp, level, "grid")[1]
    np.savez(out / f"own_{tag}.npz", **shrink(tensorize(Dn, vocab)))
    np.savez(out / f"own_t_{tag}.npz", **tensorize_t(Gn, vocab))
    print("own", tag, len(Dn), len(Gn), "mean known opp plays", round(float(np.mean([d["n_opp"] for d in Dn])), 2), flush=True)
  if not a.hf:
    return
  base = lambda c: re.sub(r"-(ev1|ev2|hero)$", "", c)
  lines = []
  with gzip.open(a.hf, "rt") as f:
    for line in f:
      r = json.loads(line)
      if r["battle_tag"] in B:
        continue
      r["team_cards"] = list(dict.fromkeys(base(c) for c in r["team_cards"]))
      r["opp_cards"] = list(dict.fromkeys(base(c) for c in r["opp_cards"]))
      for e in r["events"]:
        e[1] = base(e[1])
      lines.append(json.dumps(r))
  chunks = [(lines[i:i + 300], a.keep_other, i) for i in range(0, len(lines), 300)]
  PA, PG = [], []
  with Pool(a.procs, initializer=_init, initargs=(cards, fp)) as pool:
    for k, (A, G) in enumerate(pool.imap(_work, chunks)):
      if A is not None:
        PA.append(A)
      if G is not None:
        PG.append(G)
      if k % 40 == 0:
        print("chunk", k, "/", len(chunks), flush=True)
  for name, parts in (("hf_n.npz", PA), ("hf_t_n.npz", PG)):
    Hh = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    np.savez(out / name, **Hh)
    print(name, len(Hh["label"]), "hog", int(Hh["hog"].sum()), flush=True)
  print("PREPDONE", flush=True)


if __name__ == "__main__":
  main()
