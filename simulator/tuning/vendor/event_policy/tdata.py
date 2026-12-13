"""Timing data: every usable side is sampled on a 0.5 s grid ("should I play in the next 0.5 s?").

Same sampling as timing.py (kept for the old result) plus the time to the next own play, which gives a
discrete-time survival target (T_EDGES bins) instead of a single yes/no, and the next card / cell.

Caches (server):  prep:  tdata.py --own "data/raw/*.json" --hf PATH/battles.jsonl.gz --out cache [--keep-other 0.12]
  own_t.npz : all our self-collected sides, full grid (evaluation = its Hog 2.6 samples; also own-only CV training)
  hf_t.npz  : public corpus, TRAINING ONLY - Hog 2.6 sides on the full grid, other decks sub-sampled (--keep-other)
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

from data import DTYPES, K_HIST, Vocab, compact_to_battle, cost_of, fold_of, load_battles, side_view, tensorize

T_EDGES = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0])       # time-to-next-own-play bins -> 9 classes
N_BINS = len(T_EDGES) + 1


def gain(a, b):
  """Elixir generated between match times a and b (exact across the x2 / x3 switches at 120 s / 240 s)."""
  g = 0.0
  for lo, hi, r in ((0.0, 120.0, 1.0), (120.0, 240.0, 2.0), (240.0, 1e9, 3.0)):
    g += max(0.0, min(b, hi) - max(a, lo)) * r
  return g / 2.8


def grid_samples(view, step=0.5, keep=1.0, rng=None, k_hist=K_HIST):
  """Grid samples of one side.  ``keep`` < 1 keeps a random subset (other decks of the big corpus)."""
  deck, ev = view["deck"], view["events"]
  out = []
  el = [5.0, 5.0]
  t_prev = 0.0
  own_plays, hist = [], []
  last_t = [0.0, 0.0]
  own_ev = [e for e in ev if e[1] == 0]
  if len(own_ev) < 6:
    return out
  ot = np.array([e[0] for e in own_ev])
  i = 0
  t = None
  t_end = ev[-1][0]
  n_opp = 0

  def push(e):
    nonlocal t_prev, n_opp
    for k in (0, 1):
      el[k] = min(10.0, el[k] + gain(t_prev, e[0]))
    t_prev = e[0]
    el[e[1]] = max(0.0, el[e[1]] - cost_of(e[2])); last_t[e[1]] = e[0]; hist.append(e)
    if e[1] == 0:
      own_plays.append(e[2] if e[2] in deck else None)
    else:
      n_opp += 1

  while True:
    if t is None:
      if len(own_plays) >= 4:
        t = hist[-1][0] + step * 0.5
      else:
        if i >= len(ev):
          break
        push(ev[i]); i += 1
        continue
    if t > t_end:
      break
    while i < len(ev) and ev[i][0] <= t:
      push(ev[i]); i += 1
    recent = own_plays[-4:]
    if None not in recent and len(set(recent)) == 4 and (keep >= 1.0 or rng.random() < keep):
      e_now = [min(10.0, el[k] + gain(t_prev, t)) for k in (0, 1)]
      hand = [c for c in deck if c not in recent]
      j = int(np.searchsorted(ot, t, side="right"))                    # next own play strictly after t
      if j < len(ot):
        nxt = own_ev[j]
        dtn = float(nxt[0] - t)
        nlab = hand.index(nxt[2]) if nxt[2] in hand else -1
        cell = (nxt[4], nxt[5])
      else:
        dtn, nlab, cell = 1e3, -1, (0, 0)
      out.append({"battle": view["battle"], "side": view["side"], "player": view["player"], "is_hog26": view["is_hog26"],
                  "t": t, "e_own": e_now[0], "e_opp": e_now[1], "dt_own": t - last_t[0], "dt_opp": t - last_t[1],
                  "hand": hand, "hand_var": [deck[c] for c in hand], "next": recent[0], "label": max(nlab, 0),
                  "card": hand[max(nlab, 0)], "cell": cell, "hist": hist[-k_hist:], "n_own": len(own_plays),
                  "n_opp": n_opp, "dtn": dtn, "nlab": nlab, "play": dtn <= step})
    t += step
  return out


def tensorize_t(D, vocab):
  A = {k: v.astype(DTYPES[k]) for k, v in tensorize(D, vocab).items()}
  dtn = np.array([d["dtn"] for d in D], np.float32)
  A["dtn"] = np.minimum(dtn, 60.0).astype(np.float16)
  A["tbin"] = np.searchsorted(T_EDGES, dtn, side="left").astype(np.int8)      # 0: within 0.5 s ... 8: later than 8 s
  A["nlab"] = np.array([d["nlab"] for d in D], np.int8)
  A["dt_opp"] = np.minimum(np.array([d["dt_opp"] for d in D], np.float32), 60.0).astype(np.float16)
  A["t"] = np.array([d["t"] for d in D], np.float32)
  return A


def own_samples(pattern=None, step=0.5):
  B = load_battles(pattern)
  D = []
  for b in B.values():
    for side in ("team", "opponent"):
      v = side_view(b, side)
      if v is not None:
        D += grid_samples(v, step)
  return B, D


_V = None


def _init(cards):
  global _V
  _V = Vocab(cards=cards)


def _work(args):
  lines, keep, seed = args
  rng = np.random.default_rng(seed)
  D = []
  for line in lines:
    b = compact_to_battle(json.loads(line))
    for side in ("team", "opponent"):
      v = side_view(b, side)
      if v is not None:
        D += grid_samples(v, 0.5, 1.0 if v["is_hog26"] else keep, rng)
  if not D:
    return None
  A = tensorize_t(D, _V)
  A["battle_hash"] = np.array([zlib.crc32(d["battle"].encode()) & 0x7FFFFFFF for d in D], np.int32)
  return A


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--own", required=True)
  p.add_argument("--hf", default="")
  p.add_argument("--out", required=True)
  p.add_argument("--keep-other", type=float, default=0.12)
  p.add_argument("--procs", type=int, default=14)
  p.add_argument("--limit", type=int, default=0)
  a = p.parse_args()
  out = Path(a.out)
  cards = json.loads((out / "vocab.json").read_text())                 # vocabulary of the card model (prep_big.py)
  vocab = Vocab(cards=cards)
  B, D = own_samples(a.own)
  A = tensorize_t(D, vocab)
  np.savez(out / "own_t.npz", **A, battle=np.array([d["battle"] for d in D]), player=np.array([d["player"] for d in D]),
           fold_battle=fold_of(D, 5, "battle"))
  print("own samples", len(D), "hog", int(A["hog"].sum()), "play rate hog", float((A["tbin"][A["hog"]] == 0).mean()), flush=True)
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
      if a.limit and len(lines) >= a.limit:
        break
  chunks = [(lines[i:i + 300], a.keep_other, i) for i in range(0, len(lines), 300)]
  parts = []
  with Pool(a.procs, initializer=_init, initargs=(cards,)) as pool:
    for k, r in enumerate(pool.imap(_work, chunks)):
      if r is not None:
        parts.append(r)
      if k % 40 == 0:
        print("chunk", k, "/", len(chunks), flush=True)
  Hh = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
  np.savez(out / "hf_t.npz", **Hh)
  print("hf samples", len(Hh["label"]), "hog", int(Hh["hog"].sum()), "bytes", sum(v.nbytes for v in Hh.values()), flush=True)
  print("PREPDONE", flush=True)


if __name__ == "__main__":
  main()
