"""Behavioural (counterfactual) test: does the policy REACT to an opponent play?

Take real decision states in which the opponent has not played for >= 6 s, insert ONE synthetic opponent play
(e.g. Giant at the back of the left lane 1.5 s ago) and compare the model's output with and without it:
  * P(card) for each hand card (averaged over the states where that card is in hand);
  * where the response card would be placed (same lane as the threat? which zone?).
Everything else in the state is untouched.  Usage: probe_counter.py CKPT.pt [--n 3000]
"""
import argparse
import copy
import json
from collections import Counter, defaultdict

import numpy as np
import torch

import train as T
from data import HOG26, build_decisions, cost_of, load_battles, tensorize, K_HIST
from eval_external import load_model
from model import W, H

SCEN = {   # name: (card, (x_left, x_right), y)  - cells are the most common real ones; frame: enemy king y=0, ours y=31
  "hog-rider at the bridge": ("hog-rider", (1, 16), 14),
  "goblin-barrel on our tower": ("goblin-barrel", (3, 14), 25),
  "balloon at the bridge": ("balloon", (1, 16), 14),
  "giant at the bridge": ("giant", (3, 14), 14),
  "giant behind the king": ("giant", (8, 9), 0),
  "golem behind the king": ("golem", (8, 9), 0),
  "royal-giant at the bridge": ("royal-giant", (3, 14), 14),
  "skeleton-army at the bridge": ("skeleton-army", (3, 14), 14),
  "miner on our tower": ("miner", (1, 16), 25),
  "control: skeletons behind the king": ("skeletons", (8, 9), 0),
}
AGES = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0]


ZERO_VAR = False
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def zone(y):
  return "enemy side" if y < 15 else "bridge/front" if y <= 20 else "middle" if y <= 25 else "back"


def insert(d, card, x, y, age):
  d = copy.copy(d)
  d["hist"] = (list(d["hist"]) + [(d["t"] - age, 1, card, 0, x, y)])[-K_HIST:]
  d["dt_opp"] = age; d["e_opp"] = max(0.0, d["e_opp"] - cost_of(card)); d["n_opp"] = d["n_opp"] + 1
  return d


@torch.no_grad()
def run(model, vocab, D):
  A = tensorize(D, vocab)
  if ZERO_VAR:                       # models pre-trained on the public corpus never saw evolution / hero flags
    A["h_var"][:] = 0; A["hand_var"][:] = 0
  b = T.to_dev(A, np.arange(len(D)), DEV)
  logits, lp = model.all_placements(b)
  p = logits.softmax(-1).cpu().numpy()
  cells = torch.stack([T.window_decode(lp[:, k]) for k in range(4)], 1).cpu().numpy()
  return p, cells


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("ckpt"); ap.add_argument("--n", type=int, default=3000); ap.add_argument("--out", default="out/probe_counter.json")
  ap.add_argument("--zero-var", action="store_true")
  a = ap.parse_args()
  global ZERO_VAR
  ZERO_VAR = a.zero_var
  model, vocab = load_model(a.ckpt, DEV)
  D = [d for d in build_decisions(load_battles()) if d["is_hog26"] and d["dt_opp"] >= 6 and d["e_own"] >= 5]
  rng = np.random.default_rng(0)
  D = [D[i] for i in rng.choice(len(D), min(a.n, len(D)), replace=False)]
  p0, c0 = run(model, vocab, D)
  rep = {"n_states": len(D)}

  def card_means(p):
    s, n = defaultdict(float), Counter()
    for d, row in zip(D, p):
      for c, v in zip(d["hand"], row):
        s[c] += float(v); n[c] += 1
    return {c: s[c] / n[c] for c in HOG26}

  base = card_means(p0)
  rep["baseline"] = base
  order = ["cannon", "musketeer", "the-log", "ice-golem", "skeletons", "ice-spirit", "fireball", "hog-rider"]
  print("P(card | in hand), averaged over", len(D), "free states (opponent idle >= 6 s)")
  print(f"{'':34s}" + "".join(f"{c[:9]:>10s}" for c in order))
  print(f"{'no opponent play (baseline)':34s}" + "".join(f"{base[c]:10.2f}" for c in order))
  for name, (card, xs, y) in SCEN.items():
    rep[name] = {}
    best = (0.0, None, None)
    for age in AGES:
      runs = [run(model, vocab, [insert(d, card, x, y, age) for d in D]) for x in xs]
      m = [card_means(p) for p, _ in runs]
      mean = {c: (m[0][c] + m[1][c]) / 2 for c in HOG26}
      rep[name][str(age)] = mean
      print(f"{name[:25]:25s} {age:4.1f}s ago" + "".join(f"{mean[c]:10.2f}" for c in order))
      for c in HOG26:
        if c != "hog-rider" and mean[c] - base[c] > best[0]:
          best = (mean[c] - base[c], c, (age, runs))
    if best[1] is not None and xs[0] <= 7:                       # lane following of the most boosted card
      top, (age, runs) = best[1], best[2]
      same, zc, n = 0, Counter(), 0
      for x, (_, cells) in zip(xs, runs):
        for d, row in zip(D, cells):
          if top in d["hand"]:
            cell = int(row[d["hand"].index(top)]); py, px = cell // W, cell % W
            same += (px <= 8) == (x <= 8); zc[zone(py)] += 1; n += 1
      rep[name]["response"] = {"card": top, "age": age, "boost": best[0], "same_lane": same / n, "zones": {k: v / n for k, v in zc.items()}}
      print(f"    -> strongest response: {top} at {age}s (+{best[0]:.2f}); placed in the threat's lane {same / n:.2f}; zones " +
            ", ".join(f"{k} {v / n:.2f}" for k, v in zc.most_common(3)))
    elif best[1] is not None:
      top, (age, runs) = best[1], best[2]
      zc, n = Counter(), 0
      for _, cells in runs:
        for d, row in zip(D, cells):
          if top in d["hand"]:
            zc[zone(int(row[d["hand"].index(top)]) // W)] += 1; n += 1
      print(f"    -> strongest response: {top} at {age}s (+{best[0]:.2f}); zones " + ", ".join(f"{k} {v / n:.2f}" for k, v in zc.most_common(3)))
  json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
  main()
