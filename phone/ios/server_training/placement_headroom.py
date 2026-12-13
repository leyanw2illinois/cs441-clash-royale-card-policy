"""How much placement accuracy is left on the table by a card-blind position head?

StARformer predicts select (card token), y and x (arena token) in parallel, so the
position never sees which card is being played, and y / x are independent
marginals.  This script measures, on eval_heldout.py play rows, what a
card-aware placement step would give, using only the expert placement
histogram per card from the TRAINING split (no held-out data):

* raw          model (pred_x, pred_y)
* snapK        move the model's cell to the nearest of the K most common
               training cells for the model's card (lane-symmetrised)
* oracle_snapK same but with the expert's card (upper bound for a
               card-conditioned position head that gets the card right)
* prior_top1   ignore the model's position: most common cell for the card,
               in the lane (left/right half) the model pointed at

Usage: placement_headroom.py --train-cache data/compact_n50 --rows NAME=ROWS.json [...] [--stride 3]
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

NAMES = {0: "cannon", 1: "empty", 2: "fireball", 3: "hog-rider", 4: "ice-golem", 5: "ice-spirit",
         6: "ice-spirit-evolution", 7: "musketeer", 8: "skeletons", 9: "skeletons-evolution", 10: "the-log"}
base = lambda c: NAMES.get(int(c), str(c)).replace("-evolution", "")
is_fh = lambda name: "OYASSU" in name or "lan77" in name


def histograms(cache):
  hist = defaultdict(Counter)
  for f in sorted(Path(cache).glob("*.npz")):
    if not is_fh(f.name):
      continue
    e = np.load(f)
    for i in np.where(e["act_sel"] != 0)[0]:
      if not e["act_has_xy"][i]:
        continue
      card = base(e["cards"][i][e["act_sel"][i]])
      x, y = (int(v) for v in e["act_xy"][i])
      hist[card][(x, y)] += 1
      hist[card][(17 - x, y)] += 1          # training uses lr_flip; either lane
  return hist


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--train-cache", required=True)
  p.add_argument("--rows", action="append", required=True)
  p.add_argument("--stride", type=int, default=3)
  p.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 5, 8, 12])
  args = p.parse_args()
  hist = histograms(args.train_cache)
  top = {c: [cell for cell, _ in h.most_common()] for c, h in hist.items()}
  cover = {c: {k: sum(n for _, n in h.most_common(k)) / sum(h.values()) for k in args.ks} for c, h in hist.items()}
  print("training placement concentration (share of expert plays on the K most common cells, both lanes):")
  for c in sorted(cover):
    print(f"  {c:11s} n={sum(hist[c].values()) // 2:5d} " + " ".join(f"top{k}={100 * v:.0f}%" for k, v in cover[c].items()))

  cheb = lambda a, b: max(abs(a[0] - b[0]), abs(a[1] - b[1]))

  def snap(card, cell, k):
    cands = top.get(card, [])[:k]
    if not cands:
      return cell
    return min(cands, key=lambda m: (cheb(m, cell), -hist[card][m]))

  def prior_lane(card, cell):
    for m in top.get(card, []):
      if (m[0] < 9) == (cell[0] < 9):
        return m
    return cell

  for spec in args.rows:
    name, path = spec.split("=", 1)
    rows = [r for r in json.load(open(path)) if r["stride"] == args.stride and r["kind"] == "play" and is_fh(r["episode"])]
    n = len(rows)
    w1 = lambda pred, r: cheb(pred, (r["expert_x"], r["expert_y"])) <= 1
    res = {}
    res["raw"] = [w1((r["pred_x"], r["pred_y"]), r) for r in rows]
    res["prior_top1_lane"] = [w1(prior_lane(r["pred_card"], (r["pred_x"], r["pred_y"])), r) for r in rows]
    for k in args.ks:
      res[f"snap{k}"] = [w1(snap(r["pred_card"], (r["pred_x"], r["pred_y"]), k), r) for r in rows]
      res[f"oracle_snap{k}"] = [w1(snap(r["expert_card"], (r["pred_x"], r["pred_y"]), k), r) for r in rows]
    card_ok = [r["pred_card"] == r["expert_card"] for r in rows]
    print(f"\n{name} stride {args.stride}: fast_hog play anchors n={n}, card match {100 * np.mean(card_ok):.1f}%")
    for key, flags in res.items():
      both = np.mean([f and c for f, c in zip(flags, card_ok)])
      cond = np.mean([f for f, c in zip(flags, card_ok) if c]) if any(card_ok) else float("nan")
      print(f"  {key:18s} within1={100 * np.mean(flags):5.1f}%  card&within1={100 * both:5.1f}%  within1|card_ok={100 * cond:5.1f}%")
    print("  per expert card (raw within1 | oracle_snap3 within1 | n):")
    by = defaultdict(list)
    for r, f, o in zip(rows, res["raw"], res["oracle_snap3"] if "oracle_snap3" in res else res["raw"]):
      by[r["expert_card"]].append((f, o))
    for c in sorted(by, key=lambda c: -len(by[c])):
      v = np.array(by[c], float)
      print(f"    {c:11s} raw={100 * v[:, 0].mean():5.1f}%  oracle_snap3={100 * v[:, 1].mean():5.1f}%  n={len(v)}")


if __name__ == "__main__":
  main()
