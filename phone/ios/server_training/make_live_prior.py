"""Turn royale_placement_hist.py counts into the placement prior file used by the live
``--position-decode card_prior_legal`` (ios/policy_execution_rules.policy_position_decode).

prior(y, x | card) = (count + alpha) / sum, the "royale" prior of poe_cv_study.py.
Usage: make_live_prior.py HIST.json OUT.json [--alpha 0.5]
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
  p = argparse.ArgumentParser()
  p.add_argument("hist")
  p.add_argument("out")
  p.add_argument("--alpha", type=float, default=0.5)
  args = p.parse_args()
  h = json.load(open(args.hist))
  cards = {}
  for card, counts in sorted(h["cards"].items()):
    c = np.asarray(counts, np.float64)
    assert c.shape == (32, 18)
    q = (c + args.alpha) / (c + args.alpha).sum()
    cards[card] = np.round(q, 8).tolist()
  meta = {"source": h.get("source"), "battles": h.get("battles"), "hog26_sides": h.get("sides"), "alpha": args.alpha,
          "frame": "KataCR cells: rows y 0..31 (y = 0 enemy back line, own side at large y), columns x 0..17",
          "lanes": "every play counted at x and 17 - x (training uses lr_flip)",
          "built": "2026-11-09", "recommended_beta": 2.0,
          "offline_result": "held-out top-player games, stride 3, right card + within 1 tile + legal: "
                            "ft2a_e2 8.4% argmax / 10.2% window1_legal / 12.1% card_prior_legal (beta 2); "
                            "ft5_final 8.0% / 8.4% / 10.7% (ios/server_training/poe_cv_study.py)"}
  Path(args.out).write_text(json.dumps({"meta": meta, "cards": cards}))
  print(json.dumps({"cards": sorted(cards), "bytes": Path(args.out).stat().st_size}))


if __name__ == "__main__":
  main()
