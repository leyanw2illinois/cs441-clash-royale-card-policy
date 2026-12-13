"""Write the card-conditioned placement prior used by the PoE decode and the PoE training loss.

prior(y, x | card) = average of two normalized histograms (additive smoothing alpha per cell):
  video   expert placements of the fast_hog TRAINING episodes (perception labels, both lanes)
  royale  scraped RoyaleAPI top-ladder Hog 2.6 plays (exact positions, both lanes)
Same construction as poe_cv_study.make_priors(..., "mix").  Output JSON:
  {"meta": {...}, "cards": {card: 32x18 probabilities (rows y, cols x; own side at high y)}}
Usage: build_placement_prior.py --royale data/royale_hog26_placement_hist.json --out data/placement_prior_mix_v1.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from poe_cv_study import make_priors, video_counts  # noqa: E402


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--train-cache", default=str(Path.home() / "katacr-reproduction/data/compact_n50"))
  p.add_argument("--royale", required=True)
  p.add_argument("--alpha", type=float, default=0.5)
  p.add_argument("--source", default="mix", choices=("mix", "video", "royale"))
  p.add_argument("--out", required=True)
  args = p.parse_args()
  video = video_counts(args.train_cache)
  rj = json.load(open(args.royale))
  royale = {c: np.array(h, float) for c, h in rj["cards"].items()}
  P = make_priors(video, royale, args.alpha)
  cards = sorted({c for src, c in P if src == args.source})
  out = {"meta": {"source": args.source, "alpha": args.alpha, "train_cache": args.train_cache,
                  "video_plays": {c: int(h.sum() // 2) for c, h in video.items()},
                  "royale_battles": rj.get("battles"), "royale_plays": {c: int(h.sum() // 2) for c, h in royale.items()},
                  "frame": "KataCR cells, rows y 0..31 (own side high), cols x 0..17"},
         "cards": {c: np.round(P[(args.source, c)], 7).tolist() for c in cards}}
  Path(args.out).write_text(json.dumps(out))
  print(json.dumps({"cards": cards, "video_plays": out["meta"]["video_plays"]}))


if __name__ == "__main__":
  main()
