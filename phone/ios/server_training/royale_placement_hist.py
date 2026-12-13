"""Placement histograms of top-ladder Hog 2.6 players from scraped RoyaleAPI replays.

Every own play of a Hog 2.6 side is mapped to the KataCR cell frame (own side at high y, 18 x 32,
same rotation rule as plays_ceiling.py) and counted per card, in both lanes (x and 17 - x, like the
lr_flip used in training).  Output: {"source", "battles", "sides", "cards": {card: 32x18 counts}}.
Usage: royale_placement_hist.py OUT.json FILE.json [FILE.json ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plays_ceiling import SPELLS, base, battle_sides  # noqa: E402


def main():
  out_path, files = sys.argv[1], sys.argv[2:]
  battles = {}
  for f in files:
    for b in json.load(open(f)):
      battles[b["battle_tag"]] = b
  H, sides = {}, 0
  for b in battles.values():
    for side in battle_sides(b):
      own = [e for e in b["events"] if e.get("card") and not e.get("is_ability") and e.get("x") is not None
             and e["side"] == side]
      troops = [e["y"] for e in own if base(e["card"]) not in SPELLS]
      if len(own) < 6 or not troops:
        continue
      flip = np.median(troops) < 16000
      sides += 1
      for e in own:
        x, y = (17 - e["x"] // 1000, 31 - e["y"] // 1000) if flip else (e["x"] // 1000, e["y"] // 1000)
        if not (0 <= x < 18 and 0 <= y < 32):
          continue
        h = H.setdefault(base(e["card"]), np.zeros((32, 18)))
        h[y, x] += 1
        h[y, 17 - x] += 1
  Path(out_path).write_text(json.dumps({"source": "royaleapi_hog26_top", "battles": len(battles), "sides": sides,
                                        "cards": {c: h.astype(int).tolist() for c, h in H.items()}}))
  print(json.dumps({"battles": len(battles), "sides": sides, "plays": {c: int(h.sum() // 2) for c, h in H.items()}}))


if __name__ == "__main__":
  main()
