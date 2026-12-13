"""User vs top players: card mix, placement zones, timing (from eval rows; expert side only).

Usage: style_compare.py USER_ROWS.json TOP_ROWS.json [stride]
Zones (our side is high y): enemy half y<=14, bridge/river 15-17, own front 18-23, own back >=24.
"""
import json
import sys
from collections import Counter

import numpy as np


def zone(y):
  return "enemy_half" if y <= 14 else "bridge" if y <= 17 else "own_front" if y <= 23 else "own_back"


def summarize(rows, sel):
  plays = [r for r in rows if r["kind"] == "play" and sel(r)]
  n = len(plays)
  cards = Counter(r["expert_card"] for r in plays)
  zones = Counter(zone(r["expert_y"]) for r in plays)
  by_card_zone = {}
  for c in cards:
    z = Counter(zone(r["expert_y"]) for r in plays if r["expert_card"] == c)
    by_card_zone[c] = {k: round(100 * v / cards[c]) for k, v in z.most_common()}
  defence = [r for r in plays if r["enemy_on_our_half"]]
  dcards = Counter(r["expert_card"] for r in defence)
  return {"plays": n,
          "card_share": {c: round(100 * v / n, 1) for c, v in cards.most_common()},
          "zone_share": {z: round(100 * v / n, 1) for z, v in zones.most_common()},
          "card_zone": by_card_zone,
          "defence_plays": len(defence),
          "defence_card_share": {c: round(100 * v / max(1, len(defence)), 1) for c, v in dcards.most_common()},
          "model_card_share": {c: round(100 * v / n, 1) for c, v in Counter(r["pred_card"] for r in plays).most_common()}}


def main():
  stride = int(sys.argv[3]) if len(sys.argv) > 3 else 3
  user = [r for r in json.load(open(sys.argv[1])) if r["stride"] == stride]
  top = [r for r in json.load(open(sys.argv[2])) if r["stride"] == stride]
  fh = lambda r: "OYASSU" in r["episode"] or "lan77" in r["episode"]
  out = {"user": summarize(user, lambda r: True),
         "top_OYASSU": summarize(top, lambda r: "OYASSU" in r["episode"]),
         "top_lan77": summarize(top, lambda r: "lan77" in r["episode"])}
  for k, v in out.items():
    print(f"== {k}: plays {v['plays']}, defence plays {v['defence_plays']}")
    print("   expert cards:", v["card_share"])
    print("   model cards: ", v["model_card_share"])
    print("   zones:       ", v["zone_share"])
    print("   defence cards:", v["defence_card_share"])
  json.dump(out, open("logs/style_compare.json", "w"), indent=1)


if __name__ == "__main__":
  main()
