"""Play-level held-out score for a detector pair (author combo: two YOLO models + NMS 0.6).

hit = the played card's unit class (Hero -> base, evolution variant allowed, multi-unit cards -> their units)
appears with conf >= --conf within --radius cells of the play cell in any frame 0.4-4 s after the play.
fp  = confident (>= --conf) enemy-belong troop boxes whose class no opponent deck card can produce.
"""
import argparse, json, os, sys
from collections import Counter, defaultdict
from pathlib import Path
HOME = Path.home()
os.environ.setdefault("KATACR_DATASET", str(HOME / "katacr-detector/data/Clash-Royale-Detection-Dataset"))
sys.path.insert(0, str(HOME / "katacr-reproduction/KataCR"))
import numpy as np, torch, torchvision, cv2
p = argparse.ArgumentParser()
p.add_argument("--set", default=str(HOME / "katacr-detector/data/play_eval"))
p.add_argument("--pair", nargs=2, action="append", required=True, metavar=("NAME", "D1,D2"))
p.add_argument("--conf", type=float, default=0.6)
p.add_argument("--radius", type=float, default=4.0)
p.add_argument("--out", required=True)
args = p.parse_args()
from katacr.yolov8.train import YOLO_CR
from katacr.constants import label_list as L
from katacr.policy.perceptron.utils import pixel2cell
unit2idx, idx2unit = L.unit2idx, L.idx2unit
NON_TROOP = set(L.spell_unit_list) | set(L.other_unit_list) | set(L.background_item_list) | set(L.object_unit_list) | set(L.tower_unit_list) | {"dirt", "bomb"}
EXTRA = {"hog-rider": {"hog"}, "skeletons": {"skeleton"}, "skeleton-army": {"skeleton"}, "guards": {"guard"},
  "archers": {"archer"}, "elite-barbarians": {"elite-barbarian"}, "barbarians": {"barbarian"},
  "goblin-gang": {"goblin", "spear-goblin"}, "goblin-barrel": {"goblin"}, "skeleton-barrel": {"skeleton"},
  "barbarian-barrel": {"barbarian"}, "battle-ram": {"barbarian"}, "witch": {"skeleton"}, "tombstone": {"skeleton"},
  "graveyard": {"skeleton"}, "furnace": {"fire-spirit"}, "royal-delivery": {"royal-recruit"},
  "giant-skeleton": {"bomb"}, "balloon": {"bomb"}, "miner": {"dirt"}, "lumberjack": {"rage"}, "little-prince": {"royal-guardian"}}
def strip(c):
  for s in ("-ev1", "-ev2", "-hero"):
    if c.endswith(s): return c[:-len(s)]
  return c
def units_of(card, main_only=False):
  b = strip(card); n = {b, b.rstrip("s")}
  if not main_only: n |= EXTRA.get(b, set())
  n |= {x + "-evolution" for x in list(n)}
  return {x for x in n if x in unit2idx}
class Combo:
  def __init__(self, paths):
    self.models = [YOLO_CR(p, task="detect") for p in paths]
  def __call__(self, img):
    preds = []
    for m in self.models:
      r = m.predict(img, verbose=False, conf=0.1, device=0)[0]
      b = r.orig_boxes.clone() if hasattr(r, "orig_boxes") else r.boxes.data.clone()
      for i in range(len(b)):
        b[i, 5] = unit2idx[r.names[int(b[i, 5])]]
        preds.append(b[i])
    if not preds: return np.zeros((0, 7))
    preds = torch.stack(preds).reshape(-1, 7)
    keep = torchvision.ops.nms(preds[:, :4].float(), preds[:, 4].float(), 0.6)
    return preds[keep].cpu().numpy()
plays = json.load(open(Path(args.set) / "plays.json"))["plays"]
result = {}
for name, spec in args.pair:
  combo = Combo(spec.split(","))
  per_card = defaultdict(Counter); fp = Counter(); frames = 0; hits = Counter()
  for pl in plays:
    want = {unit2idx[u] for u in units_of(pl["card"], main_only=not pl["single_unit"] and False)}
    deck_units = set().union(*[units_of(c) for c in pl["opp_deck"]])
    cell = np.array(pl["cell"]); hit_any = hit_enemy = False; best = 0.0
    for fr in pl["frames"]:
      img = cv2.imread(str(Path(args.set) / "images" / fr["file"]))
      d = combo(img); frames += 1
      for x0, y0, x1, y1, conf, cls, bel in d:
        cls = int(cls); nm = idx2unit[cls]
        c = pixel2cell(np.array([(x0 + x1) / 2, (y0 + y1) / 2]))
        if cls in want and np.linalg.norm(c - cell) <= args.radius:
          best = max(best, float(conf))
          if conf >= args.conf:
            hit_any = True; hit_enemy |= int(bel) == 1
        if conf >= args.conf and int(bel) == 1 and nm not in NON_TROOP and nm not in deck_units:
          fp[nm] += 1
    key = strip(pl["card"]) + ("-hero" if pl["card"].endswith("-hero") else "")
    per_card[key]["plays"] += 1; per_card[key]["hit"] += hit_any; per_card[key]["hit_enemy"] += hit_enemy
    hits["plays"] += 1; hits["hit"] += hit_any; hits["hit_enemy"] += hit_enemy
    pl.setdefault("best", {})[name] = round(best, 3)
  result[name] = {"plays": hits["plays"], "hit": hits["hit"], "hit_enemy": hits["hit_enemy"], "frames": frames,
                  "fp_boxes": sum(fp.values()), "fp_per_frame": sum(fp.values()) / max(frames, 1),
                  "fp_top": fp.most_common(12), "per_card": {k: dict(v) for k, v in per_card.items()}}
  print(name, {k: result[name][k] for k in ("plays", "hit", "hit_enemy", "fp_boxes", "fp_per_frame")}, flush=True)
json.dump({"conf": args.conf, "radius": args.radius, "result": result,
           "best_conf_per_play": [{"play": p["play"], "card": p["card"], **p.get("best", {})} for p in plays]},
          open(args.out, "w"), indent=1)
