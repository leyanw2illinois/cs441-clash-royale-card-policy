"""Visual checks for the realset_rf full-class build (2026-11-17).  Read-only on the Roboflow data; writes
contact sheets (PNG) to --out (scratch folder).

Modes
  ownside  : own-side NORMAL unit labels where the base detector (saved run, conf >= 0.5) disagrees
             (label says X, detector says Y, flips side, or finds nothing).  Up to --per-card cases per Roboflow
             class, one sheet per class.  Each tile: arena crop around the label, GT box green with the Roboflow /
             KataCR name, best detector box red (conf >= 0.1, any class) with class, conf and side.
  enemyref : same layout for enemy-side labels of chosen classes where the detector AGREES (reference look).
  review   : classes with review: true in the class map; up to --per-card crops each.
  rfclass  : arbitrary Roboflow classes (--classes A,B,...), any side.

Usage: python -I realset_rf_inspect.py MODE --out DIR [--classes ...] [--per-card 4] [--seed 0]
"""
import argparse, collections, json, random, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KATACR = Path.home() / "tools/KataCR"
DATA = Path.home() / "tools/datasets/roboflow_inkgames_v27"
RUN = Path.home() / "tools/datasets/eval_out/det_v0713_inkgames_v27.jsonl"
NON_UNIT = {"king-tower", "queen-tower", "cannoneer-tower", "dagger-duchess-tower", "dagger-duchess-tower-bar",
            "tower-bar", "king-tower-bar", "bar", "bar-level", "clock", "emote", "text", "elixir", "selected",
            "skeleton-king-bar", "evolution-symbol", "ice-spirit-evolution-symbol", "dirt", "skeleton-king-skill",
            "tesla-evolution-shock"}


def iou(a, b):
  ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
  inter = ix * iy
  u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
  return inter / u if u > 0 else 0.0


def base(c):
  return c[:-len("-evolution")] if c and c.endswith("-evolution") else c


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("mode", choices=["ownside", "enemyref", "review", "rfclass"])
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--classes", default="")
  ap.add_argument("--per-card", type=int, default=4)
  ap.add_argument("--min-n", type=int, default=15)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--classmap", type=Path, default=HERE / "roboflow_inkgames_v27_classmap.json")
  a = ap.parse_args()
  sys.path.insert(0, str(KATACR))
  import cv2
  import numpy as np
  from katacr.build_dataset.utils.split_part import process_part
  cmap = {r["roboflow"]: r for r in json.load(open(a.classmap))}
  want = set(c for c in a.classes.split(",") if c)
  rng = random.Random(a.seed)
  cases = collections.defaultdict(list)          # rf class -> [(file, gt, best_pred, verdict)]
  for line in open(RUN):
    d = json.loads(line)
    if "skipped" in d:
      continue
    preds = [p for p in d["pred"] if p["cls"] not in NON_UNIT]
    for g in d["gt"]:
      r = cmap[g["rf"]]
      if a.mode in ("ownside", "enemyref"):
        if g["katacr"] in NON_UNIT or not g["base"] or g["variant"] != "normal":
          continue
        if a.mode == "ownside" and g["side"] != "own":
          continue
        if a.mode == "enemyref" and (g["side"] != "enemy" or g["rf"] not in want):
          continue
        if a.mode == "ownside" and want and g["rf"] not in want:
          continue
      elif a.mode == "review" and not r["review"]:
        continue
      elif a.mode == "rfclass" and g["rf"] not in want:
        continue
      cand = [p for p in preds if iou(g["box"], p["box"]) >= 0.3]
      hi = [p for p in cand if p["conf"] >= 0.5]
      best = max(hi or cand, key=lambda p: (iou(g["box"], p["box"]) * p["conf"]), default=None)
      if best is None or best["conf"] < 0.5:
        verdict = "none"
      elif base(best["cls"]) != g["base"]:
        verdict = "wrong"
      elif (best["bel"] == 1) != (g["side"] == "enemy"):
        verdict = "sideflip"
      else:
        verdict = "ok"
      if a.mode == "ownside" and verdict == "ok":
        continue
      if a.mode == "enemyref" and verdict != "ok":
        continue
      cases[g["rf"]].append((d["file"], g, best, verdict))
  a.out.mkdir(parents=True, exist_ok=True)
  index = {}
  cache = {}
  for rf, lst in sorted(cases.items(), key=lambda kv: -len(kv[1])):
    if a.mode == "ownside" and len(lst) < a.min_n:
      continue
    # spread over verdicts and files
    rng.shuffle(lst)
    byv = collections.defaultdict(list)
    for c in lst:
      byv[c[3]].append(c)
    pick, seen = [], set()
    while len(pick) < a.per_card and any(byv.values()):
      for v in list(byv):
        while byv[v]:
          c = byv[v].pop()
          if c[0] not in seen:
            pick.append(c); seen.add(c[0]); break
        if len(pick) >= a.per_card:
          break
    tiles = []
    for f, g, best, verdict in pick:
      if f not in cache:
        split, name = f.split("/", 1)
        cache[f] = process_part(cv2.imread(str(DATA / split / "images" / name)), 2)
      arena = cache[f]
      ah, aw = arena.shape[:2]
      x0, y0, x1, y1 = g["box"]
      cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
      half = max(48, 1.3 * max(x1 - x0, y1 - y0))
      X0, Y0 = int(max(0, cx - half)), int(max(0, cy - half))
      X1, Y1 = int(min(aw, cx + half)), int(min(ah, cy + half))
      im = arena[Y0:Y1, X0:X1].copy()
      s = 300 / max(im.shape[:2])
      im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
      im = cv2.copyMakeBorder(im, 0, 300 - im.shape[0] + 60, 0, 300 - im.shape[1], cv2.BORDER_CONSTANT, value=(30, 30, 30))
      def rect(b, col):
        p0 = (int((b[0] - X0) * s), int((b[1] - Y0) * s)); p1 = (int((b[2] - X0) * s), int((b[3] - Y0) * s))
        cv2.rectangle(im, p0, p1, col, 2)
      rect(g["box"], (0, 255, 0))
      if best:
        rect(best["box"], (0, 0, 255))
      t1 = f"GT {g['rf']}->{g['katacr']} ({g['side']}) y={cy / ah:.2f}"
      t2 = (f"DET {best['cls']} {best['conf']:.2f} {'enemy' if best['bel'] else 'own'} [{verdict}]" if best
            else "DET nothing >=0.1")
      cv2.putText(im, t1, (3, 318), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1, cv2.LINE_AA)
      cv2.putText(im, t2, (3, 342), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 255), 1, cv2.LINE_AA)
      tiles.append(im)
    while len(tiles) % 4:
      tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    sheet = np.vstack(rows)
    p = a.out / f"{a.mode}_{rf}.png"
    cv2.imwrite(str(p), sheet)
    index[rf] = {"cases": len(lst), "verdicts": dict(collections.Counter(c[3] for c in lst)),
                 "shown": [(c[0], c[3]) for c in pick], "sheet": str(p)}
  json.dump(index, open(a.out / f"{a.mode}_index.json", "w"), indent=1)
  for rf, v in index.items():
    print(f"{rf:20s} {v['cases']:4d} {v['verdicts']}")


if __name__ == "__main__":
  main()
