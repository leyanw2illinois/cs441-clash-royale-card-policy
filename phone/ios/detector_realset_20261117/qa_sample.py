"""Random audit sample of relabelled boxes (kept frames only) for the residual-error estimate.

Stratified by (card, side): up to --per-opp crops for each opponent card and --per-own for each of our cards, one box
per track where possible (random track, random box).  Sheets of 40 numbered crops (8 x 5, 40 % margin, followed box
drawn); under each crop: id, assigned label (card, OPP/OWN), teacher class + conf.  The sample list is saved to
<root>/<out>/audit_sample.json for recording the verdicts.
Usage: qa_sample.py ROOT [--per-opp 8] [--per-own 6] [--seed 1] [--out qa_audit]
"""
import argparse
import json
import pickle
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rs_common as R  # noqa: E402
from qa_sheets import crop  # noqa: E402

CW, CH, TH = 150, 150, 34


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("root", type=Path)
  ap.add_argument("--per-opp", type=int, default=8)
  ap.add_argument("--per-own", type=int, default=6)
  ap.add_argument("--seed", type=int, default=1)
  ap.add_argument("--out", default="qa_audit")
  a = ap.parse_args()
  rnd = random.Random(a.seed)
  out = a.root / a.out
  out.mkdir(parents=True, exist_ok=True)
  pool = defaultdict(lambda: defaultdict(list))      # (card, side) -> (tag, tid) -> [(step, label)]
  for f in sorted((a.root / "_labels").glob("*.pkl")):
    g = pickle.load(open(f, "rb"))
    tr = {t["id"]: t for t in g["tracks"]}
    for fr in g["frames"]:
      if fr["drops"]:
        continue
      for l in fr["labels"]:
        if l["src"] == "track":
          t = tr[l["tid"]]
          pool[(t["card"], t["side"])][(g["tag"], l["tid"])].append((fr["step"], l, fr["T"] - t["t_on"], t["kind"]))
  sample = []
  for key in sorted(pool):
    tracks = list(pool[key].items())
    rnd.shuffle(tracks)
    k = a.per_opp if key[1] == 1 else a.per_own
    picks = []
    i = 0
    while len(picks) < k and i < 4 * k and tracks:
      (tag, tid), boxes = tracks[i % len(tracks)]
      b = rnd.choice(boxes)
      if (tag, b[0], tid) not in {(p[0], p[1][0], p[2]) for p in picks}:
        picks.append((tag, b, tid))
      i += 1
    for tag, (step, l, age, kind), tid in picks:
      sample.append({"id": len(sample), "card": key[0], "side": "opp" if key[1] else "own", "game": tag, "step": step,
                     "tid": tid, "age": round(age, 1), "kind": kind, "xyxy": l["xyxy"],
                     "orig_cls": R.NAMES[l["orig_cls"]], "orig_conf": round(l["orig_conf"], 2), "verdict": None})
  for si in range(0, len(sample), 40):
    tiles = []
    for s in sample[si:si + 40]:
      im = cv2.imread(str(a.root / "_frames" / s["game"] / f"{s['step']:05d}.jpg"))
      c = cv2.resize(crop(im, s["xyxy"]), (CW, CH))
      t = np.zeros((CH + TH, CW, 3), np.uint8)
      t[:CH] = c
      cv2.putText(t, f"{s['id']} {s['card'][:12]} {s['side'].upper()}", (2, CH + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                  (0, 255, 255), 1)
      cv2.putText(t, f"{s['orig_cls'][:13]} {s['orig_conf']:.2f} {s['kind']}", (2, CH + 28), cv2.FONT_HERSHEY_SIMPLEX,
                  0.36, (255, 255, 255), 1)
      tiles.append(t)
    while len(tiles) % 8:
      tiles.append(np.zeros((CH + TH, CW, 3), np.uint8))
    rows = [np.concatenate(tiles[i:i + 8], 1) for i in range(0, len(tiles), 8)]
    cv2.imwrite(str(out / f"audit_{si // 40}.png"), np.concatenate(rows, 0))
  (out / "audit_sample.json").write_text(json.dumps(sample, indent=1))
  print(len(sample), "crops")


if __name__ == "__main__":
  main()
