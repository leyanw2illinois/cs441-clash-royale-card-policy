"""Draw the labels of the realset_rf build on chosen frames (GT boxes green, pseudo boxes magenta) for eyeballing.
GT and pseudo classes are disjoint by construction, so the colour comes from build_summary.json's pseudo_classes.
Picks frames from different source groups (some 2v2, some with unmapped units, some with evolution / hero).
Usage: python -I realset_rf_draw.py --out DIR [--data ~/tools/datasets/realset_rf_20261117] [--n 12] [--seed 1]
"""
import argparse, json, random, sys
from pathlib import Path

KATACR = Path.home() / "tools/KataCR"


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--data", type=Path, default=Path.home() / "tools/datasets/realset_rf_20261117")
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--n", type=int, default=12)
  ap.add_argument("--seed", type=int, default=1)
  ap.add_argument("--frames", default="", help="comma list of image stems to draw instead of a random pick")
  a = ap.parse_args()
  sys.path.insert(0, str(KATACR))
  import cv2
  import numpy as np
  from katacr.constants.label_list import idx2unit
  pseudo = set(json.load(open(a.data / "build_summary.json"))["pseudo_classes"])
  man = [json.loads(l) for l in open(a.data / "manifest.jsonl")]
  rng = random.Random(a.seed)
  if a.frames:
    want = set(a.frames.split(","))
    pick = [r for r in man if Path(r["image"]).stem in want]
  else:
    rng.shuffle(man)
    pick, groups = [], set()
    quotas = [lambda r: r["is_2v2"], lambda r: not r["is_2v2"], lambda r: r["has_unmapped"],
              lambda r: r["n_hero"] + r["n_evolution"] > 0]
    for i in range(a.n):
      q = quotas[i % len(quotas)]
      for r in man:
        g = r["group"].split("#")[0] if r["group"].startswith("vid_") else r["group"]
        if g not in groups and q(r) and r not in pick:
          pick.append(r); groups.add(g); break
  a.out.mkdir(parents=True, exist_ok=True)
  tiles = []
  for r in pick:
    img = cv2.imread(str(a.data / r["image"]))
    h, w = img.shape[:2]
    for line in (a.data / r["image"]).with_suffix(".txt").read_text().split("\n"):
      p = line.split()
      if not p:
        continue
      c = idx2unit[int(p[0])]; cx, cy, bw, bh = (float(t) for t in p[1:5]); bel = int(p[5])
      x0, y0, x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h), int((cx + bw / 2) * w), int((cy + bh / 2) * h)
      col = (255, 0, 255) if c in pseudo else (0, 255, 0)
      cv2.rectangle(img, (x0, y0), (x1, y1), col, 1)
      txt = f"{c}{'' if c in pseudo else (' E' if bel else ' O')}"
      if c not in pseudo or c not in ("bar", "bar-level", "tower-bar"):
        cv2.putText(img, txt, (x0, max(8, y0 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.33, col, 1, cv2.LINE_AA)
    head = f"{Path(r['image']).stem[:34]} {'2v2' if r['is_2v2'] else '1v1'} unm={sum(r['unmapped'].values())}"
    cv2.putText(img, head, (3, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    tiles.append(img)
  for i in range(0, len(tiles), 2):
    pair = tiles[i:i + 2]
    if len(pair) == 1:
      pair.append(np.zeros_like(pair[0]))
    cv2.imwrite(str(a.out / f"draw_{i // 2:02d}.png"), np.hstack(pair))
  json.dump([{k: r[k] for k in ("image", "source", "group", "split", "is_2v2", "unmapped", "n_gt", "n_pseudo")}
             for r in pick], open(a.out / "draw_index.json", "w"), indent=1)
  for r in pick:
    print(r["image"], r["group"], "2v2" if r["is_2v2"] else "1v1", r["unmapped"], r["n_gt"], r["n_pseudo"])


if __name__ == "__main__":
  main()
