"""False-positive check of the add-on detector on the held-out Training Camp crops (addon_det/images/part2/phone_fp).

Training Camp opponents play no evolutions or heroes, so every add-on box there is a false positive.
Reports add-on boxes per frame by confidence, the classes, and saves a contact sheet of the boxes with conf >= 0.5.
Usage: PYTHONPATH=<KataCR> python addon_fp_check.py --weights ADDON.pt [--dir DIR] [--sheet OUT.jpg]
"""
import argparse, collections, json
from pathlib import Path


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--weights", required=True)
  ap.add_argument("--dir", type=Path, default=Path.home() / "tools/datasets/addon_det/images/part2/phone_fp")
  ap.add_argument("--sheet", type=Path, default=None)
  ap.add_argument("--out", type=Path, default=None)
  a = ap.parse_args()
  import cv2
  import numpy as np
  import torch
  from katacr.yolov8.train import YOLO_CR
  dev = "mps" if torch.backends.mps.is_available() else "cpu"
  m = YOLO_CR(a.weights).to(dev)
  files = sorted(a.dir.glob("*.jpg"))
  per_frame = {0.25: [], 0.5: [], 0.7: []}
  cls = collections.Counter(); crops = []
  for f in files:
    img = cv2.imread(str(f))
    r = m.predict(img, verbose=False, conf=0.25)[0]
    d = r.orig_boxes.cpu().numpy() if len(r.orig_boxes) else np.zeros((0, 7))
    for t in per_frame:
      per_frame[t].append(int((d[:, 4] >= t).sum()))
    for b in d[d[:, 4] >= 0.5]:
      name = r.names[int(b[5])]; cls[name] += 1
      x0, y0, x1, y1 = (int(v) for v in b[:4])
      c = img[max(0, y0 - 6):y1 + 6, max(0, x0 - 6):x1 + 6]
      if c.size:
        s = 96 / max(c.shape[:2]); c = cv2.resize(c, (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s))))
        cell = np.full((112, 96, 3), 255, np.uint8); cell[:c.shape[0], :c.shape[1]] = c
        cv2.putText(cell, f"{name[:10]} {b[4]:.2f}", (0, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1)
        crops.append(cell)
  summary = {"frames": len(files), "weights": a.weights,
             "boxes_per_frame": {str(t): round(sum(v) / len(v), 3) for t, v in per_frame.items()},
             "frames_with_any_box": {str(t): sum(x > 0 for x in v) for t, v in per_frame.items()},
             "classes_conf_0.5": cls.most_common()}
  print(json.dumps(summary, indent=1))
  if a.out:
    json.dump(summary, open(a.out, "w"), indent=1)
  if a.sheet and crops:
    rows = [np.hstack(crops[i:i + 10] + [np.full((112, 96, 3), 255, np.uint8)] * (10 - len(crops[i:i + 10])))
            for i in range(0, len(crops), 10)]
    cv2.imwrite(str(a.sheet), np.vstack(rows))


if __name__ == "__main__":
  main()
