"""Contact sheet of polygon cut-outs for chosen classes.  Usage: python rf_sheet.py DATASET OUT.png CLASS [CLASS ...]
Each row = one class, up to 8 cut-outs (polygon mask, grey background), 96 px cells, label on the left."""
import ast, re, sys
from pathlib import Path
import cv2
import numpy as np

root, out, want = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
names = ast.literal_eval(re.search(r"^names:\s*(\[.*?\])\s*$", (root / "data.yaml").read_text(), re.M | re.S).group(1))
ids = {names.index(c): c for c in want}
crops = {c: [] for c in want}
for split in ("train", "valid", "test"):
  for f in sorted((root / split / "labels").glob("*.txt")):
    rows = [l.split() for l in f.read_text().split("\n") if l.strip()]
    rows = [r for r in rows if int(r[0]) in ids and len(r) >= 7 and len(crops[ids[int(r[0])]]) < 8]
    if not rows:
      continue
    img_path = next((root / split / "images").glob(f.stem + ".*"))
    img = cv2.imread(str(img_path))
    H, W = img.shape[:2]
    for r in rows:
      pts = np.array([[float(r[i]) * W, float(r[i + 1]) * H] for i in range(1, len(r) - 1, 2)], np.int32)
      x, y, w, h = cv2.boundingRect(pts)
      mask = np.zeros((H, W), np.uint8)
      cv2.fillPoly(mask, [pts], 255)
      cut = np.full_like(img, 128)
      cut[mask > 0] = img[mask > 0]
      c = cut[y:y + h, x:x + w]
      if c.size == 0:
        continue
      s = 96 / max(w, h)
      c = cv2.resize(c, (max(1, int(w * s)), max(1, int(h * s))))
      cell = np.full((96, 96, 3), 128, np.uint8)
      cell[:c.shape[0], :c.shape[1]] = c
      crops[ids[int(r[0])]].append((cell, f"{w}x{h}"))
rows_img = []
for c in want:
  row = np.full((110, 160 + 8 * 100, 3), 255, np.uint8)
  cv2.putText(row, c, (4, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
  for k, (cell, sz) in enumerate(crops[c][:8]):
    row[2:98, 160 + k * 100:256 + k * 100] = cell
    cv2.putText(row, sz, (160 + k * 100, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 0), 1)
  rows_img.append(row)
cv2.imwrite(str(out), np.vstack(rows_img))
print({c: len(v) for c, v in crops.items()}, "image size example", W, H)
