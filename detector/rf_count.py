"""Count boxes / images per class in the Roboflow YOLOv8 export.  Usage: python3 -I rf_count.py DATASET_DIR OUT.json"""
import ast, collections, json, re, sys
from pathlib import Path

root, out = Path(sys.argv[1]), Path(sys.argv[2])
txt = (root / "data.yaml").read_text()
m = re.search(r"^names:\s*(\[.*?\])\s*$", txt, re.M | re.S)
if m:
  names = ast.literal_eval(m.group(1))
else:                                        # block list form
  block = txt.split("names:", 1)[1]
  names = [re.sub(r"^\s*(-|\d+:)\s*", "", l).strip().strip("'\"") for l in block.splitlines() if re.match(r"^\s*(-|\d+:)", l)]
boxes, images, sizes, polys = collections.Counter(), collections.Counter(), collections.defaultdict(list), collections.Counter()
n_img = bad = 0
for split in ("train", "valid", "test"):
  for f in sorted((root / split / "labels").glob("*.txt")):
    n_img += 1
    seen = set()
    for line in f.read_text().split("\n"):
      p = line.split()
      if not p:
        continue
      c = int(p[0])
      if len(p) == 5:
        w, h = float(p[3]), float(p[4])
      elif len(p) >= 7 and len(p) % 2 == 1:   # polygon: class x1 y1 x2 y2 ...
        xs, ys = [float(v) for v in p[1::2]], [float(v) for v in p[2::2]]
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        polys[c] += 1
      else:
        bad += 1
        continue
      boxes[c] += 1; seen.add(c)
      sizes[c].append((w, h))
    for c in seen:
      images[c] += 1
rows = []
for i, n in enumerate(names):
  s = sorted(w * h for w, h in sizes[i])
  rows.append({"id": i, "name": n, "boxes": boxes[i], "polygons": polys[i], "images": images[i],
               "median_area_frac": round(s[len(s) // 2], 5) if s else None})
json.dump({"n_images": n_img, "n_classes": len(names), "nonbox_rows": bad, "classes": rows}, open(out, "w"), indent=1)
print("images", n_img, "classes", len(names), "objects", sum(boxes.values()), "of which polygons", sum(polys.values()), "malformed rows", bad)
sp = [r for r in rows if re.match(r"^E(EV|Hero|E[A-Z])", r["name"])]
print("enemy evo/hero classes:", len(sp))
for r in sorted(sp, key=lambda r: -r["images"]):
  print(f"  {r['name']:22s} images {r['images']:4d} objects {r['boxes']:4d} polygons {r['polygons']:4d}")
print("prefix counts:", collections.Counter(re.match(r"^([A-Z][a-z]?|[a-z]+)", r["name"]).group(1) if re.match(r"^([A-Z][a-z]?|[a-z]+)", r["name"]) else "?" for r in rows).most_common(12))
print("zero-box classes:", sum(1 for r in rows if r["boxes"] == 0))
