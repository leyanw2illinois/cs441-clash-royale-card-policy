"""Copy-paste training frames for the evolution / hero add-on detector (FINETUNE_PLAN.md step 4).

Each generated frame = one training background (Roboflow train crop, or a Training Camp crop with probability
--phone-share) keeping its own add-on labels, plus 1..--max-paste cut-outs from TRAIN groups only (cutouts_drop.json
excluded), sampled with weight 1/sqrt(class count) so rare evolutions / heroes are seen more often.  Each paste gets a
random position inside the arena body, horizontal flip, scale 0.85..1.15 and a small brightness change; a paste that
would cover an existing labelled box by more than 30% of either box is retried.
Writes ROOT/images/part2/gen/<n>.jpg + .txt (KataCR label format: global_idx cx cy w h bel).
Usage: python addon_paste.py --root DIR [--n 4000] [--seed 0]
"""
import argparse, collections, json, math, random
from pathlib import Path


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--root", type=Path, required=True)
  ap.add_argument("--n", type=int, default=4000)
  ap.add_argument("--max-paste", type=int, default=4)
  ap.add_argument("--phone-share", type=float, default=0.15)
  ap.add_argument("--seed", type=int, default=0)
  a = ap.parse_args()
  import cv2
  import numpy as np
  rng = random.Random(a.seed)
  root = a.root
  unit2idx = json.load(open(root / "unit2idx.json"))
  drop = {int(k) for k in json.load(open(root / "cutouts_drop.json"))}
  cuts = [json.loads(l) for l in open(root / "cutouts.jsonl")]
  cuts = [c for c in cuts if c["split"] == "train" and c["cid"] not in drop]
  freq = collections.Counter(c["target"] + "|" + c["side"] for c in cuts)
  weights = [1 / math.sqrt(freq[c["target"] + "|" + c["side"]]) for c in cuts]
  imgs = {c["cid"]: cv2.imread(str(root / "cutouts" / f"{c['cid']:04d}.png"), cv2.IMREAD_UNCHANGED) for c in cuts}
  part2 = root / "images" / "part2"
  bg_rf = sorted((part2 / "train").glob("*.jpg"))
  bg_phone = sorted((part2 / "phone_train").glob("*.jpg"))
  out = part2 / "gen"; out.mkdir(parents=True, exist_ok=True)

  def read_labels(p):
    t = p.with_suffix(".txt")
    return [l.split() for l in t.read_text().split("\n") if l.strip()] if t.exists() else []

  def overlap(b1, b2):  # intersection over the smaller box
    ix = max(0, min(b1[2], b2[2]) - max(b1[0], b2[0])); iy = max(0, min(b1[3], b2[3]) - max(b1[1], b2[1]))
    small = min((b1[2] - b1[0]) * (b1[3] - b1[1]), (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return ix * iy / small if small > 0 else 0

  pasted = collections.Counter()
  for n in range(a.n):
    bgp = rng.choice(bg_phone) if bg_phone and rng.random() < a.phone_share else rng.choice(bg_rf)
    img = cv2.imread(str(bgp)); H, W = img.shape[:2]
    rows = read_labels(bgp)
    boxes = []
    for r in rows:
      cx, cy, w, h = (float(t) for t in r[1:5])
      boxes.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
    for _ in range(rng.randint(1, a.max_paste)):
      c = rng.choices(cuts, weights)[0]
      im = imgs[c["cid"]]
      s = rng.uniform(0.85, 1.15)
      im = cv2.resize(im, (max(4, int(im.shape[1] * s)), max(4, int(im.shape[0] * s))))
      if rng.random() < 0.5:
        im = im[:, ::-1]
      h, w = im.shape[:2]
      if w >= W - 2 or h >= H * 0.8:
        continue
      for _try in range(10):
        x = rng.randint(0, W - w - 1); y = rng.randint(int(0.06 * H), int(0.94 * H) - h)
        b = [x, y, x + w, y + h]
        if all(overlap(b, o) < 0.3 for o in boxes):
          break
      else:
        continue
      alpha = im[..., 3:].astype(np.float32) / 255
      rgb = np.clip(im[..., :3].astype(np.float32) * rng.uniform(0.9, 1.1), 0, 255)
      roi = img[y:y + h, x:x + w].astype(np.float32)
      img[y:y + h, x:x + w] = (rgb * alpha + roi * (1 - alpha)).astype(np.uint8)
      boxes.append(b)
      rows.append([str(unit2idx[c["target"]]), f"{(x + w / 2) / W:.6f}", f"{(y + h / 2) / H:.6f}", f"{w / W:.6f}",
                   f"{h / H:.6f}", "1" if c["side"] == "enemy" else "0"])
      pasted[c["target"] + "|" + c["side"]] += 1
    cv2.imwrite(str(out / f"{n:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    (out / f"{n:05d}.txt").write_text("".join(" ".join(r) + "\n" for r in rows))
  print("generated", a.n, "pasted", sum(pasted.values()))
  print(sorted(pasted.items(), key=lambda kv: -kv[1]))


if __name__ == "__main__":
  main()
