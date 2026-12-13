"""Arena crops from the user's own Training Camp recordings (no evolutions or heroes there), for the add-on detector.

Sessions alternate between 'train' (used as extra empty backgrounds / paste targets) and 'fp' (held out, used only to
count add-on false positives).  Friendly-battle sessions are skipped (a human opponent may play evolutions).
Writes OUT/crops/phone_train/*.jpg (+ empty .txt) and OUT/crops/phone_fp/*.jpg.
Usage: python addon_phone_negatives.py [--per-session 40]
"""
import argparse, json, sys
from pathlib import Path


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--src", type=Path, default=Path.home() / "tools/KataCR-phone-data")
  ap.add_argument("--out", type=Path, default=Path.home() / "tools/datasets/addon_det")
  ap.add_argument("--per-session", type=int, default=40)
  a = ap.parse_args()
  import cv2
  import numpy as np
  sys.path.insert(0, str(Path.home() / "tools/KataCR"))
  from katacr.build_dataset.utils.split_part import process_part
  sessions = sorted(p for p in a.src.iterdir() if (p / "frames.mjpeg").exists() and "friendly" not in p.name)
  stats = {}
  for k, s in enumerate(sessions):
    sp = "phone_train" if k % 2 == 0 else "phone_fp"
    d = a.out / "crops" / sp; d.mkdir(parents=True, exist_ok=True)
    idx = [json.loads(l) for l in open(s / "frames.jsonl")]
    if len(idx) < 10:
      continue
    picks = np.linspace(len(idx) * 0.1, len(idx) * 0.9, a.per_session).astype(int)
    n = 0
    with open(s / "frames.mjpeg", "rb") as f:
      for i in picks:
        r = idx[i]; f.seek(r["offset"]); buf = f.read(r["bytes"])
        img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
          continue
        try:
          arena = process_part(img, 2)
        except Exception:
          continue
        if arena.shape[:2] != (896, 576):
          arena = cv2.resize(arena, (576, 896))
        stem = f"{s.name}_{r['frame']:05d}"
        cv2.imwrite(str(d / f"{stem}.jpg"), arena, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (d / f"{stem}.txt").write_text("")
        n += 1
    stats[s.name] = (sp, n, img.shape[:2] if img is not None else None)
  for k, v in stats.items():
    print(k, v)


if __name__ == "__main__":
  main()
