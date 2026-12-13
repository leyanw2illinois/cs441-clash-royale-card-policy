"""Merge detector_realset part folders into one upload package (images re-encoded JPEG q90).

Layout on the server: <server_root>/images/part2/{train,test}/<name>.jpg + .txt,
plus train.txt / test.txt listing absolute server paths.  Writes a tar split
into <9.4 MB parts and a SHA256 of the tar.
"""
import argparse
import hashlib
import subprocess
import tarfile
from pathlib import Path

import cv2


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--parts", nargs="+", type=Path, required=True)
  p.add_argument("--stage", type=Path, required=True)
  p.add_argument("--server-root", default="/home/leyanw2/katacr-detector/data/realset")
  p.add_argument("--quality", type=int, default=90)
  args = p.parse_args()
  root = args.stage / "realset"
  lists = {"train": [], "test": []}
  for part in args.parts:
    for split in ("train", "test"):
      dst = root / "images/part2" / split
      dst.mkdir(parents=True, exist_ok=True)
      for img in sorted((part / "images" / split).glob("*.jpg")):
        im = cv2.imread(str(img))
        cv2.imwrite(str(dst / img.name), im, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
        (dst / img.with_suffix(".txt").name).write_text(img.with_suffix(".txt").read_text())
        lists[split].append(f"{args.server_root}/images/part2/{split}/{img.name}")
  for split, rows in lists.items():
    (root / f"{split}.txt").write_text("\n".join(rows) + "\n")
  tar_path = args.stage / "realset.tar"
  with tarfile.open(tar_path, "w") as tf:
    tf.add(root, arcname="realset")
  digest = hashlib.sha256(tar_path.read_bytes()).hexdigest()
  (args.stage / "realset.tar.sha256").write_text(digest + "\n")
  subprocess.run(["split", "-b", "9400000", "-d", "-a", "3", str(tar_path), str(args.stage / "r.part")], check=True)
  print({k: len(v) for k, v in lists.items()}, digest, len(list(args.stage.glob("r.part*"))))


if __name__ == "__main__":
  main()
