"""Loader check of the 2026-11-17 bundle: every train / val label file through KataCR's own verify_image_label
(katacr/yolov8/custom_dataset.py) with the class list of detector1 AND detector2 (katacr/yolov8/detector{1,2}/data.yaml).

Calls the UNPATCHED function first; a file that raises is recorded with the error and then re-read with the
empty-safe wrapper (same idea as detector_data/addon_train.py) so the counts stay complete.  Reports per detector and
split: files ok / raised / empty-after-filtering, boxes total, enemy / own units, and the key classes + every
'-evolution' class present.  Reads the bundle only (verify_image_label rewrites a JPEG in place only if it lacks the
ff d9 end marker; pack_build.py asserted every bundle JPEG has it).
Usage: ~/venvs/katacr-mac/bin/python -I pack_loader_check.py [--bundle DIR] [--out JSON]
"""
import argparse
import json
import sys
import traceback
from collections import Counter
from pathlib import Path

KATACR = Path("/Users/leyanwang/tools/KataCR")
sys.path.insert(0, str(KATACR))
KEY = ["ice-golem", "ice-wizard", "musketeer", "mini-pekka", "tombstone", "wizard", "electro-wizard", "witch", "furnace",
       "goblin-drill", "tesla", "miner", "cannon", "knight", "mega-knight", "valkyrie"]
NON_UNIT = {"king-tower", "queen-tower", "cannoneer-tower", "dagger-duchess-tower", "dagger-duchess-tower-bar",
            "tower-bar", "king-tower-bar", "bar", "bar-level", "clock", "emote", "text", "elixir", "selected",
            "skeleton-king-bar", "evolution-symbol", "ice-spirit-evolution-symbol", "skeleton-king-skill"}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--bundle", type=Path, default=Path("/Users/leyanwang/tools/datasets/realset_bundle_20261117/realset_bundle"))
  ap.add_argument("--out", type=Path, default=Path("/Users/leyanwang/tools/datasets/realset_bundle_20261117/loader_check.json"))
  a = ap.parse_args()
  import numpy as np
  import yaml
  import katacr.yolov8.custom_dataset as CD
  from katacr.constants.label_list import idx2unit

  # all '-evolution' classes present in the bundle labels (global list)
  present = Counter()
  lists = {sp: [a.bundle / l.strip()[2:] for l in open(a.bundle / f"{sp}.txt") if l.strip()] for sp in ("train", "val")}
  for sp, ims in lists.items():
    for im in ims:
      for line in im.with_suffix(".txt").read_text().splitlines():
        if line.strip():
          present[idx2unit[int(line.split()[0])]] += 1
  evo = sorted(n for n in present if n.endswith("-evolution"))
  report = {"key_classes": KEY, "evolution_classes_present": evo, "detectors": {}}
  for d in (1, 2):
    names = yaml.safe_load(open(KATACR / f"katacr/yolov8/detector{d}/data.yaml"))["names"]
    rd = {}
    for sp, ims in lists.items():
      st = Counter()
      cls_side = Counter()
      errors = []
      for im in ims:
        lb_file = im.with_suffix(".txt")
        args = (str(im), str(lb_file), "", False, names, 0, 0)
        try:
          out = CD.verify_image_label(args)
          st["ok"] += 1
        except Exception as e:  # noqa: BLE001
          st["raised"] += 1
          if len(errors) < 5:
            errors.append({"file": str(lb_file.relative_to(a.bundle)), "error": repr(e),
                           "where": traceback.format_exc().strip().splitlines()[-3:]})
          lines = [x.split() for x in lb_file.read_text().splitlines() if x.strip()]
          inv = {n: i for i, n in names.items()}
          kept = [x for x in lines if idx2unit[int(x[0])] in inv]
          assert not kept, ("raised although boxes remain after filtering", lb_file)
          out = (str(im), np.zeros((0, 6), np.float32)) + (None,) * 7 + ("",)
        lb = out[1]
        assert out[-1] == "" or "duplicate" in out[-1], out[-1]
        if "duplicate" in (out[-1] or ""):
          st["files_with_duplicates_removed"] += 1
        if len(lb) == 0:
          st["empty_after_filter"] += 1
        for c, b in lb[:, :2].astype(int):
          cls_side[(names[c], b)] += 1
      units = {k: v for k, v in cls_side.items() if k[0] not in NON_UNIT}
      rd[sp] = {"files": len(ims), **st, "boxes_total": sum(cls_side.values()),
                "enemy_units": sum(v for k, v in units.items() if k[1] == 1),
                "own_units": sum(v for k, v in units.items() if k[1] == 0),
                "key": {n: {"enemy": cls_side[(n, 1)], "own": cls_side[(n, 0)]} for n in KEY + evo if n in names.values()},
                "not_in_this_detector": [n for n in KEY + evo if n not in names.values()],
                "errors_sample": errors}
    report["detectors"][f"detector{d}"] = rd
  a.out.write_text(json.dumps(report, indent=1))
  for dn, rd in report["detectors"].items():
    for sp, r in rd.items():
      print(dn, sp, {k: v for k, v in r.items() if k not in ("key", "errors_sample", "not_in_this_detector")})
      if sp == "train":
        print("   key:", {n: f"{v['enemy']}e/{v['own']}o" for n, v in r["key"].items()})
      if r["errors_sample"]:
        print("   errors:", r["errors_sample"][:2])


if __name__ == "__main__":
  main()
