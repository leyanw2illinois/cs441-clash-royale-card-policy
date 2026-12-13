"""Validate a KataCR detector checkpoint on a labelled list (author format), per-class metrics to JSON."""
import argparse, json, os, sys
from pathlib import Path
HOME = Path.home()
os.environ.setdefault("KATACR_DATASET", str(HOME / "katacr-detector/data/Clash-Royale-Detection-Dataset"))
sys.path.insert(0, str(HOME / "katacr-reproduction/KataCR"))
import yaml
p = argparse.ArgumentParser()
p.add_argument("--detector", type=int, required=True)
p.add_argument("--weights", required=True)
p.add_argument("--path", default=None, help="dataset root containing the list (default author part2)")
p.add_argument("--list", default="yolo_annotation.txt")
p.add_argument("--out", required=True)
args = p.parse_args()
# --- in-process fix: label files with no box in this detector's class range crash the author's reader
import katacr.yolov8.custom_dataset as _cds
import numpy as _np
from PIL import Image as _Image
_orig_verify = _cds.verify_image_label
def _safe_verify(a):
  try:
    return _orig_verify(a)
  except (_np.exceptions.AxisError, ValueError):
    im = _Image.open(a[0]); w, h = im.size
    return a[0], _np.zeros((0, 6), _np.float32), (h, w), [], None, 0, 1, 1, 0, ""
_cds.verify_image_label = _safe_verify
# ---
from katacr.yolov8.train import YOLO_CR
from ultralytics.cfg import get_cfg
src = Path(sys.path[0]) / f"katacr/yolov8/detector{args.detector}/data.yaml"
data = yaml.safe_load(open(src))
data["path"] = args.path or str(Path(os.environ["KATACR_DATASET"]) / "images/part2")
data["val"] = args.list
data["train"] = None
tmp = Path(args.out).with_suffix(".data.yaml")
yaml.safe_dump(data, open(tmp, "w"), sort_keys=False)
cfg = dict(get_cfg(str(Path(sys.path[0]) / "katacr/yolov8/ClashRoyale.yaml")))
m = YOLO_CR(args.weights, task="detect")
r = m.val(data=str(tmp), imgsz=896, batch=16, device=0, rect=True, plots=False, verbose=False, split="val",
          project=str(HOME / "katacr-detector/runs/val"), name=Path(args.out).stem, exist_ok=True)
names = r.names
per = {}
for i, c in enumerate(r.box.ap_class_index):
  per[names[int(c)]] = {"p": float(r.box.p[i]), "r": float(r.box.r[i]), "map50": float(r.box.ap50[i]), "map": float(r.box.ap[i])}
json.dump({"weights": args.weights, "list": args.list, "path": data["path"], "map50": float(r.box.map50),
           "map": float(r.box.map), "mp": float(r.box.mp), "mr": float(r.box.mr), "per_class": per},
          open(args.out, "w"), indent=1)
print("RESULT", args.out, r.box.map50, r.box.map)
