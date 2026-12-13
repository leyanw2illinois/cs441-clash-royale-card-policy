"""Fine-tune a KataCR YOLOv8 detector (author v0.7.13 weights) on synthetic + real frames.

Author code is used unchanged and patched in-process: the training dataset mixes the
author's sprite generator with real labelled arena frames (author label format:
global unit idx, cx, cy, w, h, belong) at --real-ratio.  Validation is the author's
real annotated set (images/part2/yolo_annotation.txt) unless --no-val.
"""
import argparse, os, random, sys
from pathlib import Path
HOME = Path.home()
os.environ.setdefault("KATACR_DATASET", str(HOME / "katacr-detector/data/Clash-Royale-Detection-Dataset"))
sys.path.insert(0, str(HOME / "katacr-reproduction/KataCR"))
import numpy as np
import yaml

p = argparse.ArgumentParser()
p.add_argument("--detector", type=int, required=True)
p.add_argument("--init", required=True)
p.add_argument("--real-list", default=None, help="txt with one real training image path per line")
p.add_argument("--real-ratio", type=float, default=0.35)
p.add_argument("--epochs", type=int, default=10)
p.add_argument("--datasize", type=int, default=4000, help="samples per epoch")
p.add_argument("--batch", type=int, default=16)
p.add_argument("--lr0", type=float, default=0.002)
p.add_argument("--workers", type=int, default=12)
p.add_argument("--name", required=True)
p.add_argument("--no-val", action="store_true")
p.add_argument("--val-list", default="yolo_annotation.txt")
args = p.parse_args()

import katacr.yolov8.custom_dataset as cds
cds.train_datasize = args.datasize
from katacr.yolov8.custom_dataset import CRDataset
from katacr.yolov8.custom_trainer import CRTrainer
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
from ultralytics.utils import colorstr

class MixedCRDataset(CRDataset):
  real = None
  ratio = 0.0
  def get_image_and_label(self, index):
    if self.img_path is None and self.real is not None and random.random() < self.ratio:
      lab = self.real.get_image_and_label(random.randrange(len(self.real)))
      # same keys in the same order as the generator's label (collate zips values by position)
      return {"im_file": None, "ratio_pad": lab["ratio_pad"], "rect_shape": np.array((896, 576), np.float32),
              "ori_shape": lab["ori_shape"], "resized_shape": lab["resized_shape"], "cls": lab["cls"],
              "bbox_format": "xywh", "img": lab["img"], "instances": lab["instances"]}
    return super().get_image_and_label(index)

_orig_build = CRTrainer.build_dataset
def build_dataset(self, img_path, mode="train", batch=None):
  ds_cls = MixedCRDataset if mode == "train" else CRDataset
  ds = ds_cls(img_path=img_path, imgsz=self.args.imgsz, cache=self.args.cache, augment=False, hyp=self.args,
              prefix=colorstr(f"{mode}: "), rect=True, batch_size=batch, stride=32, pad=0.0, single_cls=False,
              classes=None, fraction=1.0, data=self.data, seed=self.args.seed)
  if mode == "train" and args.real_list:
    real = CRDataset(img_path=args.real_list, imgsz=self.args.imgsz, cache=False, augment=False, hyp=self.args,
                     prefix=colorstr("real: "), rect=False, batch_size=batch, stride=32, pad=0.0, single_cls=False,
                     classes=None, fraction=1.0, data=self.data, seed=self.args.seed)
    MixedCRDataset.real, MixedCRDataset.ratio = real, args.real_ratio
    print(f"[mixed] real images {len(real)} ratio {args.real_ratio}", flush=True)
  return ds
CRTrainer.build_dataset = build_dataset

src = Path(sys.path[0]) / f"katacr/yolov8/detector{args.detector}/data.yaml"
data = yaml.safe_load(open(src))
data["path"] = str(Path(os.environ["KATACR_DATASET"]) / "images/part2")
data["val"] = args.val_list
data["train"] = None
out = HOME / "katacr-detector/runs"
out.mkdir(parents=True, exist_ok=True)
data_yaml = out / f"{args.name}_data.yaml"
yaml.safe_dump(data, open(data_yaml, "w"), sort_keys=False)

cfg = dict(get_cfg(str(Path(sys.path[0]) / "katacr/yolov8/ClashRoyale.yaml")))
cfg.update(data=str(data_yaml), name=args.name, project=str(out), epochs=args.epochs, batch=args.batch,
           device=0, workers=args.workers, optimizer="SGD", lr0=args.lr0, lrf=0.1, cos_lr=True,
           warmup_epochs=0.5, patience=50, val=not args.no_val, plots=False, exist_ok=True,
           pretrained=True, amp=True, save_period=1)
cfg.pop("model", None)
model = YOLO_CR(args.init, task="detect")
model.train(**cfg)
