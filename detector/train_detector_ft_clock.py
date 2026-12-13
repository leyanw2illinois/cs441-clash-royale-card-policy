"""[ft_clock 2026-11-18: copy of train_detector_ft.py (11-10) + class-order assert, real-count check,
empty-batch loss patch, --sanity-iters; recipe unchanged]
Fine-tune a KataCR YOLOv8 detector (author v0.7.13 weights) on synthetic + real frames.

Author code is used unchanged and patched in-process: the training dataset mixes the
author's sprite generator with real labelled arena frames (author label format:
global unit idx, cx, cy, w, h, belong) at --real-ratio.  Validation is the author's
real annotated set (images/part2/yolo_annotation.txt) unless --no-val.
"""
import argparse, os, random, sys
# ft_clock: block non-local network in process (no ultralytics telemetry / downloads)
import socket as _socket
_orig_connect = _socket.socket.connect
def _guarded(self, addr):
  host = addr[0] if isinstance(addr, tuple) else addr
  if isinstance(host, str) and (host in ("localhost", "::1") or host.startswith("127.") or host.startswith("/")):
    return _orig_connect(self, addr)
  raise OSError(f"network blocked by train_detector_ft_clock.py ({addr})")
_socket.socket.connect = _guarded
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
p.add_argument("--expect-real", type=int, default=0, help="assert this many real images were found")
p.add_argument("--sanity-iters", type=int, default=0, help="stop after N train iterations (sanity run)")
p.add_argument("--nonfinite", choices=["raise", "warn"], default="raise", help="warn = log and continue like the 11-10 script (AMP GradScaler skips inf steps)")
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
    if args.expect_real:
      assert len(real) == args.expect_real, f"real images {len(real)} != expected {args.expect_real}"
  return ds
CRTrainer.build_dataset = build_dataset

src = Path(sys.path[0]) / f"katacr/yolov8/detector{args.detector}/data.yaml"
data = yaml.safe_load(open(src))
data["path"] = str(Path(os.environ["KATACR_DATASET"]) / "images/part2")
data["val"] = args.val_list
data["train"] = None
out = HOME / "katacr-detector/runs"
out.mkdir(parents=True, exist_ok=True)
assert not (out / args.name).exists(), f"run dir {out / args.name} exists; use a new --name"
data_yaml = out / f"{args.name}_data.yaml"
yaml.safe_dump(data, open(data_yaml, "w"), sort_keys=False)

cfg = dict(get_cfg(str(Path(sys.path[0]) / "katacr/yolov8/ClashRoyale.yaml")))
cfg.update(data=str(data_yaml), name=args.name, project=str(out), epochs=args.epochs, batch=args.batch,
           device=0, workers=args.workers, optimizer="SGD", lr0=args.lr0, lrf=0.1, cos_lr=True,
           warmup_epochs=0.5, patience=50, val=not args.no_val, plots=False, exist_ok=True,
           pretrained=True, amp=True, save_period=1)
cfg.pop("model", None)
# --- ft_clock additions
import torch
def _norm(n):
  return {int(k): v for k, v in (n.items() if isinstance(n, dict) else enumerate(n))}
_ck = torch.load(args.init, map_location="cpu")
CK_NAMES = _norm(_ck["model"].names)
del _ck
assert CK_NAMES == _norm(data["names"]), "checkpoint class names/order != detector data.yaml names"
print(f"[clock] class order OK: {len(CK_NAMES)} names, checkpoint == data.yaml", flush=True)
import katacr.yolov8.custom_model as _CM
_orig_pre = _CM.CRDetectionLoss.preprocess
def _pre_allow_empty(self, targets, batch_size, scale_tensor):
  if targets.shape[0] == 0:
    return torch.zeros(batch_size, 0, 6, device=self.device)
  return _orig_pre(self, targets, batch_size, scale_tensor)
_CM.CRDetectionLoss.preprocess = _pre_allow_empty
model = YOLO_CR(args.init, task="detect")
assert _norm(model.model.names) == CK_NAMES
_it = [0]
_nf = [0]
def _on_train_start(trainer):
  assert _norm(trainer.data["names"]) == CK_NAMES, "trainer data names != checkpoint names"
  assert _norm(trainer.model.names) == CK_NAMES, "trainer model names != checkpoint names"
  print("[clock] trainer names OK", flush=True)
def _on_batch_end(trainer):
  _it[0] += 1
  li = trainer.loss_items.detach().cpu().float().tolist()
  if not all(np.isfinite(li)):
    _nf[0] += 1
    if args.nonfinite == "raise":
      raise RuntimeError(f"non-finite loss at iter {_it[0]}: {li}")
    if _nf[0] <= 20 or _nf[0] % 100 == 0:
      print(f"[clock] non-finite loss at iter {_it[0]} (count {_nf[0]}): {li}", flush=True)
  if args.sanity_iters:
    print(f"[sanity] iter {_it[0]} box {li[0]:.4f} cls {li[1]:.4f} dfl {li[2]:.4f}", flush=True)
    if _it[0] >= args.sanity_iters:
      print("[sanity] SANITY_OK stopping", flush=True)
      os._exit(0)
model.add_callback("on_train_start", _on_train_start)
model.add_callback("on_train_batch_end", _on_batch_end)
model.train(**cfg)
print(f"[clock] TRAIN_DONE non-finite iterations {_nf[0]} of {_it[0]}", flush=True)

