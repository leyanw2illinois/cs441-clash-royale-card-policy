"""Train the evolution / hero add-on detector with KataCR's own trainer (CRTrainer: class + belong head).

Class list = the KataCR names that occur in the add-on labels (train dirs + val), sorted by KataCR index, plus the
mandatory last 'padding_belong' channel, so ComboDetector can map every output through unit2idx unchanged.
Writes ROOT/addon_data.yaml and trains into PROJECT/NAME.
Usage: PYTHONPATH=<KataCR repo> python addon_train.py --root DIR [--model yolov8s.yaml] [--weights yolov8s.pt]
         [--epochs 40] [--batch 16] [--device 0] [--train-dirs train,gen,phone_train] [--name addon_v1]
"""
import argparse, json
from pathlib import Path


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--root", type=Path, required=True)
  ap.add_argument("--model", default="yolov8s.yaml")
  ap.add_argument("--weights", default="yolov8s.pt", help="'' = train from scratch")
  ap.add_argument("--epochs", type=int, default=40)
  ap.add_argument("--patience", type=int, default=10)
  ap.add_argument("--batch", type=int, default=16)
  ap.add_argument("--workers", type=int, default=8)
  ap.add_argument("--device", default="0")
  ap.add_argument("--train-dirs", default="train,gen,phone_train")
  ap.add_argument("--val-dir", default="val")
  ap.add_argument("--project", default=None)
  ap.add_argument("--name", default="addon_v1")
  a = ap.parse_args()
  import yaml
  from ultralytics.cfg import get_cfg
  import katacr.yolov8.train as T
  import katacr.yolov8.custom_dataset as CD
  from katacr.constants.label_list import idx2unit
  import numpy as np
  from PIL import Image

  # KataCR's label reader assumes every frame has at least one box; ours has empty frames (backgrounds, Training Camp).
  original_verify = CD.verify_image_label

  def verify_allow_empty(args):
    im_file, lb_file = args[0], args[1]
    if not any(l.strip() for l in open(lb_file)) if Path(lb_file).exists() else True:
      w, h = Image.open(im_file).size
      return im_file, np.zeros((0, 6), np.float32), (h, w), [], None, 0, 1, 1, 0, ""
    return original_verify(args)
  CD.verify_image_label = verify_allow_empty
  # ...and its loss returns a 5-column empty target for a batch with no boxes at all (needs cls, bel, xyxy = 6).
  import torch
  import katacr.yolov8.custom_model as CM
  original_pre = CM.CRDetectionLoss.preprocess

  def preprocess_allow_empty(self, targets, batch_size, scale_tensor):
    if targets.shape[0] == 0:
      return torch.zeros(batch_size, 0, 6, device=self.device)
    return original_pre(self, targets, batch_size, scale_tensor)
  CM.CRDetectionLoss.preprocess = preprocess_allow_empty
  # ...and the validator indexes cls as (n, 2), but a batch of only empty frames collates to shape (0,).
  import katacr.yolov8.custom_validator as CV
  original_prep = CV.CRDetectionValidator._prepare_batch

  def prepare_allow_empty(self, si, batch):
    batch["cls"] = batch["cls"].view(-1, 2)
    return original_prep(self, si, batch)
  CV.CRDetectionValidator._prepare_batch = prepare_allow_empty

  part2 = (a.root / "images" / "part2").resolve()
  dirs = a.train_dirs.split(",") + [a.val_dir]
  used = set()
  for d in dirs:
    for t in (part2 / d).glob("*.txt"):
      used |= {int(l.split()[0]) for l in t.read_text().split("\n") if l.strip()}
  names = [idx2unit[i] for i in sorted(used)] + ["padding_belong"]
  data = {"path": str(part2), "train": a.train_dirs.split(","), "val": a.val_dir, "test": None,
          "names": dict(enumerate(names))}
  yml = a.root / "addon_data.yaml"
  yml.write_text(yaml.dump(data, sort_keys=False))
  print(f"{len(names) - 1} add-on classes:", names[:-1])

  model = T.YOLO_CR(a.model, task="detect")
  if a.weights:
    model.load(a.weights)          # COCO backbone / neck; head shapes differ and are skipped
  cfg = dict(get_cfg(str(Path(T.__file__).parent / "ClashRoyale.yaml")))
  cfg.update(data=str(yml), epochs=a.epochs, patience=a.patience, batch=a.batch, workers=a.workers,
             device=a.device, name=a.name, project=a.project, model=a.model, exist_ok=False)
  model.train(**cfg)
  json.dump({"names": names, "args": vars(a) | {"root": str(a.root)}}, open(a.root / f"{a.name}_meta.json", "w"),
            indent=1, default=str)


if __name__ == "__main__":
  main()
