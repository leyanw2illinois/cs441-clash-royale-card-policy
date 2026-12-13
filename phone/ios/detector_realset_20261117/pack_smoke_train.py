"""Warm-start fine-tune of a KataCR detector on the 2026-11-17 real-frame bundle (smoke run locally, adaptable on the server).

Real frames only: the author's 35 % real / 65 % synthetic mix needs the generator dataset, which is not local; that mix
is a server-side job.  Weights: a COPY of the checkpoint is made into OUT and loaded from there; the original is never
written.  The class names / order are taken from the checkpoint and asserted equal to katacr/yolov8/detector<d>/data.yaml
and to the trainer's data names (a different order silently mislabels).  Hyper-parameters: KataCR's ClashRoyale.yaml
with imgsz from the checkpoint's train_args, overridden by the CLI.
KataCR patches (in process only, no file is changed):
  1. verify_image_label: a label file with no box of this detector's classes (or no box at all) -> empty label
     (the original raises AxisError in np.concatenate; 4 bundle frames hit this for detector1, see pack_loader_check.py)
  2. CRDetectionLoss.preprocess: batch with no boxes -> (B, 0, 6) target   (detector_data/addon_train.py)
  3. CRDetectionValidator._prepare_batch: cls reshaped to (-1, 2)           (detector_data/addon_train.py)
Network: sockets to non-local hosts are blocked in process before ultralytics is imported (ultralytics settings have
sync / hub / wandb on; with the block ONLINE = False, so no events, pip checks or downloads).  Remove --no-net-block on a
server only if wanted.
Per-iteration box / cls / dfl loss is written to OUT/<name>/iter_losses.jsonl, the summary to OUT/<name>/smoke_summary.json.

Local smoke (24 train + 6 val images copied into OUT/data):
  ~/venvs/katacr-mac/bin/python -I pack_smoke_train.py --n-train 24 --n-val 6 --epochs 1 --batch 2 --workers 0 --device cpu
Server (whole bundle, e.g.):
  python -I pack_smoke_train.py --katacr ~/KataCR --bundle .../realset_bundle --weights .../detector1_v0.7.13.pt \
     --out .../runs_real --n-train 0 --n-val 0 --epochs 20 --batch 16 --workers 8 --device 0 --save --name d1_real
"""
import argparse
import json
import os
import random
import shutil
import socket
import sys
import time
from pathlib import Path


def block_network():
  orig = socket.socket.connect

  def guarded(self, addr):
    host = addr[0] if isinstance(addr, tuple) else addr
    if isinstance(host, str) and (host in ("localhost", "::1") or host.startswith("127.") or host.startswith("/")):
      return orig(self, addr)
    raise OSError(f"network blocked by pack_smoke_train.py ({addr})")
  socket.socket.connect = guarded
  orig_cc = socket.create_connection

  def guarded_cc(address, *a, **k):
    if address[0] not in ("localhost", "127.0.0.1", "::1"):
      raise OSError(f"network blocked by pack_smoke_train.py ({address})")
    return orig_cc(address, *a, **k)
  socket.create_connection = guarded_cc


def make_subset(bundle, out, n_train, n_val, seed):
  """copy n images (+ labels) of the bundle lists into out/data/images/part2/{smoke_train,smoke_val}; n = 0 -> use the
  bundle lists as they are."""
  lists = {}
  for sp, n in (("train", n_train), ("val", n_val)):
    rows = [l.strip() for l in open(bundle / f"{sp}.txt") if l.strip()]
    if n <= 0:
      lists[sp] = str(bundle / f"{sp}.txt")
      continue
    rng = random.Random(seed)
    if sp == "train":   # mix: games and Roboflow, plus one frame that is empty for detector1 (exercises patch 1)
      games = [r for r in rows if "/train_games/" in r]
      rf = [r for r in rows if "/train_rf/" in r]
      forced = [r for r in games if r.endswith("08PY92C2CQGP_00002.jpg")]
      pick = forced + rng.sample([g for g in games if g not in forced], 2 * n // 3 - len(forced)) + \
          rng.sample(rf, n - 2 * n // 3)
    else:
      pick = rng.sample(rows, n)
    dst = out / "data/images/part2" / f"smoke_{sp}"
    dst.mkdir(parents=True, exist_ok=True)
    names = []
    for r in pick:
      src = bundle / r[2:]
      shutil.copyfile(src, dst / src.name)
      shutil.copyfile(src.with_suffix(".txt"), dst / src.with_suffix(".txt").name)
      names.append(f"./images/part2/smoke_{sp}/{src.name}")
    (out / "data" / f"{sp}.txt").write_text("\n".join(names) + "\n")
    lists[sp] = str(out / "data" / f"{sp}.txt")
  return lists


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--katacr", type=Path, default=Path("/Users/leyanwang/tools/KataCR"))
  ap.add_argument("--bundle", type=Path, default=Path("/Users/leyanwang/tools/datasets/realset_bundle_20261117/realset_bundle"))
  ap.add_argument("--weights", type=Path, default=Path("/Users/leyanwang/tools/KataCR/runs/detector1_v0.7.13.pt"))
  ap.add_argument("--detector", type=int, default=1)
  ap.add_argument("--out", type=Path, default=Path("/Users/leyanwang/tools/datasets/realset_bundle_20261117/smoke"))
  ap.add_argument("--name", default="d1_smoke")
  ap.add_argument("--n-train", type=int, default=24)
  ap.add_argument("--n-val", type=int, default=6)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--epochs", type=int, default=1)
  ap.add_argument("--batch", type=int, default=2)
  ap.add_argument("--workers", type=int, default=0)
  ap.add_argument("--device", default="cpu")
  ap.add_argument("--lr0", type=float, default=None, help="default: ClashRoyale.yaml")
  ap.add_argument("--save", action="store_true", help="save every epoch (ultralytics 8.1 still writes last.pt / best.pt at the final epoch without it)")
  ap.add_argument("--no-net-block", action="store_true")
  a = ap.parse_args()
  if not a.no_net_block:
    block_network()
  t_start = time.time()
  a.out.mkdir(parents=True, exist_ok=True)
  run_dir = a.out / a.name
  assert not run_dir.exists(), f"{run_dir} exists"
  sys.path.insert(0, str(a.katacr))
  os.environ.setdefault("YOLO_VERBOSE", "True")

  import numpy as np
  import torch
  import yaml
  from PIL import Image

  # ---- weights copy (never touch the original)
  wcopy = a.out / f"{a.weights.stem}_copy.pt"
  if not wcopy.exists():
    shutil.copyfile(a.weights, wcopy)
  ck = torch.load(wcopy, map_location="cpu", weights_only=False)
  ck_names = dict(ck["model"].names)
  imgsz = int(ck["train_args"]["imgsz"])
  yaml_names = yaml.safe_load(open(a.katacr / f"katacr/yolov8/detector{a.detector}/data.yaml"))["names"]
  assert ck_names == yaml_names, "checkpoint names != data.yaml names"
  del ck

  lists = make_subset(a.bundle, a.out, a.n_train, a.n_val, a.seed)
  data = {"path": str(a.out / "data") if a.n_train > 0 else str(a.bundle), "train": lists["train"], "val": lists["val"],
          "test": None, "names": ck_names}
  data_yaml = a.out / f"{a.name}_data.yaml"
  data_yaml.write_text(yaml.dump(data, sort_keys=False))

  import katacr.yolov8.custom_dataset as CD
  import katacr.yolov8.custom_model as CM
  import katacr.yolov8.custom_validator as CV
  import katacr.yolov8.train as T
  from katacr.constants.label_list import idx2unit
  from ultralytics.cfg import get_cfg

  # ---- patch 1: label file without any box of this detector -> empty label
  original_verify = CD.verify_image_label

  def verify_allow_empty(args):
    im_file, lb_file, names = args[0], args[1], args[4]
    inv = set(names.values())
    lines = [x.split() for x in open(lb_file).read().splitlines() if x.strip()] if Path(lb_file).exists() else []
    if not any(idx2unit[int(x[0])] in inv for x in lines):
      w, h = Image.open(im_file).size
      return im_file, np.zeros((0, 6), np.float32), (h, w), [], None, 0, 1, 1, 0, ""
    return original_verify(args)
  CD.verify_image_label = verify_allow_empty
  # ---- patch 2 / 3 (addon_train.py)
  original_pre = CM.CRDetectionLoss.preprocess

  def preprocess_allow_empty(self, targets, batch_size, scale_tensor):
    if targets.shape[0] == 0:
      return torch.zeros(batch_size, 0, 6, device=self.device)
    return original_pre(self, targets, batch_size, scale_tensor)
  CM.CRDetectionLoss.preprocess = preprocess_allow_empty
  original_prep = CV.CRDetectionValidator._prepare_batch

  def prepare_allow_empty(self, si, batch):
    batch["cls"] = batch["cls"].view(-1, 2)
    return original_prep(self, si, batch)
  CV.CRDetectionValidator._prepare_batch = prepare_allow_empty

  model = T.YOLO_CR(str(wcopy), task="detect")
  assert dict(model.model.names) == ck_names
  cfg = dict(get_cfg(str(Path(T.__file__).parent / "ClashRoyale.yaml")))
  cfg.update(data=str(data_yaml), model=str(wcopy), imgsz=imgsz, epochs=a.epochs, batch=a.batch, workers=a.workers,
             device=a.device, project=str(a.out), name=a.name, exist_ok=False, plots=False, save=a.save,
             amp=a.device != "cpu", val=True, pretrained=False)
  if a.lr0 is not None:
    cfg["lr0"] = a.lr0

  iters = []
  t_iter = [time.time()]

  def on_train_start(trainer):
    assert dict(trainer.data["names"]) == ck_names, "trainer data names != checkpoint names"
    assert dict(trainer.model.names) == ck_names, "trainer model names != checkpoint names"
    t_iter[0] = time.time()

  def on_batch_end(trainer):
    li = trainer.loss_items.detach().cpu().float().tolist()
    iters.append({"epoch": trainer.epoch, "iter": len(iters), "box": li[0], "cls": li[1], "dfl": li[2],
                  "n_boxes": int(trainer.batch_n_boxes) if hasattr(trainer, "batch_n_boxes") else None,
                  "sec": round(time.time() - t_iter[0], 2)})
    t_iter[0] = time.time()
    print(f"[smoke] iter {iters[-1]['iter']} box {li[0]:.4f} cls {li[1]:.4f} dfl {li[2]:.4f} ({iters[-1]['sec']} s)",
          flush=True)

  model.add_callback("on_train_start", on_train_start)
  model.add_callback("on_train_batch_end", on_batch_end)
  t0 = time.time()
  err = None
  try:
    model.train(**cfg)
  except Exception as e:  # noqa: BLE001
    import traceback
    err = traceback.format_exc()
    print(err)
  t_train = time.time() - t0
  run_dir.mkdir(parents=True, exist_ok=True)
  with open(run_dir / "iter_losses.jsonl", "w") as f:
    for r in iters:
      f.write(json.dumps(r) + "\n")
  finite = bool(iters) and all(np.isfinite([r["box"], r["cls"], r["dfl"]]).all() for r in iters)
  metrics = None
  try:
    metrics = {k: float(v) for k, v in model.trainer.metrics.items()}
  except Exception:  # noqa: BLE001
    pass
  summ = {"ok": err is None and finite, "error": err, "weights_copy": str(wcopy), "weights_original": str(a.weights),
          "names_equal_checkpoint": True, "imgsz": imgsz, "train_list": lists["train"], "val_list": lists["val"],
          "n_iters": len(iters), "first": iters[0] if iters else None, "last": iters[-1] if iters else None,
          "all_finite": finite, "train_wall_s": round(t_train, 1), "total_wall_s": round(time.time() - t_start, 1),
          "val_metrics": metrics, "args": {k: str(v) for k, v in vars(a).items()}}
  (run_dir / "smoke_summary.json").write_text(json.dumps(summ, indent=1))
  print(json.dumps({k: v for k, v in summ.items() if k != "error"}, indent=1))
  if err:
    sys.exit(1)


if __name__ == "__main__":
  main()
