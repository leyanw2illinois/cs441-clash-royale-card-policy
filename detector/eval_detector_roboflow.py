"""Run the live KataCR unit detector (author detector1/2_v0.7.13, exactly as LiveModelRuntime builds it via
perception_extract.FullSarRecorder) on the Roboflow InkGamesArrow v27 frames and score it against their labels.

Per image: arena crop exactly like live (process_part(img, 2) -> 576x896), ComboDetector.infer with the tracker
switched off (frames are independent), raw boxes kept down to conf 0.1.  Ground truth: every Roboflow object mapped
by roboflow_inkgames_v27_classmap.json, converted to the same crop, kept if its centre is inside the crop.

Output (JSONL, one line per image): gt objects and predicted boxes, so scoring can be redone at any threshold.
Usage: python eval_detector_roboflow.py --data DIR --classmap MAP.json --out OUT.jsonl [--limit N]
Read only: no network, no phone, weights untouched.
"""
import argparse, ast, json, re, sys, time
from pathlib import Path

IOS = Path(__file__).resolve().parents[1] / "katacr_phone_io" / "ios"
sys.path.insert(0, str(IOS))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--data", type=Path, required=True)
  ap.add_argument("--classmap", type=Path, required=True)
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--limit", type=int, default=0)
  ap.add_argument("--extra-detector", action="append", default=[], help="append a model to ComboDetector (add-on)")
  ap.add_argument("--split-json", type=Path, default=None, help="addon_det/split.json; with --only-split")
  ap.add_argument("--only-split", default=None, help="e.g. test: keep only frames of that grouped split")
  a = ap.parse_args()
  import perception_extract as X
  X.offline_environment()
  import cv2
  import numpy as np
  rec = X.FullSarRecorder()
  from katacr.build_dataset.utils.split_part import process_part
  from katacr.constants.label_list import idx2unit
  yolo = rec.sar.visual_fusion.yolo
  yolo.infer = type(yolo).infer.__get__(yolo)          # undo the recorder's copy hook
  yolo.tracker, yolo.conf = None, 0.1                    # independent frames: no ByteTrack state
  if a.extra_detector:
    from katacr.yolov8.train import YOLO_CR
    dev = rec.runtime_info["torch_device"]               # same device as the live detectors (configure_sar_runtime)
    yolo.models += [YOLO_CR(str(p)).to(dev) for p in a.extra_detector]
    print("detectors:", len(yolo.models), "device", dev)
  names = ast.literal_eval(re.search(r"^names:\s*(\[.*?\])\s*$", (a.data / "data.yaml").read_text(), re.M | re.S).group(1))
  cmap = {r["id"]: r for r in json.load(open(a.classmap))}
  files = [(s, f) for s in ("train", "valid", "test") for f in sorted((a.data / s / "images").glob("*"))]
  if a.only_split:
    sp = json.load(open(a.split_json))
    files = [(s, f) for s, f in files if sp.get(f"{s}/{f.name}", {}).get("split") == a.only_split]
  if a.limit:
    files = files[:a.limit]
  done = set()
  if a.out.exists():
    done = {json.loads(l)["file"] for l in a.out.open()}
  t0 = time.time()
  with a.out.open("a") as out:
    for k, (split, f) in enumerate(files):
      key = f"{split}/{f.name}"
      if key in done:
        continue
      img = cv2.imread(str(f))
      H, W = img.shape[:2]
      if not 2.16 <= H / W <= 2.17:                      # only full iPhone screens, same geometry as our phone
        out.write(json.dumps({"file": key, "W": W, "H": H, "skipped": "aspect"}) + "\n")
        continue
      arena, (bx, by, bw, bh) = process_part(img, 2, verbose=True)
      ah, aw = arena.shape[:2]
      x0, y0, cw, ch = bx * W, by * H, bw * W, bh * H
      sx, sy = aw / cw, ah / ch
      gt = []
      for line in (a.data / split / "labels" / (f.stem + ".txt")).read_text().split("\n"):
        p = line.split()
        if not p:
          continue
        c = int(p[0]); m = cmap[c]
        v = [float(t) for t in p[1:]]
        if len(v) == 4:
          xc, yc, w, h = v; xa, ya, xb, yb = xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2
        else:
          xs, ys = v[0::2], v[1::2]; xa, xb, ya, yb = min(xs), max(xs), min(ys), max(ys)
        box = [(xa * W - x0) * sx, (ya * H - y0) * sy, (xb * W - x0) * sx, (yb * H - y0) * sy]
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        if not (0 <= cx < aw and 0 <= cy < ah):
          continue
        gt.append({"rf": m["roboflow"], "katacr": m["katacr"], "base": m["base"], "side": m["side"],
                   "variant": m["variant"], "new": m["new_card"], "box": [round(t, 1) for t in box]})
      started = time.perf_counter()
      data = yolo.infer(arena).get_data()
      ms = (time.perf_counter() - started) * 1000
      data = np.asarray(data, dtype=np.float64)
      pred = [{"box": [round(float(t), 1) for t in r[:4]], "conf": round(float(r[4]), 3),
               "cls": idx2unit[int(r[5])], "bel": int(r[6])} for r in data] if data.size else []
      out.write(json.dumps({"file": key, "W": W, "H": H, "ms": round(ms, 1), "gt": gt, "pred": pred}) + "\n")
      out.flush()
      if k % 50 == 0:
        print(f"{k + 1}/{len(files)}  {time.time() - t0:.0f}s  last {ms:.0f} ms  gt {len(gt)} pred {len(pred)}", flush=True)
  print("done", len(files))


if __name__ == "__main__":
  main()
