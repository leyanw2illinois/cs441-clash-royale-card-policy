"""Does fp16 YOLO on Apple MPS give (almost) the same detections, faster?

Offline only (cached dev frames; no phone/network).  Runs the author's two
detectors exactly as ``ComboDetector.infer`` calls them (``predict(x,
conf=0.1)``), once in fp32 and once with ``half=True``, on the same arena
crops, and matches boxes per model (same class and side, IoU >= 0.5).
Nothing is changed in the runtime; this only decides whether a half-precision
switch is worth adding.
"""
import argparse
import json
import sys
import time
from pathlib import Path

IOS = Path(__file__).resolve().parent
sys.path.insert(0, str(IOS))


def iou(a, b):
  x1, y1 = max(a[0], b[0]), max(a[1], b[1])
  x2, y2 = min(a[2], b[2]), min(a[3], b[3])
  inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
  union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
  return inter / union if union > 0 else 0.0


def match(ref, cand, min_conf=0.0):
  ref = [r for r in ref if r[4] >= min_conf]
  cand = [c for c in cand if c[4] >= min_conf]
  used, hit = set(), 0
  for r in ref:
    best, bi = 0.0, None
    for i, c in enumerate(cand):
      if i in used or int(c[5]) != int(r[5]) or int(c[6]) != int(r[6]):
        continue
      v = iou(r, c)
      if v > best:
        best, bi = v, i
    if bi is not None and best >= 0.5:
      used.add(bi)
      hit += 1
  return hit, len(ref), len(cand)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--frames", type=int, default=80)
  p.add_argument("--output", type=Path, required=True)
  args = p.parse_args()
  import perception_extract as X
  import perception_truth as T
  X.offline_environment()
  import training_camp_live as live
  live._prepare_full_katacr(live.DEFAULT_SOURCE_ROOT)
  import torch
  from katacr.yolov8.train import YOLO_CR
  from katacr.build_dataset.utils.split_part import process_part
  from katacr.policy.visualization.visual_fusion import path_detectors
  game = [g for g in T.load_user_games(with_sar=False) if g.stem == "09QPPRV99YVL_GoatedDude67"][0]  # dev
  frames = list(X.cached_frames(T.DEFAULT_CACHE / "frames_rec1", game.walls[0], game.walls[-1], every=4))
  frames = frames[:args.frames]
  device = "mps" if torch.backends.mps.is_available() else "cpu"
  report = {"schema": "katacr.yolo_half_audit/v1", "phone_used": False, "device": device, "frames": len(frames),
            "game": game.stem, "models": []}
  for path in path_detectors:
    model = YOLO_CR(str(path))
    model.to(device)
    out = {"model": Path(path).name}
    for half in (False, True):
      boxes, times = [], []
      for _ in range(3):   # warm-up
        model.predict(process_part(frames[0][1], 2), verbose=False, conf=0.1, half=half)
      for _, image in frames:
        arena = process_part(image, 2)
        t = time.perf_counter()
        r = model.predict(arena, verbose=False, conf=0.1, half=half)[0]
        times.append((time.perf_counter() - t) * 1000)
        boxes.append(r.orig_boxes.detach().cpu().numpy().tolist())
      times.sort()
      out["fp16" if half else "fp32"] = {"p50_ms": round(times[len(times) // 2], 1), "mean_ms": round(sum(times) / len(times), 1),
                                         "_boxes": boxes}
    for min_conf in (0.1, 0.5, 0.7):
      hit = n_ref = n_cand = 0
      for ref, cand in zip(out["fp32"]["_boxes"], out["fp16"]["_boxes"]):
        h, a, b = match(ref, cand, min_conf)
        hit += h; n_ref += a; n_cand += b
      out[f"agreement_conf>={min_conf}"] = {"fp32_boxes": n_ref, "fp16_boxes": n_cand,
                                            "fp32_boxes_found_in_fp16": round(hit / max(1, n_ref), 4)}
    for k in ("fp32", "fp16"):
      out[k].pop("_boxes")
    report["models"].append(out)
    print(json.dumps(out), flush=True)
  args.output.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
  main()
