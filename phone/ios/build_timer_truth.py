"""Author timer OCR on recorded frames -> per-frame ground truth (offline).

Reads the read-only recorder's MJPEG files (no phone, no network) and runs the
author's ``process_part1`` exactly as VisualFusion does.  Output feeds the
offline evaluation of ``timer_schedule.TimerSchedule``.
"""
import argparse
import json
import os
import socket
import sys
from pathlib import Path

IOS = Path(__file__).resolve().parent
DATA = Path("/Users/leyanwang/tools/KataCR-phone-data")
RECORDINGS = ("20261015-session01", "20261015-session02", "20261015-force9-session02",
              "20261015-force9-session03", "20261015-friendly-zrqquq-01", "20261015-friendly-zrqquq-02")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--every", type=int, default=3)
  args = parser.parse_args()
  if args.output.exists():
    raise FileExistsError("fresh output required")
  os.environ.update(JAX_PLATFORMS="cpu", KATACR_CONTROL="none", KATACR_TAP_MODE="dry")

  def no_network(*_a, **_k):
    raise OSError("offline OCR forbids network access")
  socket.socket.connect = no_network
  socket.create_connection = no_network
  sys.dont_write_bytecode = True
  sys.path.insert(0, str(IOS))
  import cv2
  import numpy as np
  import training_camp_live as live
  live._prepare_full_katacr(live.DEFAULT_SOURCE_ROOT)
  result = {"schema": "katacr.timer_truth/v1", "phone_used": False, "every": args.every, "recordings": {}}
  with live.shadow.KataCRRuntimePatches(live.DEFAULT_CHECKPOINT_ROOT, live.DEFAULT_PADDLEOCR_ROOT):
    from katacr.ocr_text.paddle_ocr import OCR
    from katacr.policy.visualization import visual_fusion as vf_module
    ocr = OCR(use_gpu=False, lang="en")
    for name in RECORDINGS:
      folder = DATA / name
      rows = [json.loads(line) for line in (folder / "frames.jsonl").open()]
      if not rows:
        continue
      out = []
      with (folder / "frames.mjpeg").open("rb") as mjpeg:
        for row in rows[::args.every]:
          mjpeg.seek(row["offset"])
          image = cv2.imdecode(np.frombuffer(mjpeg.read(row["bytes"]), np.uint8), cv2.IMREAD_COLOR)
          part1, _ = vf_module.process_part(image, 1, verbose=True)
          value = ocr.process_part1(part1, pil=False)
          out.append([row["frame"], row["arrival_monotonic_ns"] / 1e9,
                      float(value) if np.isfinite(value) else None])
      result["recordings"][name] = out
      print(json.dumps({"recording": name, "frames": len(out),
                        "finite": sum(v is not None for _, _, v in out)}), flush=True)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(result))


if __name__ == "__main__":
  main()
