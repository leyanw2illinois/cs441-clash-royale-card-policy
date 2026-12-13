"""Decode recorded games once into a local JPEG frame cache (offline only).

The user's HDR screen recordings take minutes to decode and tone-map, so the
perception benchmark decodes each one once, with exactly the frame selection
``extract_demo_sar.py`` used (``video_frames(video, 0, duration, fps=5)``, same
per-recording SDR white point), and keeps only frames inside the episode
windows of ``build_replay_dataset.py``.  Read-only recorder parts (MJPEG) are
already JPEG and are read directly by the benchmark, so they are not cached.

Output (``--out``, must be outside the synced project folder): ``frames/*.jpg``
(quality 95) + ``index.jsonl`` (pts, wall, file).  Nothing is uploaded; no
phone, WDA or network is touched.
"""
import argparse
import json
import os
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path

IOS = Path(__file__).resolve().parent


def _offline():
  def refuse(*_a, **_k):
    raise OSError("offline frame cache forbids network/device access")
  socket.socket.connect = refuse
  socket.create_connection = refuse


def creation_time(video: Path) -> float:
  out = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format_tags=creation_time",
                                 "-of", "csv=p=0", str(video)]).decode().strip()
  return datetime.fromisoformat(out.replace("Z", "+00:00")).timestamp()


def duration(video: Path) -> float:
  return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                        "-of", "csv=p=0", str(video)]).decode().strip())


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--video", type=Path, required=True)
  p.add_argument("--sdr-white-nits", type=float, required=True)
  p.add_argument("--windows", type=float, nargs=2, action="append", required=True, metavar=("WALL0", "WALL1"),
                 help="wall-clock windows to keep (repeatable)")
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--fps", type=float, default=5.0)
  p.add_argument("--quality", type=int, default=95)
  args = p.parse_args(argv)
  _offline()
  if str(args.out.resolve()).startswith(str(IOS.parent.resolve())):
    raise SystemExit("frame cache must live outside the (cloud-synced) project folder")
  if args.out.exists():
    raise SystemExit(f"fresh output directory required: {args.out}")
  (args.out / "frames").mkdir(parents=True)
  sys.path.insert(0, str(IOS))
  import cv2
  from extract_bbd_states import video_frames
  start = creation_time(args.video)
  windows = [(a, b) for a, b in args.windows]
  kept = 0
  with (args.out / "index.jsonl").open("x") as index:
    for pts, image in video_frames(args.video, 0.0, duration(args.video), fps=args.fps,
                                   sdr_white_nits=args.sdr_white_nits):
      wall = start + pts
      if not any(a <= wall <= b for a, b in windows):
        continue
      name = f"{pts:010.4f}.jpg"
      ok = cv2.imwrite(str(args.out / "frames" / name), image, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
      if not ok:
        raise RuntimeError(f"failed to write {name}")
      index.write(json.dumps({"pts": pts, "wall": wall, "file": name}) + "\n")
      kept += 1
      if kept % 500 == 0:
        print(json.dumps({"kept": kept, "pts": round(pts, 2)}), flush=True)
  summary = {"schema": "katacr.perception_frame_cache/v1", "video": str(args.video), "recording_start": start,
             "sdr_white_nits": args.sdr_white_nits, "fps": args.fps, "jpeg_quality": args.quality,
             "windows": windows, "frames": kept, "phone_used": False}
  (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
  print(json.dumps(summary))


if __name__ == "__main__":
  main()
