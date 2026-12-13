"""Read frames from read-only recorder output (``record_training_stream.py``).

Each part directory holds ``frames.mjpeg`` + ``frames.jsonl``.  The recorder's
monotonic clock is not guaranteed to share a base across processes (on
2026-11-07 it restarted near 0 in each part), so ``pts`` is wall-clock seconds:
the part's ``wall_time_start_ns`` plus the monotonic offset since its start.
Parts recorded back to back therefore keep their real gaps.  Frames are the
live MJPEG format (SDR, 645x1398), so no colour conversion is applied.
"""
import json
from pathlib import Path


def mjpeg_frames(dirs, fps=5.0, start=None, end=None):
  import cv2
  import numpy as np
  last = None
  for directory in sorted(Path(d) for d in dirs):
    summary = json.loads((directory / "summary.json").read_text())
    wall0, mono0 = summary["wall_time_start_ns"], summary["monotonic_start_ns"]
    rows = [json.loads(line) for line in (directory / "frames.jsonl").open()]
    with (directory / "frames.mjpeg").open("rb") as handle:
      for row in rows:
        pts = (wall0 + row["arrival_monotonic_ns"] - mono0) / 1e9
        if start is not None and pts < start:
          continue
        if end is not None and pts > end:
          break
        if last is not None and pts - last < 1.0 / fps - 1e-3:
          continue
        handle.seek(row["offset"])
        image = cv2.imdecode(np.frombuffer(handle.read(row["bytes"]), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
          continue
        last = pts
        yield pts, image
