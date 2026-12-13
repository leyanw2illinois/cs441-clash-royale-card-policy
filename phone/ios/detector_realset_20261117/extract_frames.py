"""Decode the arena crops of every battle frame (episode step) of one source, exactly as the raw-box dump saw them.

Reuses the pipeline's decoding unchanged: extract_bbd_states.video_frames(video, 0, ffprobe duration, fps=5,
sdr_white_nits=203) for the HDR screen recordings (same arguments as extract_demo_sar.py in run_dump.sh /
run_stage1.sh) and recorded_frames.mjpeg_frames(dirs, fps=5) for the phone MJPEG game; the enumeration index of that
iterator is the raw-box `frame` index, and each saved frame's pts is checked against rawboxes.npz (|dpts| < 1e-3).
Arena = katacr process_part(image, 2) (BGR, 576x896), as VisualFusion / the 11-10 build_detector_realset.py.
Output: <out>/<battle_tag>/<step:05d>.jpg (JPEG q95) + <out>/<battle_tag>/frames.json.
Usage: extract_frames.py SAR_NAME OUT_DIR
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rs_common as R  # noqa: E402

sys.path.insert(0, str(R.IOS))


def main():
  sar, out = sys.argv[1], Path(sys.argv[2])
  import cv2
  from katacr.build_dataset.utils.split_part import process_part
  games = []
  for f in R.episode_files():
    G = R.load_game(f)
    if G["sar"] == sar:
      games.append(G)
  need = {}
  for G in games:
    (out / G["tag"]).mkdir(parents=True, exist_ok=True)
    for s, (fr, pts) in enumerate(zip(G["frame_of_step"], G["pts_of_step"])):
      need[int(fr)] = (G["tag"], s, float(pts))
  src = R.SOURCES[sar][2]
  if "video" in src:
    from extract_bbd_states import video_frames
    dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                         "csv=p=0", src["video"]]).decode().strip())
    frames = video_frames(Path(src["video"]), 0.0, dur, fps=5.0, sdr_white_nits=src["nits"])
  else:
    from recorded_frames import mjpeg_frames
    frames = mjpeg_frames([Path(d) for d in src["mjpeg"]], fps=5.0)
  last = max(need)
  t0 = time.monotonic()
  done, bad = 0, 0
  meta = {G["tag"]: {} for G in games}
  for idx, (pts, image) in enumerate(frames):
    if idx in need:
      tag, s, p_exp = need[idx]
      if abs(pts - p_exp) > 1e-3:
        bad += 1
        print(json.dumps({"pts_mismatch": idx, "pts": pts, "exp": p_exp}), flush=True)
      arena = process_part(image, 2)
      cv2.imwrite(str(out / tag / f"{s:05d}.jpg"), arena, [cv2.IMWRITE_JPEG_QUALITY, 95])
      meta[tag][s] = {"frame": idx, "pts": pts, "shape": list(arena.shape)}
      done += 1
      if done % 200 == 0:
        print(json.dumps({"sar": sar, "done": done, "of": len(need), "idx": idx, "elapsed": round(time.monotonic() - t0)}),
              flush=True)
    if idx >= last:
      break
  for tag, m in meta.items():
    (out / tag / "frames.json").write_text(json.dumps(m))
  print(json.dumps({"sar": sar, "DONE": done, "need": len(need), "pts_mismatch": bad,
                    "elapsed": round(time.monotonic() - t0)}), flush=True)


if __name__ == "__main__":
  main()
