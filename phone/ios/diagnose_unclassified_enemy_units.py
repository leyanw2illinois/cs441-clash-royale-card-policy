"""Why are some new enemy units unclassified (cls=None) in the 20261107 episodes?

Offline only (recorded videos, no phone, no network).  For each opponent play
from ``opp_detector_v2_perception_issues.json`` whose card was never seen but
where a new *unclassified* enemy unit appeared within 4 s, this:

* finds that unit in the episode (first frame, cell xy);
* decodes the source video frames around it (same decoding as
  ``extract_demo_sar.py``) and runs both author YOLO detectors raw
  (``ComboDetector``, no tracker, conf floor 0.05, same NMS);
* records every box whose center is within ``--radius`` cells of the unit:
  class name, confidence, belong;
* saves an arena crop with those boxes drawn for a visual check.

An unclassified unit means the author StateBuilder built it from a health
bar without any body box ever tracked for it.  The live/extraction pipeline
uses ByteTrack: predict conf 0.1, a new track needs conf >= 0.6
(``bytetrack.yaml``).  So the question per event is whether the body was
(a) detected as the right class below 0.6, (b) detected as another class,
or (c) not detected at all.
"""
from __future__ import annotations

import argparse
import io
import json
import lzma
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

IOS = Path(__file__).resolve().parent
sys.path.insert(0, str(IOS))

VIDEOS = [  # (path, creation_time) of the 2026-11-07 recordings used for the dataset
  ("/Users/leyanwang/Downloads/ScreenRecording_11-07-2026 13-33-39_1.MP4", "2026-11-07T19:33:39+00:00"),
  ("/Users/leyanwang/Downloads/ScreenRecording_11-07-2026 13-40-56_1.MP4", "2026-11-07T19:40:56+00:00"),
]
DURATIONS = [378.54, 1191.25]
SDR_WHITE_NITS = 203.0  # value used by the sar_rec1/sar_rec2 extraction runs
FOCUS = {"miner", "tombstone", "mini-pekka", "barbarian-barrel", "mirror", "ice-wizard", "vines", "furnace",
         "wizard", "electro-wizard", "royal-delivery", "giant-skeleton", "goblin-curse"}


def load_episode(path):
  import numpy as np
  return np.load(io.BytesIO(lzma.open(path).read()), allow_pickle=True).item()


def new_unclassified(ep, frame, horizon_frames=21):
  """First-seen unclassified enemy units in [frame, frame + horizon]: (frame, xy)."""
  import numpy as np
  def keyset(i):
    out = []
    for u in ep["state"][i]["unit_infos"] or ():
      if u.get("cls") is None and u.get("bel") == 1 and u.get("xy") is not None:
        out.append(np.asarray(u["xy"], float))
    return out
  prev = keyset(max(frame - 1, 0))
  found = []
  for i in range(frame, min(frame + horizon_frames, len(ep["state"]))):
    cur = keyset(i)
    for xy in cur:
      if all(np.linalg.norm(xy - p) > 2.0 for p in prev) and all(np.linalg.norm(xy - q[1]) > 2.0 for q in found):
        found.append((i, xy))
    prev = cur
  return found


def wall_to_video(wall):
  for (path, start), dur in zip(VIDEOS, DURATIONS):
    t = wall - datetime.fromisoformat(start).timestamp()
    if 0 <= t <= dur:
      return path, t
  return None, None


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--issues", type=Path, default=IOS / "test_out/opp_detector_v2_perception_issues.json")
  p.add_argument("--episodes", type=Path, default=IOS / "test_out/dataset_20261107/episodes")
  p.add_argument("--output-dir", type=Path, default=IOS / "test_out/perception_20261110/unclassified_units")
  p.add_argument("--radius", type=float, default=2.5)
  p.add_argument("--before", type=float, default=0.4)
  p.add_argument("--after", type=float, default=2.0)
  p.add_argument("--max-events", type=int, default=60)
  args = p.parse_args(argv)
  args.output_dir.mkdir(parents=True, exist_ok=True)
  (args.output_dir / "crops").mkdir(exist_ok=True)
  os.environ.update(JAX_PLATFORMS="cpu", KATACR_CONTROL="none", KATACR_TAP_MODE="dry")
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS", None)

  import cv2
  import numpy as np
  import training_camp_live as live
  from extract_bbd_states import video_frames
  issues = json.loads(args.issues.read_text())
  events = [e for e in issues["never_seen_misses"]
            if "?" in (e.get("enemy_units_new_in_next_4s") or {}) and e["truth_card"] in FOCUS][: args.max_events]
  live._prepare_full_katacr(live.DEFAULT_SOURCE_ROOT)
  rows = []
  with live.shadow.KataCRRuntimePatches(live.DEFAULT_CHECKPOINT_ROOT, live.DEFAULT_PADDLEOCR_ROOT):
    from katacr.yolov8.combo_detect import ComboDetector, path_detectors
    from katacr.build_dataset.utils.split_part import process_part
    from katacr.policy.perceptron.utils import pixel2cell, cell2pixel
    from katacr.constants.label_list import idx2unit
    det = ComboDetector(path_detectors, tracker=None, conf=0.05)
    episodes = {}
    for k, e in enumerate(events):
      ep = episodes.setdefault(e["episode"], load_episode(args.episodes / e["episode"]))
      units = new_unclassified(ep, e["frame"])
      row = {"episode": e["episode"], "t_s": e["t_s"], "truth_card": e["truth_card"], "units": []}
      for fi, xy in units[:2]:
        wall = ep["frame_flags"][fi]["wall"]
        video, t = wall_to_video(wall)
        u = {"frame": fi, "xy": [round(float(v), 1) for v in xy], "video_t": None if t is None else round(t, 2),
             "frames": []}
        if video is None:
          u["error"] = "no_video_for_wall"
          row["units"].append(u)
          continue
        strip = []
        for pts, image in video_frames(Path(video), max(t - args.before, 0), args.before + args.after, fps=5,
                                       sdr_white_nits=SDR_WHITE_NITS):
          arena = process_part(image, 2)
          res = det.infer(arena)
          data = res.get_data()  # xyxy, conf, cls, bel (no track id without tracker)
          near = []
          for b in data:
            x0, y0, x1, y1 = [float(v) for v in b[:4]]
            conf, cls, bel = float(b[-3]), int(b[-2]), int(b[-1])
            c = pixel2cell(np.array([(x0 + x1) / 2, (y0 + y1) / 2]))
            if np.linalg.norm(c - xy) <= args.radius:
              near.append({"name": idx2unit[cls], "conf": round(conf, 3), "bel": bel,
                           "box": [round(x0), round(y0), round(x1), round(y1)]})
          near.sort(key=lambda d: -d["conf"])
          u["frames"].append({"dt": round(pts - t, 2), "near": near})
          if len(u["frames"]) % 2 == 1 and len(strip) < 6:
            img = arena.copy()
            for d in near:
              if d["conf"] < 0.1:
                continue
              x0, y0, x1, y1 = d["box"]
              color = (0, 0, 255) if d["bel"] else (255, 0, 0)
              cv2.rectangle(img, (x0, y0), (x1, y1), color, 1)
              cv2.putText(img, f"{d['name'][:12]} {d['conf']:.2f}", (x0, max(y0 - 2, 8)),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
            cx, cy = [int(v) for v in cell2pixel(xy)]
            h, w = img.shape[:2]
            x0, y0 = min(max(cx - 80, 0), w - 160), min(max(cy - 90, 0), h - 160)
            tile = cv2.resize(img[y0:y0 + 160, x0:x0 + 160], (320, 320), interpolation=cv2.INTER_NEAREST)
            cv2.putText(tile, f"dt={pts - t:+.1f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
            cv2.putText(tile, f"dt={pts - t:+.1f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            strip.append(tile)
        if strip:
          cv2.imwrite(str(args.output_dir / "crops" / f"{k:02d}_{e['truth_card']}_{fi}.png"), np.hstack(strip))
        row["units"].append(u)
      rows.append(row)
      print(json.dumps({"k": k, "card": e["truth_card"], "units": len(row["units"])}), flush=True)

  # per event: the best body evidence near the unclassified unit
  verdicts = Counter()
  per_card = defaultdict(Counter)
  for row in rows:
    card = row["truth_card"]
    names = {card, card.replace("-", "_")}
    best_right, best_other = 0.0, (0.0, None)
    for u in row["units"]:
      for f in u.get("frames", []):
        for d in f["near"]:
          if "bar" in d["name"] or d["name"] in ("clock", "text", "elixir"):
            continue
          if d["bel"] != 1:  # 1 = enemy
            continue
          if d["name"] in names or d["name"].startswith(card):
            best_right = max(best_right, d["conf"])
          elif d["conf"] > best_other[0]:
            best_other = (d["conf"], d["name"])
    if best_right >= 0.6:
      v = "right_class_>=0.6"
    elif best_right >= 0.1:
      v = "right_class_0.1-0.6"
    elif best_right > 0:
      v = "right_class_<0.1"
    elif best_other[0] >= 0.1:
      v = "other_class_only"
    else:
      v = "no_body_box"
    row["verdict"], row["best_right_conf"], row["best_other"] = v, best_right, best_other
    verdicts[v] += 1
    per_card[card][v] += 1
  out = {"schema": "katacr.unclassified_enemy_units/v1", "phone_used": False, "events": len(rows),
         "verdicts": dict(verdicts), "per_card": {c: dict(v) for c, v in per_card.items()}, "rows": rows}
  (args.output_dir / "UNCLASSIFIED_UNITS.json").write_text(json.dumps(out, indent=1))
  print(json.dumps({k: out[k] for k in ("events", "verdicts", "per_card")}, indent=1))


if __name__ == "__main__":
  main()
