"""Held-out play-level detector test set (2026-11-10).

Offline only.  For every opponent play (RoyaleAPI truth: card, time, cell) in
the held-out last part of each game (same split as build_detector_realset.py:
after train_fraction + 4 s), saves arena crops at 0.4..4.0 s after the play
(every 0.4 s) -- including frames the training set dropped -- plus truth.
The server script scores old vs new detectors on: was the played unit seen as
its class (conf >= 0.6, the tracker's new-track threshold) near the play, and
how many confident enemy boxes have a class no opponent deck card can produce.
"""
import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

IOS = Path(__file__).resolve().parent
sys.path.insert(0, str(IOS))
import build_detector_realset as B  # noqa: E402


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--episodes", type=Path, default=IOS / "test_out/dataset_20261107/episodes")
  p.add_argument("--output-dir", type=Path, required=True)
  p.add_argument("--train-fraction", type=float, default=0.6)
  args = p.parse_args()
  out = args.output_dir
  (out / "images").mkdir(parents=True, exist_ok=False)
  os.environ.update(JAX_PLATFORMS="cpu", KATACR_CONTROL="none", KATACR_TAP_MODE="dry")
  import cv2
  import numpy as np
  import training_camp_live as live
  from extract_bbd_states import video_frames
  live._prepare_full_katacr(live.DEFAULT_SOURCE_ROOT)
  rows = []
  with live.shadow.KataCRRuntimePatches(live.DEFAULT_CHECKPOINT_ROOT, live.DEFAULT_PADDLEOCR_ROOT):
    from katacr.build_dataset.utils.split_part import process_part
    from katacr.constants.label_list import unit2idx
    for ep_path in sorted(args.episodes.glob("*.npy.xz")):
      game = ep_path.name.split(".")[0]
      ep = B.load_episode(ep_path)
      flags = ep["frame_flags"]
      wall0, wall1 = flags[0]["wall"], flags[-1]["wall"]
      video, vstart = B.video_for(wall0, wall1)
      if video is None:
        continue
      split_wall = wall0 + args.train_fraction * (wall1 - wall0) + 4.0
      opp_deck = ep["meta"]["opponent_deck"]
      for step, ps in sorted(ep["opponent_plays_by_step"].items()):
        for j, pl in enumerate(ps):
          wall = flags[step]["wall"]
          if wall < split_wall or not pl.get("card") or pl.get("is_ability") or pl["card"] == "_invalid" \
             or pl.get("xy") is None:
            continue
          base, kind = B.base_card(pl["card"])
          deck_kind = next((B.base_card(c)[1] for c in opp_deck if B.base_card(c)[0] == base), "")
          play_id = f"{game}_{step:05d}_{j}"
          frames = []
          for pts, image in video_frames(Path(video), wall - vstart + 0.4, 3.7, fps=2.5,
                                         sdr_white_nits=B.SDR_WHITE_NITS):
            arena = process_part(image, 2)
            name = f"{play_id}_{len(frames):02d}.jpg"
            cv2.imwrite(str(out / "images" / name), arena, [cv2.IMWRITE_JPEG_QUALITY, 90])
            frames.append({"file": name, "dt": round(vstart + pts - wall, 2)})
          rows.append({"play": play_id, "game": game, "card": pl["card"], "base": base,
                       "kind": kind or deck_kind, "cell": [float(pl["xy"][0]) + 0.5, float(pl["xy"][1]) + 0.5],
                       "single_unit": base in B.SINGLE_UNIT, "unit_in_labels": base in unit2idx,
                       "opp_deck": opp_deck, "frames": frames})
          print(json.dumps({"play": play_id, "card": pl["card"], "frames": len(frames)}), flush=True)
  (out / "plays.json").write_text(json.dumps({"schema": "katacr.play_eval_set/v1", "phone_used": False,
                                              "plays": rows}, indent=1))
  print(len(rows), "plays", sum(len(r["frames"]) for r in rows), "frames")


if __name__ == "__main__":
  main()
