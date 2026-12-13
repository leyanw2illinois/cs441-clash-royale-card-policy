"""Human plays from in-game deploy labels (offline, author OCR).

When a card is deployed the game draws its name ("Hog Ride lvl 15") at the
deploy point for about a second; the author's dataset pipeline also relies on
this text.  Here the author's PaddleOCR reads the arena only inside windows
where the stable hand changed (from ``extract_demo_sar.py`` steps.jsonl), a
label is accepted only if it names a card that was in the stable hand just
before, and repeated reads of the same label are merged into one play.  The
cell is taken from the label (bottom centre, one row down) and is approximate
(about +-1 cell).  No phone, WDA or network.
"""
import argparse
import json
import os
import re
import socket
import sys
from pathlib import Path

IOS = Path(__file__).resolve().parent
LABEL_PATTERNS = (  # normalized text -> policy card
  ("hogrid", "hog-rider"), ("musket", "musketeer"), ("icespirit", "ice-spirit"),
  ("icegolem", "ice-golem"), ("skeleton", "skeletons"), ("cannon", "cannon"),
  ("fireball", "fireball"), ("thelog", "the-log"),
)


def card_from_text(text):
  norm = re.sub(r"[^a-z]", "", str(text).lower())
  for pattern, card in LABEL_PATTERNS:
    if pattern in norm:
      return card
  return None


def merge_reads(reads, gap=2.0):
  """One play per card per burst of label reads.

  The same card cannot be played twice within ~2 s (it goes to the back of the
  queue), so reads of one card closer than ``gap`` belong to one play even
  though the label drifts with the unit (or with the fireball in flight).
  Placement: first read for troops/buildings/log (units move away from the
  deploy point); for fireball the cell with the most reads (its target).
  """
  plays = []
  for read in sorted(reads, key=lambda r: r["pts"]):
    last = next((p for p in reversed(plays) if p["card"] == read["card"]), None)
    if last and read["pts"] - last["last_pts"] <= gap:
      last["last_pts"] = read["pts"]
      last["reads"] += read.get("count", 1)
      last["all_xy"].append((read["xy"], read.get("count", 1)))
      continue
    plays.append({"card": read["card"], "first_label_pts": read["pts"], "last_pts": read["pts"],
                  "xy": read["xy"], "text": read.get("text"), "reads": read.get("count", 1),
                  "all_xy": [(read["xy"], read.get("count", 1))]})
  for play in plays:
    if play["card"] == "fireball":
      play["xy"] = max(play["all_xy"], key=lambda item: item[1])[0]
    play["xy_reads"] = play.pop("all_xy")
  return plays


def stable_segments(rows):
  ready = [r for r in rows if r.get("ready") and r.get("cards") and len(set(r["cards"])) == 5]
  segments, run = [], []
  for row in ready:
    if run and row["cards"] == run[-1]["cards"]:
      run.append(row)
    else:
      if len(run) >= 2:
        segments.append(run)
      run = [row]
  if len(run) >= 2:
    segments.append(run)
  return segments


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--sar-dir", type=Path, required=True)
  source = parser.add_mutually_exclusive_group(required=True)
  source.add_argument("--video", type=Path)
  source.add_argument("--mjpeg-dir", type=Path, action="append")
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--sdr-white-nits", type=float, default=100.0)
  args = parser.parse_args()
  if args.output.exists():
    raise FileExistsError("fresh output required")
  os.environ.update(JAX_PLATFORMS="cpu", KATACR_CONTROL="none", KATACR_TAP_MODE="dry")

  def no_network(*_a, **_k):
    raise OSError("offline label OCR forbids network/device access")
  socket.socket.connect = no_network
  socket.create_connection = no_network
  sys.dont_write_bytecode = True
  sys.path.insert(0, str(IOS))
  import numpy as np
  import training_camp_live as live
  import training_camp_one_action as one_action
  from extract_bbd_states import video_frames

  rows = [json.loads(line) for line in (args.sar_dir / "steps.jsonl").open()]
  segments = stable_segments(rows)
  windows = []
  for before, after in zip(segments, segments[1:]):
    if before[0]["cards"] != after[0]["cards"]:
      windows.append({"start": before[-1]["pts"] - .4, "end": after[0]["pts"] + 2.0,
                      "pre_cards": before[0]["cards"], "post_cards": after[0]["cards"]})
  merged = []
  for window in windows:
    if merged and window["start"] <= merged[-1]["end"]:
      merged[-1]["end"] = max(merged[-1]["end"], window["end"])
      merged[-1]["pre_hands"].append(window["pre_cards"][1:])
    else:
      merged.append({**window, "pre_hands": [window["pre_cards"][1:]]})

  cell_w = (one_action.GRID_PIXEL_END[0] - one_action.GRID_PIXEL_ORIGIN[0]) / one_action.GRID_SIZE[0]
  cell_h = (one_action.GRID_PIXEL_END[1] - one_action.GRID_PIXEL_ORIGIN[1]) / one_action.GRID_SIZE[1]
  reads = []
  live._prepare_full_katacr(live.DEFAULT_SOURCE_ROOT)
  with live.shadow.KataCRRuntimePatches(live.DEFAULT_CHECKPOINT_ROOT, live.DEFAULT_PADDLEOCR_ROOT):
    from katacr.ocr_text.paddle_ocr import OCR
    from katacr.policy.visualization import visual_fusion as vf_module
    ocr = OCR(use_gpu=False, lang="en")
    for window in merged:
      allowed = {card for hand in window["pre_hands"] for card in hand}
      if args.mjpeg_dir:
        from recorded_frames import mjpeg_frames
        frames = mjpeg_frames(args.mjpeg_dir, fps=5, start=window["start"], end=window["end"])
      else:
        frames = video_frames(args.video, window["start"], window["end"] - window["start"],
                              fps=5, sdr_white_nits=args.sdr_white_nits)
      for pts, image in frames:
        part2 = vf_module.process_part(image, 2)
        result = ocr(part2, pil=False)[0] or []
        for box, (text, conf) in result:
          card = card_from_text(text)
          if card is None or card not in allowed or conf < .5:
            continue
          box = np.asarray(box, float)
          cx, bottom = box[:, 0].mean(), box[:, 1].max()
          x = int(np.clip((cx - one_action.GRID_PIXEL_ORIGIN[0]) / cell_w, 0, 17))
          y = int(np.clip((bottom - one_action.GRID_PIXEL_ORIGIN[1]) / cell_h + 1, 0, 31))
          reads.append({"pts": pts, "card": card, "text": text, "conf": float(conf), "xy": [x, y]})
  reads.sort(key=lambda r: r["pts"])
  plays = merge_reads(reads)
  # attach game time / step index / slot from the stable hand just before
  for play in plays:
    before = [s for s in segments if s[-1]["pts"] <= play["first_label_pts"]]
    hand = before[-1][0]["cards"] if before else None
    play["pre_cards"] = hand
    play["slot"] = hand.index(play["card"]) if hand and play["card"] in hand[1:] else None
    nearest = min(rows, key=lambda r: abs(r["pts"] - play["first_label_pts"]))
    play["time"] = nearest.get("time")
    play["index"] = nearest["index"]
  report = {"schema": "katacr.demo_label_plays/v2", "phone_used": False,
            "windows": len(merged), "label_reads": len(reads), "reads": reads, "plays": plays,
            "cell_note": "label bottom-centre + 1 row; approximate (+-1 cell)"}
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(report, indent=1, default=str))
  print(json.dumps({"windows": len(merged), "reads": len(reads), "plays": len(plays)}))
  for play in plays:
    print(round(play["first_label_pts"], 1), play["time"], play["card"], play["slot"], play["xy"], play["reads"])


if __name__ == "__main__":
  main()
