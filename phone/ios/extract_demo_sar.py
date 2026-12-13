"""User demonstration video -> per-step perception states and human actions.

Offline only (no WDA/phone/network).  Frames are taken at ``--fps`` by real
video PTS (HDR PQ -> sRGB, 645x1398 like the live MJPEG stream) and run
through the author's SARBuilder with the same local checkpoints and known-deck
card corrector as the live runner.  Unlike the live loop, the author's own
ActionBuilder action discovery stays enabled, because here the plays are the
human's and must be read from the screen (card leaving the hand + deploy label
position), exactly as the author's dataset pipeline labelled expert video.
Reward is 0 as in the live runner.  Nothing is interpolated or invented:
frames whose perception is not ready (or that raise) are kept with a reason.
"""
import argparse
import json
import os
import pickle
import socket
import subprocess
import sys
import time
from pathlib import Path

IOS = Path(__file__).resolve().parent


def unit_summary(unit, idx2unit):
  cls = unit.get("cls")
  bel = unit.get("bel")
  xy = unit.get("xy")
  return {"name": idx2unit.get(cls, str(cls)),
          "bel": None if bel is None else int(bel),
          "xy": None if xy is None else [float(v) for v in xy]}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  source = parser.add_mutually_exclusive_group(required=True)
  source.add_argument("--video", type=Path)
  source.add_argument("--mjpeg-dir", type=Path, action="append",
                      help="read-only recorder part directory (repeat for chained parts)")
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--fps", type=float, default=5.0)
  parser.add_argument("--start", type=float, default=0.0)
  parser.add_argument("--duration", type=float, default=None)
  # Fitted on 2026-11-07 against live MJPEG UI pixels (MAE 7.6 vs 29 at 203).
  parser.add_argument("--sdr-white-nits", type=float, default=100.0)
  parser.add_argument("--detector-weights", type=Path, nargs=2, metavar=("DETECTOR1", "DETECTOR2"), default=None,
                      help="offline opt-in: use these two YOLO weights instead of the author's v0.7.13 pair")
  args = parser.parse_args()
  if args.output_dir.exists():
    raise FileExistsError("fresh output directory required")
  args.output_dir.mkdir(parents=True)
  os.environ.update(JAX_PLATFORMS="cpu", KATACR_CONTROL="none", KATACR_TAP_MODE="dry",
                    MPLCONFIGDIR="/private/tmp/katacr-demo-mpl")
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS", None)

  def no_network(*_a, **_k):
    raise OSError("offline demo extraction forbids network/device access")
  socket.socket.connect = no_network
  socket.create_connection = no_network
  sys.dont_write_bytecode = True
  sys.path.insert(0, str(IOS))
  import numpy as np
  import training_camp_live as live
  from extract_bbd_states import video_frames
  from policy_unit_filter import filter_policy_units

  duration = args.duration
  if duration is None and args.video is not None:
    duration = float(subprocess.check_output(
      ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(args.video)]
    ).decode().strip()) - args.start
  live._prepare_full_katacr(live.DEFAULT_SOURCE_ROOT)
  steps, rows = [], []
  started = time.monotonic()
  detectors = None
  if args.detector_weights:
    import hashlib
    detectors = [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                 for p in args.detector_weights]
  with live.shadow.KataCRRuntimePatches(live.DEFAULT_CHECKPOINT_ROOT, live.DEFAULT_PADDLEOCR_ROOT,
                                        detector_paths=args.detector_weights):
    from katacr.policy.perceptron.sar_builder import SARBuilder
    from katacr.constants.label_list import idx2unit
    sar = SARBuilder(verbose=False)
    runtime_info = live.shadow.configure_sar_runtime(sar, "auto")
    sar.reset()
    sar.known_deck_card_corrector.set_expected_hand(None)

    def process_frame(row, image):
      updated = sar.update(image)
      if updated is None:
        row["reason"] = "sar_update_none"
        return None
      info, _ = updated
      detections = int(len(info["arena"].get_data()))
      ready, reason = live.shadow._frame_readiness(info, detections)
      state = sar.state_builder.get_state(verbose=False)
      action = sar.action_builder.get_action(verbose=False)
      state, _unit_filter = filter_policy_units(state, idx2unit=idx2unit)
      correction = info.get("card_correction") or {}
      xy = action.get("xy")
      row.update(
        ready=bool(ready), reason=reason,
        time=None if not np.isfinite(info["time"]) else int(info["time"]),
        cards=list(info["cards"]), elixir=info.get("elixir"),
        correction_reason=correction.get("reason"),
        action={"card_id": int(action.get("card_id") or 0),
                "xy": None if xy is None else [int(v) for v in xy]},
        units=[unit_summary(u, idx2unit) for u in state["unit_infos"]],
      )
      return state

    if args.mjpeg_dir:
      from recorded_frames import mjpeg_frames
      frames = mjpeg_frames(args.mjpeg_dir, fps=args.fps)
    else:
      frames = video_frames(args.video, args.start, duration, fps=args.fps,
                            sdr_white_nits=args.sdr_white_nits)
    for index, (pts, image) in enumerate(frames):
      t0 = time.perf_counter()
      row = {"index": index, "pts": pts, "ready": False}
      try:
        state = process_frame(row, image)
      except Exception as error:  # keep going; record the failure for review
        state = None
        row.update(ready=False, reason=f"error:{type(error).__name__}:{error}")
      if state is not None:
        steps.append({"index": index, "pts": pts, "ready": row["ready"], "state": state,
                      "action": row["action"], "time": row.get("time"),
                      "cards": row.get("cards"), "elixir": row.get("elixir")})
      row["perception_ms"] = (time.perf_counter() - t0) * 1000.0
      rows.append(row)
      if index % 50 == 0:
        print(json.dumps({"index": index, "pts": round(pts, 2), "ready": row["ready"],
                          "time": row.get("time"), "elapsed": round(time.monotonic() - started)}),
              flush=True)
  with (args.output_dir / "steps.pkl").open("wb") as handle:
    pickle.dump(steps, handle)
  with (args.output_dir / "steps.jsonl").open("w") as handle:
    for row in rows:
      handle.write(json.dumps(row, default=str) + "\n")
  plays = [r for r in rows if (r.get("action") or {}).get("card_id")]
  summary = {"schema": "katacr.demo_sar/v1", "phone_used": False,
             "video": str(args.video) if args.video else None,
             "mjpeg_dirs": [str(d) for d in args.mjpeg_dir or []],
             "fps": args.fps, "sdr_white_nits": args.sdr_white_nits, "frames": len(rows), "ready": sum(r["ready"] for r in rows),
             "errors": sum(str(r.get("reason", "")).startswith("error:") for r in rows),
             "detected_human_plays": len(plays), "elapsed_seconds": time.monotonic() - started,
             "detectors": detectors or "author_v0.7.13",
             "runtime": {k: runtime_info.get(k) for k in ("torch_device", "known_deck", "card_profile_sha256")}}
  (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
  print(json.dumps(summary))


if __name__ == "__main__":
  main()
