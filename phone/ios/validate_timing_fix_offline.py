"""Offline checks for the 2026-11-07 changes on real saved frames (no phone).

1. v16 action_002 (2026-10-11): the game accepted an Ice Golem play but the
   then-current reader saw Ice Spirit as Ice Golem.  Re-read the saved
   before/after evidence with the current fast-hand reader.
(A parallel timer/elixir OCR experiment was also run on 2026-11-07: outputs
were identical on 40 recorded frames but per-frame time did not improve
(349 ms vs 349 ms), so it was withdrawn; see
test_out/timing_fix_20261107/rejected_parallel_ocr/.)
"""
import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

IOS = Path(__file__).resolve().parent


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  if args.output.exists():
    raise FileExistsError("fresh output file required")
  os.environ.update(JAX_PLATFORMS="cpu", KATACR_CONTROL="none", KATACR_TAP_MODE="dry",
                    MPLCONFIGDIR="/private/tmp/katacr-validate-mpl")
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS", None)

  def no_network(*_a, **_k):
    raise OSError("offline validation forbids device/network access")
  socket.socket.connect = no_network
  socket.create_connection = no_network
  sys.dont_write_bytecode = True
  sys.path.insert(0, str(IOS))
  import cv2
  import numpy as np
  import training_camp_live as live
  import training_camp_fast_confirm as fast

  report = {"schema": "katacr.timing_fix_offline_validation/v1", "phone_used": False}
  with live.LiveModelRuntime(
    source_root=live.DEFAULT_SOURCE_ROOT, checkpoint_root=live.DEFAULT_CHECKPOINT_ROOT,
    paddleocr_root=live.DEFAULT_PADDLEOCR_ROOT,
    policy_dir=live.DEFAULT_CHECKPOINT_ROOT / live.DEFAULT_POLICY_RELATIVE, policy_epoch=3, rtg=3.0,
    torch_device="auto", decision_stride=1, fast_hand_confirmation=True,
  ) as runtime:
    # 1. v16 misread recheck ---------------------------------------------
    v16 = IOS / "test_out/training_camp_base_v16_20261011/action_002"
    pre_cards = ["musketeer", "ice-golem", "fireball", "ice-spirit", "cannon"]  # from before.png
    runtime.reset_episode(episode_id="offline-v16-recheck")
    reads = {}
    for name in ("before", "after"):
      info, _timing = runtime.read_fast_hand(cv2.imread(str(v16 / f"{name}.png"), cv2.IMREAD_COLOR))
      accepted, proof = fast.validate_fast_rotation(info, pre_cards=pre_cards, selected_slot=1)
      reads[name] = {"cards": (info.get("card_correction") or {}).get("cards"),
                     "hand_costs": (info.get("card_correction") or {}).get("hand_costs"),
                     "correction_reason": (info.get("card_correction") or {}).get("reason"),
                     "rotation_accepted": accepted is not None, "rotation_reason": proof.get("reason")}
    original = json.loads((v16 / "result.json").read_text())
    report["v16_action002_recheck"] = {
      "pre_cards_from_before_png": pre_cards, "selected_slot": 1,
      "oct11_reader_cards_after": original["verification"][-1].get("cards"),
      "current_reader": reads,
    }

  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(report, indent=2, default=str))
  print(json.dumps(report, indent=1, default=str)[:4000])


if __name__ == "__main__":
  main()
