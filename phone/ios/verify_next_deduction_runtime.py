"""Real LiveModelRuntime + --next-card-deduction on a recorded stuck game.

No phone, no WDA.  Loads the live runtime exactly as training_camp_live.py
does (flag on or off), seeds the verified deck cycle with the hand/queue the
overnight game logged when it got stuck, then feeds that game's recorded
MJPEG frames through ``runtime.process``.  Counts ready frames and the
corrector's reasons.  With the flag off the frames must stay rejected.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

IOS = Path(__file__).resolve().parent
sys.path.insert(0, str(IOS))

LIVE = Path("/Users/leyanwang/tools/KataCR-phone-data/overnight_20261109/live")
REC = Path("/Volumes/TOSHIBA EXT/KataCR-overnight-20261109/rec")


def stuck_state(game):
  last_tick = None
  for line in (LIVE / game / "events.jsonl").open():
    e = json.loads(line)
    if e.get("event") == "decision_tick" and e.get("captured_at"):
      last_tick = e["captured_at"]
    v = (e.get("card_correction") or {}).get("verified_deck_cycle") or {}
    if e.get("event") == "frame_skipped" and v.get("reason") == "current_next_unknown":
      state = (v["hand"], v["queue"])
  return state, last_tick


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--game", default="20261109night_21_threat")
  p.add_argument("--frames", type=int, default=30)
  p.add_argument("--off", action="store_true", help="flag off (control)")
  p.add_argument("--policy-dir", type=Path,
                 default=Path("/Users/leyanwang/tools/KataCR-retrained-checkpoints/ft5_final_20261108/policy/ckpt"))
  p.add_argument("--policy-epoch", type=int, default=1)
  p.add_argument("--output", type=Path, required=True)
  args = p.parse_args()
  import perception_extract as X
  import perception_truth as T
  X.offline_environment()
  import cv2
  import training_camp_live as live
  (hand, queue), last_tick = stuck_state(args.game)
  report = {"schema": "katacr.next_deduction_runtime_smoke/v1", "phone_used": False, "game": args.game,
            "flag": not args.off, "seed_hand": hand, "seed_queue": queue}
  with live.LiveModelRuntime(
      source_root=live.DEFAULT_SOURCE_ROOT, checkpoint_root=live.DEFAULT_CHECKPOINT_ROOT,
      paddleocr_root=live.DEFAULT_PADDLEOCR_ROOT, policy_dir=args.policy_dir, policy_epoch=args.policy_epoch,
      rtg=3.0, torch_device="auto", decision_stride=1, fast_hand_confirmation=True,
      policy_frame_cache=False, timer_ocr_schedule=True, hand_art_veto=True,
      next_card_deduction=not args.off) as runtime:
    report["runtime_info_next_card_deduction"] = runtime.runtime_info.get("next_card_deduction")
    runtime.reset_episode("smoke")
    cycle = runtime.sar.known_deck_card_corrector.verified_cycle
    cycle.hand, cycle.queue = tuple(hand), tuple(queue)
    reasons, ready, cards = Counter(), 0, Counter()
    t0 = T.iso(last_tick) + 3.0
    for i, (wall, image) in enumerate(X.mjpeg_frames([str(REC / args.game)], t0, t0 + 120, fps=2.0)):
      if i >= args.frames:
        break
      captured = live.shadow.CapturedFrame(frame_id=i + 1, image=image, captured_monotonic=wall, capture_ms=0.0)
      tick = runtime.process(captured)
      diag = runtime.sar.known_deck_card_corrector.last_diagnostics
      reasons[str(diag.get("reason"))] += 1
      if tick is not None:
        ready += 1
        cards[tuple(tick.info["cards"])] += 1
    report.update(frames=i, ready=ready, corrector_reasons=dict(reasons),
                  ready_cards={" ".join(k): v for k, v in cards.items()}, final_cycle=cycle.snapshot())
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(report, indent=1, default=str))
  print(json.dumps(report, default=str))


if __name__ == "__main__":
  main()
