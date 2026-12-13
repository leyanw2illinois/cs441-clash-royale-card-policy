#!/usr/bin/env python3
"""Dismiss one Training Camp result screen with two stable checks.

Same procedure the 2026-11-07/08 sessions used by hand after
``tap_training_result_ok_once.py`` refused: the "Winner!" crop sits in front
of an animated king tower (0.963-0.964 vs the 0.98 bar), so only the Trainer
result panel and the OK button are required to match the reference
(>= 0.98 each).  Clash Royale must be foreground; exactly one tap on the fixed
OK point; before/after screenshots and all scores are saved.  No other input.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2

IOS = Path(__file__).resolve().parent
sys.path.insert(0, str(IOS))
from tap_training_result_ok_once import CLASH_ROYALE, MIN_MATCH, RESULT_OK_RELATIVE, score  # noqa: E402


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--proof", type=Path, default=IOS / "test_out/nav_proofs_20261207/training_result_royal_trainers_20261207.png")
  # 2026-12-07: the game now shows the trainer's clan as "Royal Trainers" with a new badge (was "36ono scope"), so the
  # reference is today's Training Camp result screenshot.  Crops and the 0.98 bar are unchanged.
  # Previous reference: test_out/training_current_20261009_2020.png
  ap.add_argument("--out-dir", required=True, type=Path)
  args = ap.parse_args()
  proof = cv2.imread(str(args.proof), cv2.IMREAD_COLOR)
  if proof is None:
    raise SystemExit("proof image unreadable")
  args.out_dir.mkdir(parents=True, exist_ok=False)
  sys.path.insert(0, str(IOS.parent))
  from katacr.policy.env.ios_io import WDAClient
  os.environ["KATACR_CONTROL"] = "wda"
  os.environ["KATACR_ENABLE_LIVE_TAPS"] = "YES"
  os.environ.pop("KATACR_TAP_MODE", None)
  c = WDAClient(timeout=30)
  result = {"ok": False, "tapped": False, "checks": ["trainer_result", "ok"], "min_match": MIN_MATCH}
  try:
    c.status(); c.session()
    app = c.active_app()
    if app.get("bundleId") != CLASH_ROYALE:
      raise RuntimeError(f"Clash Royale is not foreground: {app}")
    current = c.screenshot()
    if current.shape != proof.shape:
      raise RuntimeError(f"shape mismatch: {current.shape} != {proof.shape}")
    cv2.imwrite(str(args.out_dir / "before.png"), current)
    scores = {
      "trainer_result": score(current, proof, (0.08, 0.92, 0.18, 0.48)),
      "winner_not_required": score(current, proof, (0.28, 0.72, 0.15, 0.25)),
      "ok": score(current, proof, (0.34, 0.66, 0.80, 0.91)),
    }
    # 2026-11-14 (user-approved): the panel crop above contains the three crowns, so it only matches a 0-3 loss.
    # A result with a different crown count is accepted only if the trainer's name banner, the "VS" mark and the
    # OK button all match (>= 0.98 each): still the Training Camp result against this trainer, whatever the score.
    scores["trainer_banner"] = score(current, proof, (0.10, 0.90, 0.325, 0.385))
    scores["vs"] = score(current, proof, (0.44, 0.56, 0.395, 0.43))
    result["scores"] = scores
    full_panel = min(scores["trainer_result"], scores["ok"]) >= MIN_MATCH
    banner = min(scores["trainer_banner"], scores["vs"], scores["ok"]) >= MIN_MATCH
    result["matched_by"] = "panel" if full_panel else "banner" if banner else None
    if not (full_panel or banner):
      raise RuntimeError(f"Training Camp result mismatch: {scores}")
    w, h = c.size_points()
    x, y = RESULT_OK_RELATIVE[0] * (w - 1), RESULT_OK_RELATIVE[1] * (h - 1)
    c.tap(x, y)
    result.update(tapped=True, tap_points=[x, y])
    time.sleep(2.0)
    cv2.imwrite(str(args.out_dir / "after.png"), c.screenshot())
    result["ok"] = True
    return 0
  except BaseException as exc:
    result.update(error_type=type(exc).__name__, error=str(exc))
    return 2
  finally:
    (args.out_dir / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result))
    try:
      c.delete_session()
    except BaseException:
      pass


if __name__ == "__main__":
  raise SystemExit(main())
