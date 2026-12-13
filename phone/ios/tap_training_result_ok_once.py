#!/usr/bin/env python3
"""Dismiss one verified Training Camp result screen; no arbitrary tap API."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2


CLASH_ROYALE = "com.supercell.scroll"
RESULT_OK_RELATIVE = (0.5, 0.855)
MIN_MATCH = 0.98


def score(current, proof, box):
  x0, x1, y0, y1 = box
  h, w = proof.shape[:2]
  a = cv2.cvtColor(proof[int(y0*h):int(y1*h), int(x0*w):int(x1*w)], cv2.COLOR_BGR2GRAY)
  b = cv2.cvtColor(current[int(y0*h):int(y1*h), int(x0*w):int(x1*w)], cv2.COLOR_BGR2GRAY)
  return float(cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED)[0, 0])


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--proof", required=True, type=Path)
  ap.add_argument("--out-dir", required=True, type=Path)
  args = ap.parse_args()
  proof = cv2.imread(str(args.proof.resolve()), cv2.IMREAD_COLOR)
  if proof is None:
    raise SystemExit("proof image unreadable")
  args.out_dir.mkdir(parents=True, exist_ok=False)

  sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
  from katacr.policy.env.ios_io import WDAClient
  os.environ["KATACR_CONTROL"] = "wda"
  os.environ["KATACR_ENABLE_LIVE_TAPS"] = "YES"
  os.environ.pop("KATACR_TAP_MODE", None)

  c = WDAClient(timeout=30)
  tapped = False
  result = {"ok": False, "tapped": False}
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
      "winner": score(current, proof, (0.28, 0.72, 0.15, 0.25)),
      "ok": score(current, proof, (0.34, 0.66, 0.80, 0.91)),
    }
    if min(scores.values()) < MIN_MATCH:
      raise RuntimeError(f"Training Camp result mismatch: {scores}")
    w, h = c.size_points()
    x, y = RESULT_OK_RELATIVE[0] * (w - 1), RESULT_OK_RELATIVE[1] * (h - 1)
    t0 = time.perf_counter(); c.tap(x, y); tap_ms = (time.perf_counter() - t0) * 1000
    tapped = True
    time.sleep(2.0)
    after = c.screenshot(); cv2.imwrite(str(args.out_dir / "after.png"), after)
    result.update(ok=True, tapped=True, scores=scores, tap_points=[x, y], tap_ms=tap_ms,
                  before=str(args.out_dir / "before.png"), after=str(args.out_dir / "after.png"))
    print(json.dumps(result, indent=2)); return 0
  except BaseException as exc:
    result.update(tapped=tapped, error_type=type(exc).__name__, error=str(exc))
    print(json.dumps(result, indent=2)); return 2
  finally:
    try: c.delete_session()
    except BaseException: pass


if __name__ == "__main__":
  raise SystemExit(main())
