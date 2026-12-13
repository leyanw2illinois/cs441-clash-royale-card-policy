#!/usr/bin/env python3
"""Open Clash Royale's verified ladder hamburger menu exactly once."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2


def match(current, proof, box):
  x0, x1, y0, y1 = box
  h, w = proof.shape[:2]
  a = cv2.cvtColor(proof[int(y0*h):int(y1*h), int(x0*w):int(x1*w)], cv2.COLOR_BGR2GRAY)
  b = cv2.cvtColor(current[int(y0*h):int(y1*h), int(x0*w):int(x1*w)], cv2.COLOR_BGR2GRAY)
  return float(cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED)[0, 0])


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--proof", required=True, type=Path)
  ap.add_argument("--out-dir", required=True, type=Path)
  a = ap.parse_args()
  proof = cv2.imread(str(a.proof.resolve()))
  if proof is None: raise SystemExit("proof unreadable")
  a.out_dir.mkdir(parents=True, exist_ok=False)
  sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
  from katacr.policy.env.ios_io import WDAClient
  os.environ.update(KATACR_CONTROL="wda", KATACR_ENABLE_LIVE_TAPS="YES")
  os.environ.pop("KATACR_TAP_MODE", None)
  c = WDAClient(timeout=30); tapped = False
  try:
    c.status(); c.session()
    app = c.active_app()
    if app.get("bundleId") != "com.supercell.scroll":
      raise RuntimeError(f"wrong foreground app: {app}")
    before = c.screenshot(); cv2.imwrite(str(a.out_dir / "before.png"), before)
    if before.shape != proof.shape: raise RuntimeError("screen shape changed")
    scores = {
      "menu_button": match(before, proof, (0.84, 0.98, 0.09, 0.20)),
      "battle_screen": match(before, proof, (0.27, 0.72, 0.69, 0.87)),
    }
    if min(scores.values()) < 0.97:
      raise RuntimeError(f"ladder screen mismatch: {scores}")
    w, h = c.size_points(); x, y = .91*(w-1), .145*(h-1)
    t0=time.perf_counter(); c.tap(x,y); tap_ms=(time.perf_counter()-t0)*1000; tapped=True
    time.sleep(1.0)
    after=c.screenshot(); cv2.imwrite(str(a.out_dir / "after.png"), after)
    print(json.dumps({"ok":True,"tapped":True,"scores":scores,"tap_points":[x,y],
                      "tap_ms":tap_ms,"before":str(a.out_dir/"before.png"),
                      "after":str(a.out_dir/"after.png")},indent=2)); return 0
  except BaseException as e:
    print(json.dumps({"ok":False,"tapped":tapped,"error":str(e)},indent=2)); return 2
  finally:
    try: c.delete_session()
    except BaseException: pass


if __name__ == "__main__": raise SystemExit(main())
