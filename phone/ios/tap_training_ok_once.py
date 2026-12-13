#!/usr/bin/env python3
"""Click the currently verified Training Camp OK button exactly once.

This is intentionally not a general-purpose tap utility.  It compares a fresh
WDA screenshot with a previously reviewed Training Camp confirmation image,
requires Clash Royale to be foreground, and has one fixed target: the blue OK
button.  Any mismatch fails closed before input is sent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2


CLASH_ROYALE = "com.supercell.scroll"
OK_RELATIVE = (879.0 / 1290.0, 1642.0 / 2796.0)
MIN_MATCH = 0.985
RECEIPT_SCHEMA = "katacr.training_camp_modal_tap/v1"


def sha256_file(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as stream:
    for chunk in iter(lambda: stream.read(1 << 20), b""):
      digest.update(chunk)
  return digest.hexdigest()


def write_receipt(path: Path, payload: dict) -> None:
  """Atomically publish the receipt only after all evidence is durable."""
  temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
  temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
  os.replace(temp, path)


def crop_score(current, proof, box):
  x0, x1, y0, y1 = box
  h, w = proof.shape[:2]
  a = cv2.cvtColor(
    proof[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)],
    cv2.COLOR_BGR2GRAY,
  )
  b = cv2.cvtColor(
    current[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)],
    cv2.COLOR_BGR2GRAY,
  )
  return float(cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED)[0, 0])


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--proof", required=True, type=Path)
  parser.add_argument("--out-dir", required=True, type=Path)
  args = parser.parse_args()

  proof = cv2.imread(str(args.proof.resolve()), cv2.IMREAD_COLOR)
  if proof is None:
    raise SystemExit(f"could not read proof image: {args.proof}")

  args.out_dir.mkdir(parents=True, exist_ok=False)
  before_path = args.out_dir / "before.png"
  after_path = args.out_dir / "after.png"
  proof_path = args.out_dir / "proof.png"
  receipt_path = args.out_dir / "receipt.json"
  if not cv2.imwrite(str(proof_path), proof):
    raise SystemExit(f"failed to save immutable proof copy: {proof_path}")

  project_root = Path(__file__).resolve().parents[1]
  sys.path.insert(0, str(project_root))
  from katacr.policy.env.ios_io import WDAClient

  # Explicit, literal opt-in for this one process only.  The program exposes no
  # arbitrary coordinates and sends at most one tap after all checks pass.
  os.environ["KATACR_CONTROL"] = "wda"
  os.environ["KATACR_ENABLE_LIVE_TAPS"] = "YES"
  os.environ.pop("KATACR_TAP_MODE", None)

  client = WDAClient(timeout=30)
  tapped = False
  result = {
    "schema": RECEIPT_SCHEMA,
    "operation": "fixed_training_camp_ok_once",
    "ok": False,
    "tapped": False,
    "created_at": datetime.now(timezone.utc).isoformat(),
    "proof_file": proof_path.name,
    "proof_sha256": sha256_file(proof_path),
  }
  try:
    client.status()
    client.session()
    active_before = client.active_app()
    if active_before.get("bundleId") != CLASH_ROYALE:
      raise RuntimeError(f"Clash Royale is not foreground: {active_before}")

    current = client.screenshot()
    if current.shape != proof.shape:
      raise RuntimeError(
        f"screen shape changed: current={current.shape}, proof={proof.shape}"
      )
    if not cv2.imwrite(str(before_path), current):
      raise RuntimeError(f"failed to save {before_path}")

    scores = {
      "training_text": crop_score(current, proof, (0.10, 0.90, 0.43, 0.56)),
      "ok_button": crop_score(current, proof, (0.54, 0.82, 0.55, 0.64)),
      "modal": crop_score(current, proof, (0.05, 0.95, 0.36, 0.66)),
    }
    if min(scores.values()) < MIN_MATCH:
      raise RuntimeError(f"Training Camp confirmation mismatch: {scores}")

    width, height = client.size_points()
    x = OK_RELATIVE[0] * (width - 1)
    y = OK_RELATIVE[1] * (height - 1)
    started = time.perf_counter()
    client.tap(x, y)
    tap_ms = (time.perf_counter() - started) * 1000.0
    tapped = True

    time.sleep(3.0)
    after = client.screenshot()
    if not cv2.imwrite(str(after_path), after):
      raise RuntimeError(f"failed to save {after_path}")
    active_after = client.active_app()
    if active_after.get("bundleId") != CLASH_ROYALE:
      raise RuntimeError(f"Clash Royale left foreground after tap: {active_after}")

    result.update(
      ok=True,
      tapped=True,
      created_at=datetime.now(timezone.utc).isoformat(),
      match_scores=scores,
      tap_relative=list(OK_RELATIVE),
      tap_points=[round(x, 2), round(y, 2)],
      tap_ms=round(tap_ms, 2),
      active_before=active_before,
      active_after=active_after,
      before_file=before_path.name,
      after_file=after_path.name,
      before_sha256=sha256_file(before_path),
      after_sha256=sha256_file(after_path),
    )
    write_receipt(receipt_path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
  except BaseException as exc:
    result.update(tapped=tapped, error_type=type(exc).__name__, error=str(exc))
    # A failure receipt is useful diagnostically but can never authorize an
    # action because ok/tapped are both required to be literal true.
    write_receipt(receipt_path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 2
  finally:
    try:
      client.delete_session()
    except BaseException:
      pass


if __name__ == "__main__":
  raise SystemExit(main())
