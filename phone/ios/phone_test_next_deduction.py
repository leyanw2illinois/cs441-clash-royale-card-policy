"""Short Training Camp phone test of --next-card-deduction (user-authorised 2026-11-09).

Runs the overnight driver unchanged (Training Camp only, fails closed, WDA
restarts, recording, two-check result tapper) with a single arm:
the overnight "safe" flags + --next-card-deduction.
"""
from __future__ import annotations

import sys
from pathlib import Path

IOS = Path(__file__).resolve().parent
sys.path.insert(0, str(IOS))

import overnight_training_camp as drv  # noqa: E402

drv.ARMS.clear()
drv.ARMS["nextded"] = drv.SAFE + ["--next-card-deduction"]

DEFAULTS = [
  "--out", "/Users/leyanwang/tools/KataCR-phone-data/next_deduction_20261109",
  "--recordings", "/Volumes/TOSHIBA EXT/KataCR-next-deduction-20261109/rec",
  "--recordings-fallback", "/Users/leyanwang/tools/KataCR-phone-data/next_deduction_20261109/rec",
  "--ledger", str(IOS / "test_out/next_deduction_phone_20261109/ledger.jsonl"),
  "--prefix", "20261109nd",
  "--max-games", "3",
  "--max-consecutive-failures", "2",
  "--end", "2026-11-09 23:59",
  "--pause-s", "30",
]

if __name__ == "__main__":
  raise SystemExit(drv.main(DEFAULTS + sys.argv[1:]))
