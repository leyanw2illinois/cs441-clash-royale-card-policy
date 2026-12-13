"""Evaluate TimerSchedule settings against recorded OCR ground truth (offline).

For each recording, frames are taken at a live-like spacing; the schedule
either predicts a frame's timer (compared with the OCR truth of that frame) or
"OCRs" it (uses the truth as the real read).  Reports OCR fraction and every
misprediction.  Pure Python; no models, phone or network.
"""
import argparse
import itertools
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from timer_schedule import TimerSchedule  # noqa: E402


def simulate(reads, spacing, **params):
  schedule = TimerSchedule(**params)
  last = -math.inf
  stats = {"frames": 0, "ocr": 0, "predicted": 0, "mispredicted": 0,
           "predicted_on_unreadable": 0, "contradictions": 0, "errors": []}
  for _frame, capture, truth in reads:
    if capture - last < spacing:
      continue
    last = capture
    stats["frames"] += 1
    value = schedule.predict(capture)
    if value is None:
      stats["ocr"] += 1
      if truth is not None:
        schedule.observe(capture, int(truth))
      continue
    stats["predicted"] += 1
    if truth is None:
      stats["predicted_on_unreadable"] += 1
    elif int(truth) != value:
      stats["mispredicted"] += 1
      if len(stats["errors"]) < 5:
        stats["errors"].append({"capture": capture, "truth": truth, "predicted": value})
  stats["contradictions"] = schedule.contradictions
  return stats


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--truth", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  if args.output.exists():
    raise FileExistsError("fresh output required")
  truth = json.loads(args.truth.read_text())["recordings"]
  grid = []
  for spacing, jitter, margin, max_interval in itertools.product(
      (0.3, 0.4, 0.9), (0.05, 0.1, 0.15, 0.2), (0.0, 0.05, 0.1), (1.0, 2.0)):
    total = {"frames": 0, "ocr": 0, "predicted": 0, "mispredicted": 0,
             "predicted_on_unreadable": 0, "contradictions": 0}
    errors = []
    for name, reads in truth.items():
      stats = simulate(reads, spacing, jitter=jitter, margin=margin, max_interval=max_interval)
      for key in total:
        total[key] += stats[key]
      errors += [{"recording": name, **e} for e in stats["errors"]]
    grid.append({"spacing": spacing, "jitter": jitter, "margin": margin, "max_interval": max_interval,
                 **total, "ocr_fraction": total["ocr"] / max(total["frames"], 1), "errors": errors[:5]})
  args.output.write_text(json.dumps({"schema": "katacr.timer_schedule_eval/v1", "grid": grid}, indent=1))
  for row in grid:
    if row["max_interval"] == 2.0:
      print(f"spacing {row['spacing']:.1f} jitter {row['jitter']:.2f} margin {row['margin']:.2f} | "
            f"ocr {row['ocr_fraction']:.2f} mispredicted {row['mispredicted']}/{row['predicted']} "
            f"on_unreadable {row['predicted_on_unreadable']} contradictions {row['contradictions']}")


if __name__ == "__main__":
  main()
