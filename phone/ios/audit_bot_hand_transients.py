"""Strict hand misreads on the bot's own recorded games (offline, read-only).

Pairs a read-only MJPEG recording (``record_training_stream.py``) with the live
run that played during it.  Between two of the bot's plays the hand cannot
change (only the bot plays these cards), so within each interval the majority
strict read is the truth.  Frames from the play's source frame until its
confirmation (+0.3 s) are excluded: the live cycle ignores observations while
its play is pending.  Only the period the live run was observing (first
decision tick .. finished_at) is used.

Reports every strict frame that disagrees with its interval's majority (hand
or Next), contiguous run durations at the recording rate (~15-20 fps), and a
live-cadence simulation: sample strict reads every ``--live-interval`` s from
several phases and count single vs. two-consecutive contradictions, i.e. what
the cycle would see with and without the one-frame confirmation.
"""
import argparse
import bisect
import json
import os
import socket
from collections import Counter
from datetime import datetime
from pathlib import Path


def iso(value):
  return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--pair", nargs=2, action="append", metavar=("RECORDING_DIR", "LIVE_RUN_DIR"), required=True)
  p.add_argument("--output-dir", type=Path, required=True)
  p.add_argument("--live-interval", type=float, default=0.45)
  args = p.parse_args()
  args.output_dir.mkdir(parents=True, exist_ok=False)
  os.environ.update(JAX_PLATFORMS="cpu", MPLCONFIGDIR="/private/tmp/katacr-bot-hand-audit-mpl")

  def offline(*a, **kw):
    raise OSError("offline audit forbids device/network connections")
  socket.socket.connect = offline
  socket.create_connection = offline
  import cv2
  import numpy as np
  import training_camp_shadow as shadow
  from recorded_frames import mjpeg_frames
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.classification.predict import CardClassifier
  from katacr.classification.elixir.predict import ElixirClassifier
  from katacr.build_dataset.utils.split_part import process_part
  card = CardClassifier(shadow.DEFAULT_CHECKPOINT_ROOT / "CardClassification-checkpoints")
  cost = ElixirClassifier(shadow.DEFAULT_CHECKPOINT_ROOT / "ElixirClassification-checkpoints")
  corrector = shadow.KnownDeckCardCorrector(card, cost)

  report = {"schema": "katacr.bot_hand_transient_audit/v1", "phone_used": False, "pairs": []}
  total = Counter()
  all_runs = []
  for recording, live in args.pair:
    live = Path(live)
    events = [json.loads(l) for l in (live / "events.jsonl").open()]
    ticks = [e for e in events if e.get("event") == "decision_tick" and e.get("captured_at")]
    summary = json.loads((live / "summary.json").read_text())
    t0 = iso(ticks[0]["captured_at"])
    t1 = iso(summary["finished_at"]) if summary.get("finished_at") else iso(ticks[-1]["captured_at"])
    windows = []
    for path in sorted(live.glob("action_*/result.json")):
      r = json.loads(path.read_text())
      start = iso(r["model_source_frame"]["captured_at"])
      span = ((r.get("source_frame_to_place_ms") or 0) + (r.get("verification_ms") or 0)) / 1000.0
      windows.append((start - .1, start + span + .3))
    # an action folder without result.json = stopped during verification
    for path in sorted(live.glob("action_*")):
      if not (path / "result.json").exists():
        windows.append((iso(ticks[-1]["captured_at"]) - .1, t1 + 1))
    windows.sort()
    rows = []
    for pts, image in mjpeg_frames([recording], fps=1000.0, start=t0, end=t1):
      if any(a <= pts <= b for a, b in windows):
        continue
      interval = sum(1 for a, _ in windows if a <= pts)
      cards = corrector.process_part3(process_part(image, 3), pil=False)
      d = corrector.last_diagnostics
      strict = bool(d.get("accepted") and d.get("reason") == "accepted")
      rows.append({"pts": pts, "interval": interval, "strict": strict,
                   "cards": list(cards) if strict else None,
                   "hand_costs": d.get("hand_costs"), "cost_conf": d.get("hand_cost_confidence")})
    truth = {}
    for k in {r["interval"] for r in rows}:
      reads = Counter(tuple(r["cards"]) for r in rows if r["interval"] == k and r["strict"])
      if reads:
        best, n = reads.most_common(1)[0]
        truth[k] = {"cards": list(best), "support": n, "strict_reads": sum(reads.values())}
    for r in rows:
      t = truth.get(r["interval"])
      r["wrong"] = bool(r["strict"] and t and r["cards"] != t["cards"])
      r["hand_wrong"] = bool(r["strict"] and t and r["cards"][1:] != t["cards"][1:])
    saved = 0
    runs, cur, last = [], None, None
    for r in rows:
      if last is not None and (r["pts"] - last > .3 or r["interval"] != cur_interval):
        if cur:
          runs.append(cur); cur = None
      last, cur_interval = r["pts"], r["interval"]
      if not r["strict"]:
        continue
      if r["wrong"]:
        if cur is None:
          cur = {"start": r["pts"], "end": r["pts"], "frames": 0, "cards": r["cards"],
                 "truth": truth[r["interval"]]["cards"], "hand_costs": r["hand_costs"], "cost_conf": r["cost_conf"]}
          if saved < 10:
            for pts2, img in mjpeg_frames([recording], fps=1000.0, start=r["pts"] - .01, end=r["pts"] + .01):
              cv2.imwrite(str(args.output_dir / f"{Path(recording).name}_{r['pts']:.2f}.png"), img); saved += 1
              break
        cur["end"] = r["pts"]; cur["frames"] += 1
      elif cur:
        runs.append(cur); cur = None
    if cur:
      runs.append(cur)
    # live cadence
    pts_list = [r["pts"] for r in rows]
    sim = Counter()
    for phase in np.linspace(0, args.live_interval, 9, endpoint=False):
      t, prev = (rows[0]["pts"] if rows else 0) + phase, None
      while rows and t <= rows[-1]["pts"]:
        i = bisect.bisect_left(pts_list, t)
        if i >= len(rows):
          break
        r = rows[i]
        if r["pts"] - t > .3 or (prev is not None and prev[1] != r["interval"]):
          prev = None                       # excluded/pending window: sequence restarts
        if r["strict"] and r["pts"] - t <= .3:
          sim["samples"] += 1
          if r["wrong"]:
            sim["contradictions"] += 1
            if prev is not None and prev[0]:
              sim["two_consecutive_contradictions"] += 1
          prev = (r["wrong"], r["interval"])
        t += args.live_interval
    pair = {"recording": str(recording), "live_run": str(live), "observed_s": round(t1 - t0, 1),
            "excluded_windows": len(windows), "frames": len(rows), "strict_frames": sum(r["strict"] for r in rows),
            "strict_wrong_frames": sum(r["wrong"] for r in rows), "strict_hand_wrong_frames": sum(r["hand_wrong"] for r in rows),
            "interval_truth": truth, "wrong_runs": [{**x, "duration_s": round(x["end"] - x["start"], 3)} for x in runs],
            "live_cadence_simulation": dict(sim)}
    report["pairs"].append(pair)
    all_runs += pair["wrong_runs"]
    for key in ("frames", "strict_frames", "strict_wrong_frames", "strict_hand_wrong_frames"):
      total[key] += pair[key]
    for key, value in sim.items():
      total["sim_" + key] += value
    print(json.dumps({k: v for k, v in pair.items() if k not in ("interval_truth",)}, default=str)[:3000], flush=True)
  report["total"] = dict(total)
  report["run_durations_s"] = sorted(x["duration_s"] for x in all_runs)
  report["live_interval_s"] = args.live_interval
  (args.output_dir / "summary.json").write_text(json.dumps(report, indent=1, default=str))
  print(json.dumps({"total": report["total"], "run_durations_s": report["run_durations_s"]}))


if __name__ == "__main__":
  main()
