"""How long do strict hand misreads last?  (offline, read-only, no phone)

Live run 2026-11-07 r3c stopped on one frame: the cost badges of Fireball and
Musketeer were mid "just became affordable" animation, Musketeer's 4 read as 1
(0.857) and the strict corrector forced Skeletons, contradicting the verified
deck cycle.  This audit measures, on a recorded game with the same deck and an
independent hand truth, how often a strict accepted five-card read disagrees
with the true hand and how long each disagreement lasts.

Truth: the replay-driven hand of a ``build_replay_dataset.py`` episode (cycle
simulation from RoyaleAPI plays, ``cards_source == "cycle_sim"``).  Frames from
2.0 s before to 1.5 s after a team play are excluded (held/raised card and slot
refill animations of the human player; the live runner never observes its own
pending play).  Every MJPEG frame (~20 fps) is classified, so run durations
are measured, then the live cadence is simulated by sampling every
``--live-interval`` seconds at all phases.
"""
import argparse
import io
import json
import lzma
import os
import socket
from pathlib import Path


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--recording", type=Path, action="append", required=True)
  p.add_argument("--episode", type=Path, required=True)
  p.add_argument("--sar-steps", type=Path, required=True,
                 help="steps.pkl the episode was built from; defines the policy card-index vocabulary")
  p.add_argument("--output-dir", type=Path, required=True)
  p.add_argument("--live-interval", type=float, default=0.45)
  args = p.parse_args()
  args.output_dir.mkdir(parents=True, exist_ok=False)
  os.environ.update(JAX_PLATFORMS="cpu", MPLCONFIGDIR="/private/tmp/katacr-badge-audit-mpl")

  def offline(*a, **kw):
    raise OSError("offline audit forbids device/network connections")
  socket.socket.connect = offline
  socket.create_connection = offline
  import bisect
  import cv2
  import numpy as np
  import training_camp_shadow as shadow
  from recorded_frames import mjpeg_frames
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  import pickle
  from katacr.classification.predict import CardClassifier
  from katacr.classification.elixir.predict import ElixirClassifier
  from katacr.build_dataset.utils.split_part import process_part

  idx2card = {}
  for step in pickle.loads(args.sar_steps.read_bytes()):
    if step.get("ready") and step.get("cards"):
      for name, index in zip(step["cards"], step["state"]["cards"]):
        idx2card.setdefault(int(index), name)
  ep = np.load(io.BytesIO(lzma.open(args.episode).read()), allow_pickle=True).item()
  flags, states, actions = ep["frame_flags"], ep["state"], ep["action"]
  walls = [f["wall"] for f in flags]
  play_walls = [flags[i]["wall"] + .2 for i, a in enumerate(actions) if a["card_id"]]
  card = CardClassifier(shadow.DEFAULT_CHECKPOINT_ROOT / "CardClassification-checkpoints")
  cost = ElixirClassifier(shadow.DEFAULT_CHECKPOINT_ROOT / "ElixirClassification-checkpoints")
  corrector = shadow.KnownDeckCardCorrector(card, cost)

  def truth_at(t):
    i = bisect.bisect_left(walls, t)
    best = min((j for j in (i - 1, i) if 0 <= j < len(walls)), key=lambda j: abs(walls[j] - t), default=None)
    if best is None or abs(walls[best] - t) > .15 or flags[best]["cards_source"] != "cycle_sim":
      return None
    if any(-2.0 <= t - w <= 1.5 for w in play_walls):
      return None
    return [shadow.normalize_policy_card_name(idx2card[int(c)]) for c in states[best]["cards"]]


  rows = []
  for pts, image in mjpeg_frames(args.recording, fps=1000.0, start=walls[0], end=walls[-1]):
    truth = truth_at(pts)
    if truth is None:
      continue
    cards = corrector.process_part3(process_part(image, 3), pil=False)
    d = corrector.last_diagnostics
    strict = bool(d.get("accepted") and d.get("reason") == "accepted")
    row = {"pts": pts, "strict": strict, "truth": truth}
    if strict:
      row.update(cards=list(cards), hand_wrong=list(cards[1:]) != truth[1:], next_wrong=cards[0] != truth[0],
                 hand_costs=d.get("hand_costs"), cost_conf=d.get("hand_cost_confidence"))
      if row["hand_wrong"] and sum(r.get("hand_wrong", False) for r in rows) < 12:
        cv2.imwrite(str(args.output_dir / f"hand_wrong_{pts:.2f}.png"), image)
    rows.append(row)
  with (args.output_dir / "frames.jsonl").open("x") as out:
    for r in rows:
      out.write(json.dumps(r) + "\n")

  # contiguous runs of strict hand contradictions (non-strict frames between
  # them do not end a run, a strict correct frame does; >0.3 s gaps do)
  runs, cur, last_pts = [], None, None
  for r in rows:
    gap = last_pts is not None and r["pts"] - last_pts > .3
    last_pts = r["pts"]
    if gap and cur:
      runs.append(cur); cur = None
    if not r["strict"]:
      continue
    if r["hand_wrong"]:
      cur = cur or {"start": r["pts"], "end": r["pts"], "frames": 0, "examples": []}
      cur["end"] = r["pts"]; cur["frames"] += 1
      if len(cur["examples"]) < 2:
        cur["examples"].append({"cards": r["cards"], "truth": r["truth"], "hand_costs": r["hand_costs"]})
    elif cur:
      runs.append(cur); cur = None
  if cur:
    runs.append(cur)

  # live cadence simulation: strict frames sampled every interval from every phase
  strict_rows = [r for r in rows if r["strict"]]
  pts_list = [r["pts"] for r in rows]
  phases = np.linspace(0, args.live_interval, 9, endpoint=False)
  sim = {"single_contradictions": 0, "double_consecutive_contradictions": 0, "samples": 0}
  for phase in phases:
    t, prev_wrong = (rows[0]["pts"] if rows else 0) + phase, None
    end = rows[-1]["pts"] if rows else 0
    while t <= end:
      i = bisect.bisect_left(pts_list, t)
      if i >= len(rows):
        break
      r = rows[i]
      if r["pts"] - t > .3:          # inside an excluded window: sequence restarts
        prev_wrong = None
      elif r["strict"]:
        sim["samples"] += 1
        if r["hand_wrong"]:
          sim["single_contradictions"] += 1
          if prev_wrong:
            sim["double_consecutive_contradictions"] += 1
        prev_wrong = r["hand_wrong"]
      t += args.live_interval
  summary = {
    "schema": "katacr.cost_badge_transient_audit/v1", "phone_used": False,
    "episode": args.episode.name, "frames_with_truth": len(rows), "strict_frames": len(strict_rows),
    "strict_hand_wrong_frames": sum(r["hand_wrong"] for r in strict_rows),
    "strict_next_wrong_frames": sum(r["next_wrong"] for r in strict_rows),
    "hand_wrong_runs": len(runs),
    "hand_wrong_run_durations_s": [round(r["end"] - r["start"], 3) for r in runs],
    "hand_wrong_run_frames": [r["frames"] for r in runs],
    "runs": runs,
    "live_cadence_simulation": {"interval_s": args.live_interval, "phases": len(phases), **sim},
    "limitations": [
      "Human Showdown game with the same deck (level 11), not Training Camp; truth is the replay-driven cycle.",
      "Frames near the human's own plays are excluded; the live runner ignores observations while its play is pending.",
    ],
  }
  (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
  print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=1))


if __name__ == "__main__":
  main()
