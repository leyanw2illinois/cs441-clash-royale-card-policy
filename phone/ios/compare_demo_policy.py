"""Compare the original policy with a human demonstration (offline only).

Input: ``extract_demo_sar.py`` output (per-5fps-step perception states).
1. Human plays are derived from exact hand rotation between consecutive ready
   frames (slot k now holds the previous Next; other slots unchanged; Next
   changed).  The cell is the first newly appearing own unit of that card's
   class within the following ~2 s; plays whose cell cannot be found keep the
   card/time but are reported as position-unknown.  Nothing is guessed.
2. The policy history is rebuilt at several cadences (every k-th 5 fps step,
   ready frames only, like the live loop), with the human's plays as the
   previous actions (teacher forcing).  At the last policy decision before each
   human play we record: would it play now (delay <= 2 / <= 8), same card,
   cell distance.  In quiet periods we record how often it would play anyway.
No phone, WDA or network.  RTG/initial settings as the live runner (RTG 3).
"""
import argparse
import json
import os
import pickle
import socket
import sys
from pathlib import Path

IOS = Path(__file__).resolve().parent
CARD_UNITS = {
  "skeletons": {"skeleton", "skeleton-evolution"},
  "ice-spirit": {"ice-spirit", "ice-spirit-evolution"},
  "ice-golem": {"ice-golem"}, "hog-rider": {"hog-rider"}, "musketeer": {"musketeer"},
  "cannon": {"cannon"}, "fireball": {"fireball"}, "the-log": {"the-log"},
}


def stable_hands(steps):
  """Segments where two or more consecutive ready reads give the same hand."""
  ready = [s for s in steps if s["ready"] and s.get("cards") and len(set(s["cards"])) == 5]
  segments, run = [], []
  for step in ready:
    if run and step["cards"] == run[-1]["cards"]:
      run.append(step)
    else:
      if len(run) >= 2:
        segments.append(run)
      run = [step]
  if len(run) >= 2:
    segments.append(run)
  return [{"cards": seg[0]["cards"], "first": seg[0], "last": seg[-1]} for seg in segments]


def explain_rotation(pre, post):
  """Return played slots in order, or None if no unique deck-cycle explanation."""
  changed = [k for k in range(1, 5) if post[k] != pre[k]]
  if post[0] == pre[0] or not 1 <= len(changed) <= 2:
    return None
  if len(changed) == 1:
    return changed if post[changed[0]] == pre[0] else None
  first = [k for k in changed if post[k] == pre[0]]
  if len(first) != 1:
    return None
  second = [k for k in changed if k != first[0]][0]
  # the intermediate Next (post[second]) must not already be in the hand
  if post[second] in [pre[k] for k in range(1, 5) if k != first[0]] or post[second] == pre[0]:
    return None
  return [first[0], second]


def derive_plays(steps, idx2unit):
  plays = []
  segments = stable_hands(steps)
  for before, after in zip(segments, segments[1:]):
    pre, post = before["cards"], after["cards"]
    if pre == post:
      continue
    order = explain_rotation(pre, post)
    window = {"last_before_index": before["last"]["index"], "first_after_index": after["first"]["index"],
              "pts_window": [before["last"]["pts"], after["first"]["pts"]], "time": after["first"]["time"],
              "pre_cards": pre, "post_cards": post}
    if order is None:
      plays.append({"ambiguous": True, **window})
      continue
    for rank, slot in enumerate(order):
      plays.append({"slot": slot, "card": pre[slot], "order_in_window": rank,
                    "plays_in_window": len(order), **window})
  by_index = {s["index"]: s for s in steps}

  def own_units(step, names):
    return [u for u in step["state"]["unit_infos"]
            if idx2unit.get(u.get("cls")) in names and u.get("xy") is not None
            and (u.get("bel") in (0, None) or idx2unit.get(u.get("cls")) in ("fireball", "the-log"))]

  for play in plays:
    if play.get("ambiguous"):
      continue
    names = CARD_UNITS.get(play["card"], {play["card"]})
    base = by_index.get(play["last_before_index"])
    before_count = len(own_units(base, names)) if base else 0
    play["xy"] = None
    for index in range(play["last_before_index"] + 1, play["first_after_index"] + 11):
      step = by_index.get(index)
      if step is None:
        continue
      units = own_units(step, names)
      if len(units) > before_count:
        # the new unit: farthest from any unit present before (by name)
        prior = own_units(base, names) if base else []
        def novelty(u):
          return min((abs(u["xy"][0] - p["xy"][0]) + abs(u["xy"][1] - p["xy"][1]) for p in prior), default=99)
        unit = max(units, key=novelty)
        x, y = unit["xy"]
        play["xy"] = [int(min(max(round(x - .5), 0), 17)), int(min(max(round(y - .5), 0), 31))]
        play["xy_source"] = {"index": index, "unit_xy": [float(x), float(y)],
                             "unit": idx2unit.get(unit.get("cls"))}
        break
  return plays


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--sar-dir", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--plays", type=Path, default=None,
                      help="label_demo_plays.py output; preferred over hand-rotation plays")
  parser.add_argument("--carry-hand", action="store_true",
                      help="unreadable-hand frames reuse the last confirmed hand if no play "
                           "label appeared since (like the live verified deck cycle); else skipped")
  args = parser.parse_args()
  if args.output.exists():
    raise FileExistsError("fresh output required")
  os.environ.update(JAX_PLATFORMS="cpu", KATACR_CONTROL="none", KATACR_TAP_MODE="dry")

  def no_network(*_a, **_k):
    raise OSError("offline comparison forbids network/device access")
  socket.socket.connect = no_network
  socket.create_connection = no_network
  sys.dont_write_bytecode = True
  sys.path.insert(0, str(IOS))
  import numpy as np
  import training_camp_shadow as shadow
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.constants.label_list import idx2unit

  steps = pickle.loads((args.sar_dir / "steps.pkl").read_bytes())
  steps.sort(key=lambda s: s["index"])
  if args.plays is not None:
    plays = []
    for label in json.loads(args.plays.read_text())["plays"]:
      if label.get("slot") is None:
        plays.append({"ambiguous": True, "reason": "label_card_not_in_stable_hand", **label})
        continue
      # The label appears ~0.2-0.5 s after the deploy; the last decision
      # counted as "before the play" is >= 0.4 s before the first label.
      plays.append({"slot": label["slot"], "card": label["card"], "xy": label["xy"],
                    "time": label["time"], "last_before_index": label["index"] - 2,
                    "first_after_index": label["index"], "label_pts": label["first_label_pts"]})
    play_source = "deploy_labels"
  else:
    plays = derive_plays(steps, idx2unit)
    play_source = "hand_rotation"
  usable = [p for p in plays if not p.get("ambiguous")]
  # previous-action stream: a play becomes the previous action of the first
  # observed state after it (only with a known cell, else it stays unknown).
  policy = shadow.PolicyRuntime(
    Path("/Users/leyanwang/tools/KataCR-mac-checkpoints") / shadow.DEFAULT_POLICY_RELATIVE, 3, 3.0)
  results = {}
  for stride in (1, 2, 3, 5):
    policy.reset_episode()
    decisions = []
    pending = sorted(usable, key=lambda p: p["first_after_index"])
    cursor = 0
    play_indices = sorted(p["first_after_index"] for p in usable)
    observed, last_ready = [], None
    for step in steps:
      if step["ready"] and step["time"] is not None:
        last_ready = step
        if step["index"] % stride == 0:
          observed.append(step)
        continue
      if (not args.carry_hand or last_ready is None or step["time"] is None or
          step["index"] % stride or step["state"].get("elixir") is None or
          any(last_ready["index"] < i <= step["index"] for i in play_indices)):
        continue
      carried = dict(step)
      carried["state"] = {**step["state"], "cards": list(last_ready["state"]["cards"])}
      carried["cards"] = last_ready["cards"]
      carried["carried_hand"] = True
      observed.append(carried)
    for step in observed:
      action = {"card_id": 0, "xy": None}
      while cursor < len(pending) and pending[cursor]["first_after_index"] <= step["index"]:
        play = pending[cursor]
        cursor += 1
        if play.get("xy") is not None:
          action = {"card_id": play["slot"], "xy": play["xy"]}
      try:
        policy.add_observation(step["state"], action, 0.0)
      except ValueError as error:
        decisions.append({"index": step["index"], "error": str(error)})
        continue
      if policy.history_steps < 2:
        continue
      s = policy.suggest()
      decisions.append({"index": step["index"], "pts": step["pts"], "time": step["time"],
                        "cards": step["cards"], "elixir": step.get("elixir"),
                        "slot": int(s["slot"]), "card": step["cards"][int(s["slot"])],
                        "x": int(s["x"]), "y": int(s["y"]), "delay": int(s["delay"]),
                        "p_within_2": s["delay_statistics"]["probability_within_2_steps"]})
    good = [d for d in decisions if "error" not in d]
    per_play = []
    for play in usable:
      prior = [d for d in good if d["index"] <= play["last_before_index"]]
      if not prior:
        continue
      d = prior[-1]
      lag = (play["last_before_index"] - d["index"]) / 5.0
      row = {"time": play["time"], "human_card": play["card"], "human_xy": play.get("xy"),
             "model_card": d["card"], "model_xy": [d["x"], d["y"]], "model_delay": d["delay"],
             "decision_lag_s": lag, "same_card": d["card"] == play["card"],
             "play_now_b2": d["delay"] <= 2, "play_now_b8": d["delay"] <= 8}
      if play.get("xy") is not None and d["card"] == play["card"]:
        row["cell_l1"] = abs(d["x"] - play["xy"][0]) + abs(d["y"] - play["xy"][1])
      per_play.append(row)
    play_steps = [i for p in usable for i in range(p["last_before_index"] - 10, p["first_after_index"] + 10)]
    quiet = [d for d in good if d["index"] not in set(play_steps)]
    n = max(len(per_play), 1)
    results[str(stride)] = {
      "hz": 5.0 / stride, "decisions": len(good), "errors": len(decisions) - len(good),
      "plays_compared": len(per_play),
      "would_play_now_b2": sum(r["play_now_b2"] for r in per_play) / n,
      "would_play_now_b8": sum(r["play_now_b8"] for r in per_play) / n,
      "same_card": sum(r["same_card"] for r in per_play) / n,
      "same_card_and_play_b8": sum(r["same_card"] and r["play_now_b8"] for r in per_play) / n,
      "cell_l1_when_same_card": (float(np.mean([r["cell_l1"] for r in per_play if "cell_l1" in r]))
                                 if any("cell_l1" in r for r in per_play) else None),
      "quiet_decisions": len(quiet),
      "quiet_play_b2": sum(d["delay"] <= 2 for d in quiet) / max(len(quiet), 1),
      "quiet_play_b8": sum(d["delay"] <= 8 for d in quiet) / max(len(quiet), 1),
      "per_play": per_play,
      "decisions_log": good,
    }
    print(json.dumps({k: v for k, v in results[str(stride)].items() if k != "per_play"}), flush=True)
  report = {"schema": "katacr.demo_policy_comparison/v1", "phone_used": False,
            "sar_dir": str(args.sar_dir), "play_source": play_source, "carry_hand": args.carry_hand,
            "plays_total": len(plays),
            "plays_ambiguous": sum(bool(p.get("ambiguous")) for p in plays),
            "plays_position_unknown": sum(p.get("xy") is None for p in usable),
            "plays": plays, "results": results,
            "notes": ["Teacher-forced human actions; RTG fixed at 3; reward 0 as live.",
                      "Human is not an expert label of 'correct'; agreement means the model would act like this player.",
                      "Opponent is a level-15 Trainer; target scenario is all level-11 cards."]}
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
  main()
