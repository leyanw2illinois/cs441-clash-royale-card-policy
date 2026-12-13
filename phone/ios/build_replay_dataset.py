"""Recorded games + RoyaleAPI replay plays -> author-format training episodes.

Offline only.  Inputs: per-5fps perception steps from ``extract_demo_sar.py``
(states, OCR timer, hand when readable) and the RoyaleAPI replay export with
both players' exact plays (card, tick, cell in BBD's perspective).

Per battle:
* battle segment = contiguous frames with a battle timer; matched to the
  replay whose end time (battle_time) is closest after the segment;
* clock: wall = offset + game_seconds, offset = median(wall - timer - 0.5)
  over timer-readable frames (the timer shows whole elapsed seconds);
* team play -> action on the last frame at or before its wall time, in the
  author's format {"card_id": slot 1..4, "xy": (x, y)}; other frames are no-op;
* hand: anchored on the first stable readable hand, then advanced through the
  8-card cycle with the replay's exact play sequence; every stable readable
  hand is compared with the simulation (agreement reported) and wins on
  disagreement; frames whose hand is still unknown are reported and
  ``cards`` left as perceived (zeros) -- nothing is guessed;
* opponent plays are kept per frame for card counting.
Reward is 0 (no tower-HP OCR); the final crowns are stored as metadata.
"""
import argparse
import io
import json
import lzma
import pickle
from datetime import datetime
from pathlib import Path

POLICY_NAME = {"ice-spirit-ev1": "ice-spirit", "skeletons-ev1": "skeletons"}


def base_card(name):
  name = POLICY_NAME.get(name, name)
  for suffix in ("-ev1", "-hero"):
    if name.endswith(suffix):
      name = name[: -len(suffix)]
  return name


def battle_spans(steps):
  """Timer-readable frames grouped into battles: a new battle starts when the
  elapsed timer resets (drops > 30 s) or > 120 s pass between readings.
  Readings outside 0..300 s are OCR errors and ignored here."""
  timed = [s for s in steps if s.get("time") is not None and 0 <= s["time"] <= 300]
  spans, cur = [], []
  for s in timed:
    if cur and (s["time"] < cur[-1]["time"] - 30 or s["wall"] - cur[-1]["wall"] > 120):
      spans.append(cur); cur = []
    cur.append(s)
  if cur:
    spans.append(cur)
  return [c for c in spans if len(c) >= 50]


def clock_fit(span):
  """offset = median(wall - timer - 0.5); readings > 3 s off are outliers."""
  def median(values):
    values = sorted(values); return values[len(values) // 2]
  offset = median([s["wall"] - s["time"] - .5 for s in span])
  inliers = [s for s in span if abs(s["wall"] - s["time"] - .5 - offset) <= 3]
  offset = median([s["wall"] - s["time"] - .5 for s in inliers])
  resid = sorted(abs(s["wall"] - s["time"] - .5 - offset) for s in inliers)
  return offset, inliers, resid


class HandSim:
  def __init__(self, deck):
    self.deck = list(deck)
    self.next = None
    self.hand = None
    self.queue = []          # known order after `next` (front first)
    self.unknown = set()     # waiting cards whose order is not yet known

  def known(self):
    return self.hand is not None and self.next is not None and None not in self.hand

  def cards(self):
    return [self.next, *self.hand]

  def sync(self, cards):
    self.next, self.hand = cards[0], list(cards[1:])
    rest = [c for c in self.deck if c not in cards]
    keep = [c for c in self.queue if c in rest]
    self.queue = keep
    self.unknown = set(rest) - set(keep)

  def play(self, card):
    if self.hand is None or card not in self.hand:
      return None
    slot = self.hand.index(card)
    self.hand[slot] = self.next
    if self.queue and not self.unknown:
      self.next = self.queue.pop(0)
    elif len(self.unknown) == 1 and not self.queue:
      self.next = self.unknown.pop()
    else:
      self.next = None       # order not yet known; next stable read fills it
    self.queue.append(card)
    return slot + 1


def build(steps, battle, name2idx, wall_offset_fn):
  deck = [base_card(c) for c in battle["team_deck"] if c != "tower-princess"]
  offset = wall_offset_fn
  plays = sorted(battle["events"], key=lambda e: e["t_tick"])
  # The replay time is when the game registered the deploy; bind each play to
  # the frame 0.2 s earlier so the state never already shows the new unit.
  wall_of = lambda e: offset + e["t_sec"] - 0.2
  team = [e for e in plays if e["side"] == "team" and e["card"]]
  opp = [e for e in plays if e["side"] == "opponent"]
  sim = HandSim(deck)
  states, actions, flags, opp_by_step = [], [], [], {}
  agree = disagree = plays_bound = plays_unbound = 0
  disagreements = []
  conflict_run, conflict_hand, resyncs, lag = 0, None, 0, 0.2
  ti = oi = 0
  stable_prev = None
  for idx, s in enumerate(steps):
    # 1) plays that happened before this frame were applied on the previous
    #    frame's action already; apply their effect to the hand now.
    # 2) readable hand: stable when equal to the previous readable read.
    perceived = s.get("cards") if s.get("ready") else None
    if perceived and len(set(perceived)) == 5 and perceived == stable_prev:
      if not sim.known():
        sim.sync(list(perceived))           # anchor / re-anchor
        conflict_run, conflict_hand = 0, None
      elif sim.cards() == list(perceived):
        agree += 1
        conflict_run, conflict_hand = 0, None
      else:
        # A held/raised card (verified 2026-11-07: a held hog read as skeletons)
        # or look-alike evolution frames misread for seconds; only a
        # disagreement that persists >= 25 frames (5 s)
        # overrides the replay-driven cycle.
        disagree += 1
        if len(disagreements) < 12:
          disagreements.append({"time": s.get("time"), "sim": sim.cards(), "perceived": list(perceived)})
        conflict_run = conflict_run + 1 if conflict_hand == list(perceived) else 1
        conflict_hand = list(perceived)
        if conflict_run >= 25:
          sim.sync(list(perceived)); resyncs += 1
          conflict_run, conflict_hand = 0, None
    stable_prev = perceived if perceived and len(set(perceived)) == 5 else stable_prev
    # actions between this frame and the next
    next_wall = steps[idx + 1]["wall"] if idx + 1 < len(steps) else float("inf")
    act = {"card_id": 0, "xy": None}
    pre_cards = sim.cards() if sim.known() else None
    while ti < len(team) and wall_of(team[ti]) < next_wall:
      e = team[ti]; ti += 1
      if wall_of(e) < s["wall"] - 1.0 or wall_of(e) > s["wall"] + 0.6:
        plays_unbound += 1          # before the segment, or inside a recording gap
        if sim.hand is not None:
          sim.play(base_card(e["card"]))
        continue
      slot = sim.play(base_card(e["card"])) if sim.hand is not None else None
      if slot is None and sim.hand is not None:
        sim.hand = None                     # cycle broken: wait for a stable read
      if slot is None or e.get("cell_x") is None or act["card_id"]:
        plays_unbound += 1
        continue
      act = {"card_id": slot, "xy": (int(e["cell_x"]), int(e["cell_y"]))}
      plays_bound += 1
    while oi < len(opp) and wall_of(opp[oi]) < next_wall:
      e = opp[oi]; oi += 1
      opp_by_step.setdefault(idx, []).append(
        {"card": e["card"], "is_ability": e["is_ability"], "xy": None if e.get("cell_x") is None else (e["cell_x"], e["cell_y"]),
         "t_sec": e["t_sec"]})
    state = dict(s["state"])
    cards_known = pre_cards is not None
    if cards_known:
      state["cards"] = [name2idx.get(c, 0) for c in pre_cards]
    states.append(state)
    actions.append(act)
    flags.append({"cards_source": "cycle_sim" if cards_known else ("perceived" if s.get("ready") else "unknown"),
                  "wall": s["wall"], "time": s.get("time")})
  return {"state": states, "action": actions, "reward": [0.0] * len(states),
          "opponent_plays_by_step": opp_by_step, "frame_flags": flags,
          "quality": {"frames": len(states), "cards_known_frames": sum(f["cards_source"] == "cycle_sim" for f in flags),
                      "stable_reads_agree": agree, "stable_reads_disagree": disagree, "resyncs": resyncs,
                      "team_plays": len(team), "team_plays_bound": plays_bound, "team_plays_unbound": plays_unbound,
                      "opponent_plays": len(opp), "disagreement_examples": disagreements}}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--sar-dir", type=Path, required=True)
  parser.add_argument("--replays", type=Path, required=True)
  parser.add_argument("--recording-start", default=None,
                      help="ISO time of video start (creation_time); omit when pts are already wall clock")
  parser.add_argument("--output-dir", type=Path, required=True)
  args = parser.parse_args()
  args.output_dir.mkdir(parents=True, exist_ok=True)
  steps = pickle.loads((args.sar_dir / "steps.pkl").read_bytes())
  steps.sort(key=lambda s: s["index"])
  start = datetime.fromisoformat(args.recording_start.replace("Z", "+00:00")).timestamp() if args.recording_start else 0.0
  for s in steps:
    s["wall"] = start + s["pts"]
  name2idx = {}
  for s in steps:
    if s.get("ready") and s.get("cards"):
      for name, idx in zip(s["cards"], s["state"]["cards"]):
        name2idx.setdefault(name, int(idx))
  replays = json.loads(args.replays.read_text())["battles"]
  id_map = {s["index"]: id(s) for s in steps}
  report = []
  for battle in replays:
    # Window from the replay itself: the battle ends at battle_time (~match
    # end) and lasts at least until its last play; readings outside belong to
    # menus or neighbouring games.
    duration = max(e["t_sec"] for e in battle["events"]) + 3.0
    lo, hi = battle["battle_time_unix"] - duration - 40, battle["battle_time_unix"] + 10
    span = [s for s in steps if lo <= s["wall"] <= hi and s.get("time") is not None and 0 <= s["time"] <= 300]
    if len(span) < 50:
      continue                                  # battle not in this recording
    offset, inliers, resid = clock_fit(span)
    if len(inliers) < 50:
      report.append({"battle_tag": battle["battle_tag"], "matched": "clock_fit_failed", "inliers": len(inliers)})
      continue
    w0, w1 = offset - 0.5, offset + duration
    inlier_ids = {id(s) for s in inliers}
    seg = []
    for s in steps:
      if not w0 <= s["wall"] <= w1:
        continue
      s = dict(s)
      if id_map.get(s["index"]) not in inlier_ids:
        s["time"] = int(max(0, round(s["wall"] - offset - .5)))
        s["state"] = {**s["state"], "time": s["time"]}
        s["time_source"] = "clock"
      seg.append(s)
    timed = inliers
    episode = build(seg, battle, name2idx, offset)
    episode["quality"]["time_from_clock_frames"] = sum(x.get("time_source") == "clock" for x in seg)
    episode["meta"] = {"battle_tag": battle["battle_tag"], "opponent": battle["opponent_name"],
                       "team_crowns": battle["team_crowns"], "opponent_crowns": battle["opponent_crowns"],
                       "winner": battle["winner"], "team_deck": battle["team_deck"], "opponent_deck": battle["opponent_deck"],
                       "clock_offset_wall_minus_game": offset,
                       "timer_residual_p90_s": resid[int(.9 * (len(resid) - 1))], "source_sar": str(args.sar_dir)}
    buf = io.BytesIO()
    import numpy as np
    np.save(buf, np.array(episode, dtype=object), allow_pickle=True)
    out = args.output_dir / f"{battle['battle_tag']}_{battle['opponent_name']}.npy.xz"
    out.write_bytes(lzma.compress(buf.getvalue()))
    report.append({"battle_tag": battle["battle_tag"], "opponent": battle["opponent_name"], "file": out.name,
                   **episode["quality"], "timer_residual_p90_s": episode["meta"]["timer_residual_p90_s"],
                   "game_time": [timed[0]["time"], timed[-1]["time"]]})
  (args.output_dir / f"report_{args.sar_dir.name}.json").write_text(json.dumps(report, indent=1, default=str))
  for r in report:
    print(json.dumps(r, default=str))


if __name__ == "__main__":
  main()
