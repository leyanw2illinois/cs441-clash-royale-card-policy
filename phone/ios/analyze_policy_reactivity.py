"""Does the policy react to the opponent?  (offline; no phone, no network)

A  live bot (Training Camp logs): play rate, card choice and lane while enemy
   troops are on our half ("threat") versus not.
B  the user's own games (replay + the same author perception): the same
   numbers for the human.
C  the live policy on the user's game states, run twice per frame: once as
   perceived and once with every enemy troop removed (enemy towers kept).
   If the outputs barely change, the model is not using the opponent.

Threat = an enemy troop (detector class that is a real unit, not a spell or
tower) at y >= THREAT_Y (our side of the river; y grows toward our King
Tower).  Lane = x < 9 (left) or x >= 9 (right).  Associations, not causal
labels: the human also reacts to things the detector misses.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

IOS = Path(__file__).resolve().parent
sys.path.insert(0, str(IOS))

import perception_truth as T  # noqa: E402
import spell_targeting as S  # noqa: E402

THREAT_Y = 16.0
DEFENSIVE = {"musketeer", "cannon", "ice-golem", "skeletons", "ice-spirit", "the-log", "fireball"}
MAX_DELAY = 8          # the live bound used in every Training Camp run


def _maps():
  try:
    from katacr.constants.label_list import idx2unit
  except ModuleNotFoundError:
    sys.path.insert(0, "/Users/leyanwang/tools/KataCR")
    from katacr.constants.label_list import idx2unit
  from katacr.constants.card_list import idx2card
  return idx2unit, idx2card


def threats(units: Sequence[Tuple[str, int, float, float]]) -> List[float]:
  """x of every enemy troop on our side."""
  return [x for name, bel, x, y in units if bel == 1 and S.is_target(name) and y >= THREAT_Y]


def lane(x: float) -> str:
  return "L" if x < 9 else "R"


class Agg:
  """Behaviour while threatened vs not."""

  def __init__(self):
    self.time = Counter()
    self.plays = Counter()
    self.cards = defaultdict(Counter)
    self.same_lane = Counter()
    self.defensive = Counter()
    self.p_play = defaultdict(list)
    self.picks = defaultdict(Counter)

  def tick(self, threat_xs, dt, play=None, p_play=None, pick=None):
    k = "threat" if threat_xs else "calm"
    self.time[k] += dt
    if p_play is not None:
      self.p_play[k].append(p_play)
    if pick is not None:
      self.picks[k][pick] += 1
    if play is not None:
      card, x, y = play
      self.plays[k] += 1
      self.cards[k][card] += 1
      if threat_xs:
        same = any(lane(t) == lane(x) for t in threat_xs)
        self.same_lane[k] += same
        self.defensive[k] += same and y >= 17 and card in DEFENSIVE

  def summary(self) -> Dict[str, Any]:
    out = {}
    for k in ("calm", "threat"):
      n = self.plays[k]
      picks = sum(self.picks[k].values())
      out[k] = {
        "seconds": round(self.time[k], 1),
        "plays": n,
        "plays_per_min": round(60 * n / self.time[k], 2) if self.time[k] else None,
        "musketeer_share_of_plays": round(self.cards[k]["musketeer"] / n, 3) if n else None,
        "defensive_card_share_of_plays": round(sum(self.cards[k][c] for c in DEFENSIVE) / n, 3) if n else None,
        "mean_p_play_within_8": round(st.mean(self.p_play[k]), 3) if self.p_play[k] else None,
        "policy_musketeer_pick_share": round(self.picks[k]["musketeer"] / picks, 3) if picks else None,
      }
      if k == "threat":
        out[k]["plays_in_threatened_lane"] = round(self.same_lane[k] / n, 3) if n else None
        out[k]["defensive_play_in_threatened_lane_own_half"] = round(self.defensive[k] / n, 3) if n else None
    return out


# ---- reaction time to a lane being entered -----------------------------------------
ONSET_QUIET_S = 3.0      # the lane had no enemy troop on our side for this long before
RESPONSE_WINDOWS = (2.0, 4.0, 8.0)


def onset_responses(timeline: Sequence[Tuple[float, List[float]]], plays: Sequence[Tuple[float, str, float, float]]
                    ) -> Dict[str, Any]:
  """``timeline``: (time, threat xs) samples; ``plays``: (time the card lands,
  card, x, y) of our own plays.  An onset is the first sample with an enemy
  troop on our side of a lane after ONSET_QUIET_S without one; the response is
  our first play in that lane on our half (y >= 17) after the onset."""
  last_seen = {"L": None, "R": None}
  seen_empty = {"L": True, "R": True}     # an observation showed the lane empty since last_seen
  onsets = []
  for t, xs in timeline:
    lanes = {lane(x) for x in xs}
    for ln in ("L", "R"):
      if ln not in lanes:
        if last_seen[ln] is not None:
          seen_empty[ln] = True
        continue
      # a new entry needs the lane *observed* empty in between (a blind gap
      # after our own play is not evidence that the enemy left)
      if last_seen[ln] is None or (seen_empty[ln] and t - last_seen[ln] >= ONSET_QUIET_S):
        onsets.append((t, ln))
      last_seen[ln] = t
      seen_empty[ln] = False
  delays = []
  for t, ln in onsets:
    later = [pt - t for pt, card, x, y in plays if pt >= t - 0.2 and lane(x) == ln and y >= 17]
    delays.append(min(later) if later else None)
  n = len(onsets)
  out = {"onsets": n}
  for w in RESPONSE_WINDOWS:
    out[f"answered_within_{w:g}s"] = round(sum(d is not None and d <= w for d in delays) / n, 3) if n else None
  answered = sorted(d for d in delays if d is not None and d <= 8.0)
  out["median_response_s_if_answered_within_8s"] = round(st.median(answered), 2) if answered else None
  return out


def live_onsets(paths: Sequence[str]) -> Dict[str, Any]:
  timeline, plays = [], []
  for path in paths:
    ticks = [json.loads(line) for line in open(path)]
    ticks = [e for e in ticks if e.get("event") == "decision_tick" and e.get("captured_at")]
    tl, pl = [], []
    for e in ticks:
      t = T.iso(e["captured_at"])
      units = [(u.get("name"), int(u.get("bel", 1)), float(u["xy_cell"][0]), float(u["xy_cell"][1]))
               for u in e["opponent_perception"]["policy_units"] if not u.get("is_tower") and u.get("xy_cell")]
      tl.append((t, threats(units)))
      if e.get("execution"):
        c = e.get("effective_candidate") or e["raw_candidate"]
        pl.append((t + 1.31, e["cards"][int(c["slot"])], float(c["x"]), float(c["y"])))  # median frame->tap
    # one game at a time (onsets never span games): shift each game far apart
    off = len(timeline) * 1e4
    timeline += [(t + off, xs) for t, xs in tl]
    plays += [(t + off, c, x, y) for t, c, x, y in pl]
  return onset_responses(timeline, plays)


def human_onsets(stems, idx2unit, idx2card) -> Dict[str, Any]:
  timeline, plays = [], []
  for gi, stem in enumerate(stems):
    off = gi * 1e5
    for k, s in enumerate(episode_steps(stem, idx2unit, idx2card)):
      t = off + k * 0.2
      timeline.append((t, threats(s["units"])))
      if s["play"]:
        plays.append((t, *s["play"]))
  return onset_responses(timeline, plays)


# ---- A: the live bot ---------------------------------------------------------
def live_bot(paths: Sequence[str]) -> Dict[str, Any]:
  agg = Agg()
  for path in paths:
    ticks = [json.loads(line) for line in open(path)]
    ticks = [e for e in ticks if e.get("event") == "decision_tick" and e.get("captured_at")]
    walls = [T.iso(e["captured_at"]) for e in ticks]
    for i, e in enumerate(ticks):
      dt = min(3.0, walls[i + 1] - walls[i]) if i + 1 < len(ticks) else 1.0
      units = [(u.get("name"), int(u.get("bel", 1)), float(u["xy_cell"][0]), float(u["xy_cell"][1]))
               for u in e["opponent_perception"]["policy_units"] if not u.get("is_tower") and u.get("xy_cell")]
      cand = e.get("raw_candidate")
      p_play = pick = play = None
      if cand:
        probs = (cand.get("delay_statistics") or {}).get("probabilities")
        p_play = float(sum(probs[:MAX_DELAY + 1])) if probs else None
        pick = e["cards"][int(cand["slot"])]
      if e.get("execution"):
        eff = e.get("effective_candidate") or cand
        play = (e["cards"][int(eff["slot"])], float(eff["x"]), float(eff["y"]))
      agg.tick(threats(units), dt, play, p_play, pick)
  return agg.summary()


# ---- B / C: the user's games ---------------------------------------------------
_GAMES: Dict[str, Any] = {}


def episode_steps(stem: str, idx2unit, idx2card):
  """Per 5 fps step: policy state, the human's play (card from the replay-
  driven hand, which is exact here) and the hand itself (names)."""
  if not _GAMES:
    _GAMES.update({g.stem: g for g in T.load_user_games(with_sar=False, splits=("dev", "holdout"))})
  game = _GAMES[stem]
  ep = T.load_episode(T.DATASET / "episodes" / f"{stem}.npy.xz")
  out = []
  for k, (state, action, flag) in enumerate(zip(ep["state"], ep["action"], ep["frame_flags"])):
    hand = game.hand_truth[k] if k < len(game.hand_truth) else None
    units = []
    for u in state["unit_infos"]:
      name = S.unit_name(u.get("cls"), idx2unit)
      if name is None or u.get("xy") is None:
        continue
      units.append((name, int(u.get("bel", 0)), float(u["xy"][0]), float(u["xy"][1])))
    play = None
    if action and action.get("card_id") and action.get("xy") is not None:
      slot = int(action["card_id"])
      card = hand[slot] if hand else None
      play = (card, float(action["xy"][0]), float(action["xy"][1]))
    out.append({"state": state, "action": action, "units": units, "play": play, "hand": hand,
                "wall": float(flag.get("wall", 0.0)),
                "known": hand is not None and flag.get("cards_source") == "cycle_sim"
                and state.get("elixir") is not None})
  return out


def human(stems: Sequence[str], idx2unit, idx2card) -> Dict[str, Any]:
  agg = Agg()
  for stem in stems:
    for s in episode_steps(stem, idx2unit, idx2card):
      agg.tick(threats(s["units"]), 0.2, s["play"])
  return agg.summary()


def without_enemy_troops(state, idx2unit):
  keep = [u for u in state["unit_infos"]
          if not (int(u.get("bel", 0)) == 1 and S.unit_name(u.get("cls"), idx2unit) not in S.TOWERS)]
  return dict(state, unit_infos=keep)


def policy_counterfactual(stems, idx2unit, idx2card, policy_dir: Path, epoch: int, stride: int,
                          rows_path: Path) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
  """Per frame: the policy on the state as perceived ("real") and with every
  enemy troop removed.  Uses the exact-weight per-frame encoder cache the live
  runner uses (validated against the canonical forward before use).  Rows are
  appended per game to ``rows_path`` (local cache) and reused on rerun."""
  import time
  import training_camp_shadow as shadow
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  done = {}
  if rows_path.exists():
    for line in rows_path.open():
      r = json.loads(line)
      done.setdefault(r["stem"], []).append(r)
  todo = [s for s in stems if s not in done]
  arms = {}
  if todo:
    arms = {"real": shadow.PolicyRuntime(policy_dir, epoch, 3.0, frame_cache=True),
            "no_enemy_troops": shadow.PolicyRuntime(policy_dir, epoch, 3.0, frame_cache=True)}
  cache_meta = {}
  for stem in todo:
    started = time.monotonic()
    for pol in arms.values():
      pol.reset_episode()
    steps = episode_steps(stem, idx2unit, idx2card)
    pending = {"card_id": 0, "xy": None}
    game_rows = []
    for i, s in enumerate(steps):
      if s["action"] and s["action"].get("card_id") and s["action"].get("xy") is not None:
        pending = {"card_id": int(s["action"]["card_id"]), "xy": [float(v) for v in s["action"]["xy"]]}
      if i % stride or not s["known"]:
        continue
      state = s["state"]
      for name, pol in arms.items():
        pol.add_observation(state if name == "real" else without_enemy_troops(state, idx2unit), pending, 0.0)
      pending = {"card_id": 0, "xy": None}
      if arms["real"].history_steps < 2:
        continue
      for name, pol in arms.items():
        if name not in cache_meta:
          meta = pol.prewarm_frame_cache()
          cache_meta[name] = {"ready": meta.get("ready"), "error": meta.get("error")}
      outs = {}
      for name, pol in arms.items():
        sg = pol.suggest()
        probs = sg["delay_statistics"]["probabilities"]
        slot = int(sg["slot"])
        outs[name] = {"p_play": round(float(sum(probs[:MAX_DELAY + 1])), 4), "slot": slot,
                      "card": s["hand"][slot], "x": int(sg["x"]), "y": int(sg["y"]), "delay": int(sg["delay"]),
                      "delay_probs": [round(float(v), 4) for v in probs]}
        if name == "real":
          sp = sg.get("spatial_statistics") or {}
          outs[name]["x_probs"] = [round(float(v), 4) for v in sp.get("x_probabilities", [])]
          outs[name]["y_probs"] = [round(float(v), 4) for v in sp.get("y_probabilities", [])]
          outs[name]["slot_probs"] = [round(float(v), 4) for v in sp.get("slot_probabilities", [])]
      game_rows.append({"stem": stem, "i": i, "wall": s["wall"], "elixir": state.get("elixir"),
                        "hand": s["hand"], "threat": threats(s["units"]),
                        "enemy_troops": sum(1 for n, b, _x, _y in s["units"] if b == 1 and S.is_target(n)), **outs})
    with rows_path.open("a") as fh:
      for r in game_rows:
        fh.write(json.dumps(r) + "\n")
    done[stem] = game_rows
    print(json.dumps({"game": stem, "frames": len(game_rows), "seconds": round(time.monotonic() - started, 1),
                      "frame_cache": cache_meta}), flush=True)
  rows = [r for stem in stems for r in done.get(stem, [])]
  return summarize_counterfactual(rows), rows


def summarize_counterfactual(rows) -> Dict[str, Any]:
  out = {}
  groups = {"calm": [r for r in rows if not r["threat"]], "threat": [r for r in rows if r["threat"]],
            "any_enemy_troop": [r for r in rows if r["enemy_troops"]]}
  for k, rs in groups.items():
    if not rs:
      out[k] = {"frames": 0}
      continue
    a = [r["real"] for r in rs]
    b = [r["no_enemy_troops"] for r in rs]
    out[k] = {
      "frames": len(rs),
      "mean_p_play_real": round(st.mean(x["p_play"] for x in a), 3),
      "mean_p_play_no_enemy_troops": round(st.mean(x["p_play"] for x in b), 3),
      "mean_abs_p_play_change": round(st.mean(abs(x["p_play"] - y["p_play"]) for x, y in zip(a, b)), 3),
      "card_choice_changed": round(sum(x["card"] != y["card"] for x, y in zip(a, b)) / len(rs), 3),
      "lane_changed": round(sum(lane(x["x"]) != lane(y["x"]) for x, y in zip(a, b)) / len(rs), 3),
      "cell_changed": round(sum((x["x"], x["y"]) != (y["x"], y["y"]) for x, y in zip(a, b)) / len(rs), 3),
      "musketeer_pick_real": round(sum(x["card"] == "musketeer" for x in a) / len(rs), 3),
      "musketeer_pick_no_enemy_troops": round(sum(y["card"] == "musketeer" for y in b) / len(rs), 3),
      "own_half_cell_real": round(sum(x["y"] >= 17 for x in a) / len(rs), 3),
    }
    if k == "threat":
      out[k]["model_cell_in_threatened_lane_real"] = round(
        sum(any(lane(t) == lane(r["real"]["x"]) for t in r["threat"]) for r in rs) / len(rs), 3)
      out[k]["model_cell_in_threatened_lane_no_enemy_troops"] = round(
        sum(any(lane(t) == lane(r["no_enemy_troops"]["x"]) for t in r["threat"]) for r in rs) / len(rs), 3)
  return out


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--policy-dir", type=Path,
                 default=Path("/Users/leyanwang/tools/KataCR-retrained-checkpoints/ft5_final_20261108/policy/ckpt"))
  p.add_argument("--policy-epoch", type=int, default=1)
  p.add_argument("--stride", type=int, default=2, help="state steps (5 fps) per policy call; 2 = live-like 2.5 Hz")
  p.add_argument("--skip-policy", action="store_true")
  p.add_argument("--rows", type=Path, default=None,
                 help="per-frame policy outputs (local cache, reused on rerun); default: "
                      "~/tools/KataCR-perception-cache/20261108/policy_outputs_<checkpoint>_e<epoch>.jsonl")
  p.add_argument("--output", type=Path, required=True)
  args = p.parse_args(argv)
  import perception_extract as X
  X.offline_environment()
  idx2unit, idx2card = _maps()
  paths = sorted(glob.glob(str(IOS / "test_out" / "training_camp_live_2026110[78]_*" / "events.jsonl")))
  stems = list(T.U_GAMES)
  report = {"schema": "katacr.policy_reactivity/v1", "phone_used": False, "threat_y": THREAT_Y,
            "live_runs": [Path(p).parent.name for p in paths], "user_games": stems,
            "A_live_bot": live_bot(paths), "B_user": human(stems, idx2unit, idx2card),
            "lane_entry_response": {"live_bot": live_onsets(paths), "user": human_onsets(stems, idx2unit, idx2card)}}
  print(json.dumps({k: report[k] for k in ("A_live_bot", "B_user", "lane_entry_response")}, indent=1), flush=True)
  if not args.skip_policy:
    rows_path = args.rows or (T.DEFAULT_CACHE / f"policy_outputs_{args.policy_dir.parent.parent.name}_e{args.policy_epoch}"
                                                f"_s{args.stride}.jsonl")
    summary, rows = policy_counterfactual(stems, idx2unit, idx2card, args.policy_dir, args.policy_epoch, args.stride,
                                          rows_path)
    report["C_policy_counterfactual"] = {"policy_dir": str(args.policy_dir), "policy_epoch": args.policy_epoch,
                                         "stride": args.stride, "rows_cache": str(rows_path), **summary}
    print(json.dumps(report["C_policy_counterfactual"], indent=1))
  args.output.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
  main()
