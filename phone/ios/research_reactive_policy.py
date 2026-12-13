"""Offline audit of human replay events and logged policy waiting/lane choices.

No WDA/model imports, network, inferred hand/elixir, or fabricated dense states.
Frozen final-test battles contribute inventory metadata only, not examples.
Adjacent plays are associations, not verified counterplays or causal labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path

try:
  from policy_execution_rules import author_full_elixir_release
except ModuleNotFoundError:
  from ios.policy_execution_rules import author_full_elixir_release

FILES = ("grand_C8PCCURPJ_part01.json", "ranked_top_part01.json",
         "ranked_top_part02.json", "royaleapi_replays_C8PCCURPJ.json",
         "royaleapi_replays_UR9QUY0YQ_hog_wins.json")
FROZEN = "ranked_top_part02.json"
DECK = frozenset(("cannon", "musketeer", "ice-golem", "the-log", "hog-rider",
                  "skeletons", "ice-spirit", "fireball"))


def base_card(card):
  value = str(card or "").lower().strip()
  for suffix in ("-hero", "-ev1"):
    if value.endswith(suffix):
      value = value[:-len(suffix)]
  return value


def number(value):
  if isinstance(value, bool):
    return None
  try:
    value = float(value)
  except (TypeError, ValueError):
    return None
  return value if math.isfinite(value) else None


def lane(x):
  x = number(x)
  if x is None or not 0 <= x < 18:
    return None
  return "left" if x < 8 else "right" if x >= 10 else "center"


def quantiles(values):
  values = sorted(values)
  if not values:
    return {"count": 0, "p50": None, "p90": None, "max": None}
  def q(p):
    index = (len(values)-1)*p
    lower = int(index)
    return values[lower] + (values[min(lower+1, len(values)-1)]-values[lower])*(index-lower)
  return {"count": len(values), "p50": q(.5), "p90": q(.9), "max": values[-1]}


def extract_associations(battle, source_file, *, window_seconds=8):
  """Use past enemy events as input, following own play as a target only."""
  events = []
  for event in battle.get("events", []):
    t = number(event.get("t_sec"))
    if (t is not None and t >= 0 and event.get("side") in ("team", "opponent")
        and not event.get("is_ability") and base_card(event.get("card"))):
      events.append((t, event))
  events.sort(key=lambda pair: pair[0])
  examples = []
  for side in ("team", "opponent"):
    declared = battle.get(side+"_deck")
    if not isinstance(declared, list):
      continue
    playable = [base_card(card) for card in declared if not str(card).startswith("tower-")]
    if len(playable) != 8 or set(playable) != DECK:
      continue
    special = [card for card in declared if str(card).endswith(("-hero", "-ev1"))]
    for t, own in events:
      if own["side"] != side or base_card(own["card"]) not in DECK:
        continue
      past = [(previous_t, event) for previous_t, event in events
              if event["side"] != side and 0 < t-previous_t <= window_seconds]
      if not past:
        continue
      enemy_t, enemy = past[-1]
      own_x, enemy_x = number(own.get("x")), number(enemy.get("x"))
      own_lane = lane(own_x/1000) if own_x is not None else None
      enemy_lane = lane(enemy_x/1000) if enemy_x is not None else None
      examples.append({
        "schema": "katacr.replay_action_association/v1", "source_file": source_file,
        "battle_tag": battle["battle_tag"], "perspective": side,
        "special_deck_cards": special, "ordinary_card_equivalence_unproven": bool(special),
        "input": {"time": enemy_t, "enemy_card": base_card(enemy["card"]),
                  "enemy_raw_card": enemy["card"], "enemy_deploy_x": enemy.get("x"),
                  "enemy_deploy_y": enemy.get("y"), "enemy_deploy_lane": enemy_lane},
        "target": {"time": t, "own_card": base_card(own["card"]), "own_raw_card": own["card"],
                   "gap_seconds": t-enemy_t, "deploy_x": own.get("x"), "deploy_y": own.get("y"),
                   "deploy_lane": own_lane},
        "same_deployment_lane": (own_lane == enemy_lane) if own_lane and enemy_lane else None,
        "hand": None, "elixir": None, "unit_trajectories": None,
        "counterplay_success": None,
      })
  return examples


def audit(data_root, runs):
  loaded, inventory, hashes = {}, [], {}
  for filename in FILES:
    path = data_root/filename
    blob = path.read_bytes()
    hashes[filename] = hashlib.sha256(blob).hexdigest()
    rows = json.loads(blob.decode("utf-8-sig"))
    if not isinstance(rows, list):
      raise ValueError("replay file must be a list")
    loaded[filename] = rows
    inventory.append({"file": filename, "battles": len(rows), "sha256": hashes[filename],
                      "role": "frozen_inventory_only" if filename == FROZEN else "development"})
  frozen_tags = {row.get("battle_tag") for row in loaded[FROZEN]}
  seen, development, examples = set(), [], []
  for filename in FILES:
    if filename == FROZEN:
      continue
    for row in loaded[filename]:
      tag = row.get("battle_tag")
      if not tag or tag in frozen_tags or tag in seen:
        continue
      seen.add(tag)
      development.append(row)
      examples.extend(extract_associations(row, filename))
  event_fields = Counter()
  ability_count = 0
  for row in development:
    for event in row.get("events", []):
      event_fields.update(event.keys())
      ability_count += bool(event.get("is_ability"))
  association_counts = Counter((row["input"]["enemy_card"], row["target"]["own_card"]) for row in examples)
  per_run = []
  for run in runs:
    path = run/"events.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    decisions = [row for row in rows if row.get("event") == "decision_tick"]
    waits = [row for row in decisions if row.get("candidate_rejected") == "delay_above_live_bound"]
    released = []
    lane_diagnostics = []
    times = []
    capture_times = []
    for row in decisions:
      candidate = row.get("raw_candidate")
      if row.get("captured_at"):
        times.append(row["game_time"])
        capture_times.append(datetime.fromisoformat(row["captured_at"].replace("Z", "+00:00")).timestamp())
      if not isinstance(candidate, dict):
        continue
      effective, proof = author_full_elixir_release(candidate, row.get("elixir"), enabled=True)
      if row in waits and proof["applied"]:
        released.append({"game_time": row["game_time"], "card": row["cards"][candidate["slot"]],
                         "model_delay": candidate["delay"], "effective_delay": effective["delay"],
                         "age_ms": row.get("decision_age_after_policy_ms")})
      deep = []
      for unit in row.get("opponent_perception", {}).get("policy_units", []):
        xy = unit.get("xy_cell", [])
        if len(xy) == 2 and lane(xy[0]) and 17 <= xy[1] < 32 and not unit.get("is_tower"):
          deep.append(unit)
      if deep:
        deepest = max(deep, key=lambda unit: unit["xy_cell"][1])
        action_lane, threat_lane = lane(candidate["x"]+.5), lane(deepest["xy_cell"][0])
        card = row["cards"][candidate["slot"]]
        if action_lane in ("left", "right") and threat_lane in ("left", "right") and action_lane != threat_lane:
          lane_diagnostics.append({"game_time": row["game_time"], "card": card,
            "candidate_xy": [candidate["x"], candidate["y"]], "candidate_lane": action_lane,
            "enemy_unit": deepest, "rejection": row.get("candidate_rejected"),
            "interpretation": "opposite_lane_association_not_proven_defensive_error"})
    gaps = [later-earlier for earlier, later in zip(times, times[1:]) if later > earlier]
    capture_gaps = [later-earlier for earlier, later in zip(capture_times, capture_times[1:]) if later > earlier]
    spans = [capture_times[index]-capture_times[index-49] for index in range(49,len(capture_times))]
    per_run.append({"run": run.name, "decisions": len(decisions), "delay_rejections": len(waits),
      "full_elixir_wait_count": len(released), "local_gate_release_examples": released,
      "opposite_lane_candidates_count": len(lane_diagnostics), "opposite_lane_candidates": lane_diagnostics,
      "distinct_timer_gap_seconds": quantiles(gaps),
      "capture_gap_seconds": quantiles(capture_gaps),
      "observed_50_frame_window_seconds": quantiles(spans),
      "limitations": "Timer has integer-second resolution; precise gaps use logged capture timestamps. Changed actions alter later states; no extra deployments/outcomes are inferred."})
  result = {"schema": "katacr.reactive_policy_research/v1", "offline_only": True,
    "inventory": inventory, "total_raw_battles": sum(row["battles"] for row in inventory),
    "unique_battle_tags": len({row.get("battle_tag") for rows in loaded.values() for row in rows}),
    "development_battles": len(development), "frozen_battles": len(loaded[FROZEN]),
    "development_event_fields": sorted(event_fields), "development_ability_events": ability_count,
    "association_examples": len(examples), "association_battles": len({row["battle_tag"] for row in examples}),
    "examples_with_special_decks": sum(bool(row["special_deck_cards"]) for row in examples),
    "response_gap_seconds": quantiles([row["target"]["gap_seconds"] for row in examples]),
    "association_pairs": [{"enemy_card": enemy, "following_own_card": own, "count": count,
      "independent_battles": len({row["battle_tag"] for row in examples if (row["input"]["enemy_card"], row["target"]["own_card"]) == (enemy, own)})}
      for (enemy, own), count in association_counts.most_common(25)],
    "logged_policy_runs": per_run,
    "missing_for_starformer_finetuning": ["timestamp-aligned arena units/side/position and bar image features", "own four hand slots plus Next at every observation", "observed elixir at every observation", "actual previous action slot and grid coordinates", "transition rewards/tower HP or a validated consistent reward/RTG definition", "matched screen video and coordinate calibration", "deployment/outcome labels distinguishing defense from counterpush"],
    "limitations": ["No dense states, initial hand order or elixir inferred from event JSON.", "Hero/evolution deployment labels normalized only for compatibility inventory; behavior is not assumed equivalent.", "Following plays are temporal associations, not proven responses or successful counterplays.", "Frozen test events/outcomes were not used for association extraction or rule selection.", "No RL simulator/counterfactual outcomes are present; events alone cannot support offline RL evaluation."]}
  result["source_files_unchanged"] = all(hashlib.sha256((data_root/name).read_bytes()).hexdigest() == digest for name, digest in hashes.items())
  return result, examples


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--data-root", type=Path, required=True)
  parser.add_argument("--runs", type=Path, nargs="*", default=[])
  parser.add_argument("--output-dir", type=Path, required=True)
  args = parser.parse_args()
  if args.output_dir.exists():
    raise FileExistsError("choose a new output directory; existing evidence will not be overwritten")
  result, examples = audit(args.data_root, args.runs)
  args.output_dir.mkdir(parents=True, exist_ok=False)
  (args.output_dir/"audit.json").write_text(json.dumps(result, indent=2)+"\n")
  (args.output_dir/"response_associations.jsonl").write_text("".join(json.dumps(row)+"\n" for row in examples))
  print(json.dumps({key: result[key] for key in ("total_raw_battles", "development_battles", "frozen_battles", "association_examples", "association_battles", "examples_with_special_decks", "source_files_unchanged")}, indent=2))


if __name__ == "__main__":
  main()
