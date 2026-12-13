"""Offline evaluation of ``threat_release`` (no phone, no network, no YOLO).

U  the user's 8 games: the live policy's cached outputs on every 2.5 Hz state
   (``analyze_policy_reactivity.py`` writes them) are replayed through the
   rule.  A release "agrees" with the human when the human put a defender in
   the same lane on our half within [-1, +2] s of the release frame; chance =
   the same for every frame with a persistent threat in that lane.  Also: how
   many lane entries get a release within 2 / 4 s, cards and cell distance.
L  the bot's live logs (Training Camp): the rule is replayed on every logged
   decision; a release is counted where the logged gates would have passed
   (elixir, own half).  Lane-entry response = the earlier of the bot's real
   play and (first release + 1.31 s median frame->tap).  Optimistic: the game
   after a release is not simulated.

Parameters are chosen on dev games and reported on holdout + live.
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

IOS = Path(__file__).resolve().parent
sys.path.insert(0, str(IOS))

import analyze_policy_reactivity as A  # noqa: E402
import perception_truth as T  # noqa: E402
import threat_release as R  # noqa: E402

COSTS = {"hog-rider": 4, "musketeer": 4, "cannon": 3, "ice-golem": 2, "ice-spirit": 1, "skeletons": 1,
         "fireball": 4, "the-log": 2}
BOUND = 8
TAP_S = 1.31
AGREE_WINDOW = (-1.0, 2.0)


def human_defences(steps) -> List[tuple]:
  """(wall, lane) of every human defender play on our half."""
  return [(s["wall"], R.lane(s["play"][1])) for s in steps
          if s["play"] and s["play"][0] in R.DEFENDERS and s["play"][2] >= R.OWN_HALF_MIN_Y]


def agrees(t, ln, defences) -> bool:
  return any(AGREE_WINDOW[0] <= w - t <= AGREE_WINDOW[1] and l == ln for w, l in defences)


def candidate_of(out: Dict[str, Any]) -> Dict[str, Any]:
  return {"slot": out["slot"], "x": out["x"], "y": out["y"], "delay": out["delay"],
          "delay_statistics": {"probabilities": out["delay_probs"]},
          "spatial_statistics": {"x_probabilities": out.get("x_probs") or [], "y_probabilities": out.get("y_probs") or []}}


def eval_user(rows_by_game, steps_by_game, params, stems) -> Dict[str, Any]:
  rel = agree = card_match = 0
  dist = []
  chance_n = chance_hit = 0
  own_n = own_hit = 0
  onsets = covered2 = covered4 = own2 = own4 = union2 = union4 = 0
  push_all = {"entries": [], "human": [], "rel": [], "model": []}
  threat_s = 0.0
  cards = Counter()
  for stem in stems:
    rows = rows_by_game.get(stem, [])
    steps = steps_by_game[stem]
    defences = human_defences(steps)
    rule = R.ThreatRelease(**params)
    releases, own_plays = [], []
    human_plays = sorted((s2["wall"], s2["play"]) for s2 in steps if s2["play"])
    hp = 0
    for r in rows:
      while hp < len(human_plays) and human_plays[hp][0] <= r["wall"]:
        rule.note_own_play(human_plays[hp][1][0], human_plays[hp][1][1:], human_plays[hp][0])
        hp += 1
      s = steps[r["i"]]
      units = [{"name": n, "bel": b, "xy": [x, y]} for n, b, x, y in s["units"]]
      rule.observe(units, r["wall"])
      lanes = rule.threatened_lanes()
      if lanes:
        threat_s += 0.4
      for ln in lanes:
        chance_n += 1
        chance_hit += agrees(r["wall"], ln, defences)
      out = r["real"]
      card = out["card"]
      # the model's own (no-rule) defender plays in a threatened lane
      if card in R.DEFENDERS and out["delay"] <= BOUND and out["y"] >= R.OWN_HALF_MIN_Y and R.lane(out["x"]) in lanes:
        own_n += 1
        own_hit += agrees(r["wall"], R.lane(out["x"]), defences)
        own_plays.append((r["wall"], R.lane(out["x"])))
      # live gates before the rule: known cost, enough elixir, own half
      if r.get("elixir") is None or COSTS.get(card, 99) > int(r["elixir"]) or out["y"] < R.OWN_HALF_MIN_Y:
        continue
      _new, proof = rule.apply(candidate_of(out), card, live_delay_bound=BOUND, now=r["wall"])
      if not proof["applied"]:
        continue
      rel += 1
      cards[card] += 1
      releases.append((r["wall"], proof["lane"]))
      if agrees(r["wall"], proof["lane"], defences):
        agree += 1
        human = [s2 for s2 in steps if s2["play"] and s2["play"][0] in R.DEFENDERS and R.lane(s2["play"][1]) == proof["lane"]
                 and AGREE_WINDOW[0] <= s2["wall"] - r["wall"] <= AGREE_WINDOW[1]]
        if human:
          h = min(human, key=lambda s2: abs(s2["wall"] - r["wall"]))
          card_match += h["play"][0] == card
          dist.append(((h["play"][1] - proof["cell"][0]) ** 2 + (h["play"][2] - proof["cell"][1]) ** 2) ** 0.5)
    # lane entries (same definition as analyze_policy_reactivity)
    timeline = [(s["wall"], A.threats(s["units"])) for s in steps]
    entries = lane_entries(timeline)
    onsets += len(entries)
    off = 0.0     # wall clocks of different games never overlap
    push_all["entries"] += [(t + off, ln) for t, ln in entries]
    push_all["human"] += [(w + off, l) for w, l in defences]
    push_all["rel"] += [(w + off, l) for w, l in releases]
    push_all["model"] += [(w + off, l) for w, l in own_plays]
    for t, ln in entries:
      later = [w - t for w, l in releases if l == ln and w >= t]
      covered2 += any(d <= 2.0 for d in later)
      covered4 += any(d <= 4.0 for d in later)
      mine = [w - t for w, l in own_plays if l == ln and w >= t]
      own2 += any(d <= 2.0 for d in mine)
      own4 += any(d <= 4.0 for d in mine)
      union2 += any(d <= 2.0 for d in later + mine)
      union4 += any(d <= 4.0 for d in later + mine)
  return {
    "per_push": push_metrics(push_all["entries"], push_all["human"], push_all["rel"], push_all["model"]),
    "releases": rel, "releases_per_min_of_threat": round(60 * rel / threat_s, 2) if threat_s else None,
    "release_cards": dict(cards),
    "agreement_with_human_defence": round(agree / rel, 3) if rel else None,
    "chance_agreement_any_threat_frame": round(chance_hit / chance_n, 3) if chance_n else None,
    "model_alone_defender_plays": own_n,
    "model_alone_agreement": round(own_hit / own_n, 3) if own_n else None,
    "same_card_as_human_when_agreeing": round(card_match / agree, 3) if agree else None,
    "median_cell_distance_to_human_when_agreeing": round(st.median(dist), 2) if dist else None,
    "lane_entries": onsets,
    "lane_entries_with_release_within_2s": round(covered2 / onsets, 3) if onsets else None,
    "lane_entries_with_release_within_4s": round(covered4 / onsets, 3) if onsets else None,
    "lane_entries_model_alone_defends_within_2s": round(own2 / onsets, 3) if onsets else None,
    "lane_entries_model_alone_defends_within_4s": round(own4 / onsets, 3) if onsets else None,
    "lane_entries_model_or_release_within_2s": round(union2 / onsets, 3) if onsets else None,
    "lane_entries_model_or_release_within_4s": round(union4 / onsets, 3) if onsets else None,
  }


PUSH_WINDOW_S = 8.0     # a push = the 8 s after an enemy troop enters a lane on our side


def push_metrics(entries, human_def, releases, model_def, min_elixir_by_entry=None) -> Dict[str, Any]:
  """Per push (lane entry): did the human defend it (a defender in that lane
  on our half within PUSH_WINDOW_S), did the rule release, did the model alone
  defend.  Precision/recall of the rule against the human, and timing."""
  both = rule_only = human_only = neither = 0
  model_both = model_only = 0
  union_both = union_only = rescued = 0
  offsets = []
  for t, ln in entries:
    h = [w - t for w, l in human_def if l == ln and 0 <= w - t <= PUSH_WINDOW_S]
    r = [w - t for w, l in releases if l == ln and 0 <= w - t <= PUSH_WINDOW_S]
    m = [w - t for w, l in model_def if l == ln and 0 <= w - t <= PUSH_WINDOW_S]
    if h and r:
      both += 1
      offsets.append(min(r) - min(h))
    elif r:
      rule_only += 1
    elif h:
      human_only += 1
    else:
      neither += 1
    if m:
      model_both += bool(h)
      model_only += not h
    if m or r:
      union_both += bool(h)
      union_only += not h
    rescued += bool(h and r and not m)
  n = both + rule_only + human_only + neither
  human_pushes = both + human_only
  return {
    "pushes": n, "human_defended": human_pushes,
    "rule_released": both + rule_only,
    "rule_precision_vs_human": round(both / (both + rule_only), 3) if both + rule_only else None,
    "rule_recall_of_human_defences": round(both / human_pushes, 3) if human_pushes else None,
    "release_minus_human_s_median": round(st.median(offsets), 2) if offsets else None,
    "model_alone_defended": model_both + model_only,
    "model_alone_precision_vs_human": round(model_both / (model_both + model_only), 3) if model_both + model_only else None,
    "model_alone_recall_of_human_defences": round(model_both / human_pushes, 3) if human_pushes else None,
    "with_rule_defended": union_both + union_only,
    "with_rule_precision_vs_human": round(union_both / (union_both + union_only), 3) if union_both + union_only else None,
    "with_rule_recall_of_human_defences": round(union_both / human_pushes, 3) if human_pushes else None,
    "rescued_pushes": rescued, "false_alarm_pushes": rule_only,
  }


def lane_entries(timeline):
  last_seen = {"L": None, "R": None}
  seen_empty = {"L": True, "R": True}
  out = []
  for t, xs in timeline:
    lanes = {R.lane(x) for x in xs}
    for ln in ("L", "R"):
      if ln not in lanes:
        if last_seen[ln] is not None:
          seen_empty[ln] = True
        continue
      if last_seen[ln] is None or (seen_empty[ln] and t - last_seen[ln] >= A.ONSET_QUIET_S):
        out.append((t, ln))
      last_seen[ln] = t
      seen_empty[ln] = False
  return out


def eval_live(paths, params) -> Dict[str, Any]:
  rel = 0
  cards = Counter()
  base = {"n": 0, "w2": 0, "w4": 0, "w8": 0}
  sim = {"n": 0, "w2": 0, "w4": 0, "w8": 0}
  per_game = {}
  for path in paths:
    ticks = [json.loads(line) for line in open(path)]
    ticks = [e for e in ticks if e.get("event") == "decision_tick" and e.get("captured_at")]
    rule = R.ThreatRelease(**params)
    releases, plays, timeline = [], [], []
    n_rel = 0
    for e in ticks:
      t = T.iso(e["captured_at"])
      units = e["opponent_perception"]["policy_units"]
      rule.observe(units, t)
      tl_units = [(u.get("name"), int(u.get("bel", 1)), float(u["xy_cell"][0]), float(u["xy_cell"][1]))
                  for u in units if not u.get("is_tower") and u.get("xy_cell")]
      timeline.append((t, A.threats(tl_units)))
      cand = e.get("raw_candidate")
      if e.get("execution"):
        eff = e.get("effective_candidate") or cand
        plays.append((t + TAP_S, e["cards"][int(eff["slot"])], float(eff["x"]), float(eff["y"])))
        rule.note_own_play(e["cards"][int(eff["slot"])], (float(eff["x"]), float(eff["y"])), t + TAP_S)
        continue
      if not cand or e.get("candidate_rejected") != "delay_above_live_bound":
        continue                       # only a candidate that every earlier gate passed
      card = e["cards"][int(cand["slot"])]
      _new, proof = rule.apply(cand, card, live_delay_bound=BOUND, now=t)
      if proof["applied"]:
        n_rel += 1
        cards[card] += 1
        releases.append((t + TAP_S, card, float(proof["cell"][0]), float(proof["cell"][1])))
    rel += n_rel
    per_game[Path(path).parent.name.replace("training_camp_live_", "")] = n_rel
    for t, ln in lane_entries(timeline):
      real = [p - t for p, c, x, y in plays if p >= t - 0.2 and R.lane(x) == ln and y >= 17]
      relx = [p - t for p, c, x, y in releases if p >= t - 0.2 and R.lane(x) == ln and y >= 17]
      for agg, ds in ((base, real), (sim, real + relx)):
        d = min(ds) if ds else None
        agg["n"] += 1
        for w, k in ((2, "w2"), (4, "w4"), (8, "w8")):
          agg[k] += d is not None and d <= w
  fmt = lambda a: {"lane_entries": a["n"], **{f"answered_within_{k[1:]}s": round(a[k] / a["n"], 3) if a["n"] else None
                                              for k in ("w2", "w4", "w8")}}
  return {"releases": rel, "release_cards": dict(cards), "releases_per_game": per_game,
          "lane_entry_response_logged": fmt(base), "lane_entry_response_with_rule_optimistic": fmt(sim)}


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--rows", type=Path, default=T.DEFAULT_CACHE / "policy_outputs_ft5_final_20261108_e1_s2.jsonl")
  p.add_argument("--output", type=Path, required=True)
  p.add_argument("--sweep", action="store_true", help="dev-only parameter sweep")
  p.add_argument("--mode", default="lane", choices=R.MODES)
  p.add_argument("--max-distance", type=float, default=8.0)
  p.add_argument("--min-p-play", type=float, default=0.2)
  p.add_argument("--defended-radius", type=float, default=4.0)
  p.add_argument("--recent-play-s", type=float, default=0.0)
  args = p.parse_args(argv)
  import perception_extract as X
  X.offline_environment()
  idx2unit, idx2card = A._maps()
  rows_by_game = defaultdict(list)
  for line in args.rows.open():
    r = json.loads(line)
    rows_by_game[r["stem"]].append(r)
  steps_by_game = {stem: A.episode_steps(stem, idx2unit, idx2card) for stem in rows_by_game}
  dev = [s for s, (sp, _src) in T.U_GAMES.items() if sp == "dev" and s in rows_by_game]
  hold = [s for s, (sp, _src) in T.U_GAMES.items() if sp == "holdout" and s in rows_by_game]
  paths = sorted(glob.glob(str(IOS / "test_out" / "training_camp_live_2026110[78]_*" / "events.jsonl")))
  report = {"schema": "katacr.threat_release_eval/v1", "phone_used": False, "rows": str(args.rows),
            "agree_window_s": AGREE_WINDOW, "live_delay_bound": BOUND, "tap_s": TAP_S}
  if args.sweep:
    sweep = {}
    import itertools
    for mode, dmax, floor, drad, recent in itertools.product(R.MODES, (8.0, 10.0), (0.0, 0.1, 0.2),
                                                             (0.0, 4.0, 6.0), (0.0, 3.0)):
          params = {"mode": mode, "idx2unit": idx2unit, "max_distance": dmax, "min_p_play": floor,
                    "defended_radius": drad, "recent_play_s": recent}
          key = f"{mode}_d{dmax:g}_p{floor:g}_def{drad:g}_rec{recent:g}"
          sweep[key] = eval_user(rows_by_game, steps_by_game, params, dev)
          print(key, json.dumps(sweep[key]["per_push"]), flush=True)
    report["dev_sweep"] = sweep
  params = {"mode": args.mode, "idx2unit": idx2unit, "max_distance": args.max_distance, "min_p_play": args.min_p_play,
            "defended_radius": args.defended_radius, "recent_play_s": args.recent_play_s}
  report["chosen"] = {k: v for k, v in params.items() if k != "idx2unit"}
  report["dev"] = eval_user(rows_by_game, steps_by_game, params, dev)
  report["holdout"] = eval_user(rows_by_game, steps_by_game, params, hold)
  report["live_logs"] = eval_live(paths, params)
  args.output.write_text(json.dumps(report, indent=1))
  print(json.dumps({k: report[k] for k in ("chosen", "dev", "holdout", "live_logs")}, indent=1))


if __name__ == "__main__":
  main()
