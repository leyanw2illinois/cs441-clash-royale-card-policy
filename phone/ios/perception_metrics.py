"""Metric functions for the offline perception benchmark (pure Python).

Every function takes plain records (dicts) so the same code scores the
baseline and every opt-in variant on identical inputs.
"""
from __future__ import annotations

import bisect
import math
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from perception_truth import CARD_UNITS, NON_UNIT_CLASSES, SPELL_CARDS, TOWER_CLASSES, OUR_DECK, deck_units


def _rate(num: int, den: int) -> Optional[float]:
  return None if den == 0 else round(num / den, 4)


def _quantiles(values: Sequence[float], qs=(0.5, 0.9)) -> Dict[str, Optional[float]]:
  values = sorted(values)
  out = {}
  for q in qs:
    out[f"p{int(q * 100)}"] = None if not values else round(values[min(len(values) - 1, int(q * (len(values) - 1) + 0.5))], 3)
  return out


# ---- hand ---------------------------------------------------------------
def hand_metrics(frames: Sequence[dict], plays: Sequence[float] = ()) -> dict:
  """``frames``: dicts with wall, accepted, reason, cards, slot_argmax,
  truth ([next, h1..h4] or None), optional ``truth_alt`` (other hands that are
  equally right inside a play transition: the hand just before / after it)
  and phase ('steady'|'held'|'refill').  ``plays``: own play wall times.

  Frames whose five slots all read ``empty`` have no hand bar on screen
  (battle over, menu) and are counted as ``hand_bar_absent``, not as misreads.
  Accepted = strict corrector acceptance; a false accept is an accepted frame
  whose four playable cards match neither the truth nor a ``truth_alt``."""
  by_phase: Dict[str, Counter] = defaultdict(Counter)
  reasons: Dict[str, Counter] = defaultdict(Counter)
  slot_ok = [[0, 0] for _ in range(5)]
  examples = []
  for f in frames:
    truth = f.get("truth")
    if truth is None:
      continue
    ph = f.get("phase", "steady")
    raw = f.get("slot_argmax") or []
    absent = len(raw) == 5 and all(x == "empty" for x in raw)
    for key in (ph, "all"):
      c = by_phase[key]
      c["frames"] += 1
      if absent:
        c["hand_bar_absent"] += 1
        c["absent_accepted"] += bool(f["accepted"])
        continue
      c["visible"] += 1
      c["accepted"] += bool(f["accepted"])
      c["any_raw_empty"] += any(x == "empty" for x in raw)
      c["raw_empty_slots"] += sum(x == "empty" for x in raw)
      cards = [x for x in raw if x != "empty"]
      c["raw_duplicate"] += len(cards) != len(set(cards))
      if f["accepted"]:
        cards5 = f["cards"]
        ok_hands = [list(truth[1:])] + [list(a[1:]) for a in (f.get("truth_alt") or ()) if a]
        hand_wrong = list(cards5[1:]) not in ok_hands
        c["false_accept_hand"] += hand_wrong
        c["false_accept_next"] += cards5[0] != truth[0]
        if hand_wrong and key == "all" and len(examples) < 8:
          examples.append({"wall": round(f["wall"], 2), "phase": ph, "read": cards5, "truth": truth})
      reasons[key][f.get("reason")] += 1
    if ph == "steady" and not absent:
      for i in range(min(5, len(raw))):
        slot_ok[i][0] += raw[i] == truth[i]
        slot_ok[i][1] += 1
  out = {}
  for key, c in by_phase.items():
    out[key] = {
      "frames": c["frames"],
      "hand_bar_absent": c["hand_bar_absent"],
      "visible_frames": c["visible"],
      "accept_rate": _rate(c["accepted"], c["visible"]),
      "raw_empty_frame_rate": _rate(c["any_raw_empty"], c["visible"]),
      "raw_empty_slot_rate": _rate(c["raw_empty_slots"], 5 * c["visible"]),
      "raw_duplicate_rate": _rate(c["raw_duplicate"], c["visible"]),
      "false_accept_hand": c["false_accept_hand"],
      "false_accept_rate_of_accepted": _rate(c["false_accept_hand"], c["accepted"]),
      "false_accept_rate_of_frames": _rate(c["false_accept_hand"], c["visible"]),
      "next_wrong_of_accepted": _rate(c["false_accept_next"], c["accepted"]),
      "reject_reasons": dict(reasons[key].most_common()),
    }
  out["steady_slot_raw_accuracy"] = [_rate(a, n) for a, n in slot_ok]
  out["false_accept_examples"] = examples
  out["recovery_after_own_play"] = recovery_after_plays(frames, plays)
  return out


def recovery_after_plays(frames: Sequence[dict], plays: Sequence[float], horizon: float = 6.0) -> dict:
  """Seconds from an own play until the first accepted frame whose four
  playable cards equal the truth.  Censored when the next play comes first."""
  ordered = sorted((f for f in frames if f.get("truth") is not None), key=lambda f: f["wall"])
  walls = [f["wall"] for f in ordered]
  plays = sorted(plays)
  delays, censored = [], 0
  for i, p in enumerate(plays):
    limit = min(p + horizon, plays[i + 1] if i + 1 < len(plays) else math.inf)
    j = bisect.bisect_left(walls, p)
    found = None
    while j < len(ordered) and walls[j] < limit:
      f = ordered[j]
      if f["accepted"] and list(f["cards"][1:]) == list(f["truth"][1:]):
        found = walls[j] - p
        break
      j += 1
    if found is None:
      censored += 1
    else:
      delays.append(found)
  return {"plays": len(plays), "recovered": len(delays), "censored": censored,
          **_quantiles(delays), "within_1.0s": _rate(sum(d <= 1.0 for d in delays), len(delays)),
          "within_2.0s": _rate(sum(d <= 2.0 for d in delays), len(delays))}


# ---- arena units --------------------------------------------------------
def unit_name(idx2unit, cls) -> Optional[str]:
  return None if cls is None else idx2unit.get(int(cls), f"unknown-{cls}")


def is_field_unit(name: Optional[str]) -> bool:
  return name is not None and name not in TOWER_CLASSES and name not in NON_UNIT_CLASSES


EVENT_WINDOW = {"default": (-0.3, 3.0), "miner": (-0.3, 4.0), "graveyard": (-0.3, 5.0),
                "royal-delivery": (-0.3, 4.0), "goblin-barrel": (-0.3, 4.0), "rocket": (-0.3, 4.0),
                "fireball": (-0.3, 2.5), "the-log": (-0.3, 2.5)}


def _track_id(unit: dict) -> Optional[int]:
  for key in ("body", "bar1", "bar_level"):
    box = unit.get(key)
    if isinstance(box, dict) and box.get("id") is not None:
      return int(box["id"])
  return None


def _near(card: str, side: str, cell: Tuple[int, int], xy: Sequence[float], dt: float) -> bool:
  dx, dy = xy[0] - cell[0], xy[1] - cell[1]
  if card == "the-log":
    # rolls ~10 tiles away from the caster's side
    forward = -dy if side == "team" else dy
    return abs(dx) <= 3.0 and -1.5 <= forward <= 12.0
  radius = 2.5 if dt <= 1.2 else 4.0
  return math.hypot(dx, dy) <= radius


def deploy_event_metrics(events: Sequence[dict], frames: Sequence[dict], idx2unit: Dict[int, str]) -> dict:
  """``events``: replay plays (side, card, wall, cell); ``frames``: wall +
  fused ``units`` (cls, bel, xy).  For each event with detector labels:
  any unit near the cell, the right class near it, right class and side."""
  walls = [f["wall"] for f in frames]
  # first time each track id (body, else bar1) was seen: the confusion
  # matrix only counts tracks born after the deploy, i.e. the deployed unit
  first_seen: Dict[Tuple[str, int], float] = {}
  for f in frames:
    for u in f["units"]:
      tid = _track_id(u)
      if tid is not None:
        first_seen.setdefault((f.get("segment", ""), tid), f["wall"])
  per_side = {s: Counter() for s in ("team", "opponent")}
  per_card: Dict[str, Counter] = defaultdict(Counter)
  confusion: Dict[str, Counter] = defaultdict(Counter)
  matched_obs = {s: Counter() for s in ("team", "opponent")}
  latencies = []
  skipped = Counter()
  for e in events:
    card, side, cell = e["card"], e["side"], e.get("cell")
    expected = set(CARD_UNITS.get(card, ()))
    if not expected or cell is None:
      skipped[card] += 1
      continue
    want_bel = 0 if side == "team" else 1
    lo, hi = EVENT_WINDOW.get(card, EVENT_WINDOW["default"])
    i0 = bisect.bisect_left(walls, e["wall"] + lo)
    i1 = bisect.bisect_right(walls, e["wall"] + hi)
    near_any = class_ok = class_bel_ok = False
    near_classes = Counter()
    new_classes = Counter()
    first = None
    for f in frames[i0:i1]:
      dt = f["wall"] - e["wall"]
      for u in f["units"]:
        name = unit_name(idx2unit, u.get("cls"))
        if not is_field_unit(name) or u.get("xy") is None or not _near(card, side, cell, u["xy"], dt):
          continue
        near_any = True
        near_classes[name] += 1
        tid = _track_id(u)
        if tid is not None and first_seen.get((f.get("segment", ""), tid), -1e18) >= e["wall"] + lo:
          new_classes[name] += 1
        if name in expected:
          class_ok = True
          matched_obs[side]["obs"] += 1
          matched_obs[side]["bel_ok"] += u.get("bel") == want_bel
          if u.get("bel") == want_bel:
            class_bel_ok = True
            if first is None:
              first = max(0.0, dt)
    c = per_side[side]
    c["events"] += 1
    c["near_any"] += near_any
    c["class_ok"] += class_ok
    c["class_bel_ok"] += class_bel_ok
    pc = per_card[f"{side}:{card}"]
    pc["events"] += 1
    pc["class_bel_ok"] += class_bel_ok
    pc["class_ok"] += class_ok
    primary = CARD_UNITS[card][0]
    pool = new_classes if new_classes or first_seen else near_classes
    predicted = pool.most_common(1)[0][0] if pool else "none"
    if predicted in expected:
      predicted = primary
    confusion[primary][predicted] += 1
    if first is not None:
      latencies.append(first)
  out = {}
  for s, c in per_side.items():
    out[s] = {"events": c["events"], "near_any_recall": _rate(c["near_any"], c["events"]),
              "class_recall": _rate(c["class_ok"], c["events"]),
              "class_and_side_recall": _rate(c["class_bel_ok"], c["events"]),
              "side_accuracy_of_class_matched_obs": _rate(matched_obs[s]["bel_ok"], matched_obs[s]["obs"]),
              "class_matched_obs": matched_obs[s]["obs"]}
  out["first_correct_detection_s"] = _quantiles(latencies)
  out["per_card"] = {k: {"events": v["events"], "class_recall": _rate(v["class_ok"], v["events"]),
                         "class_and_side_recall": _rate(v["class_bel_ok"], v["events"])}
                     for k, v in sorted(per_card.items())}
  # rows: expected primary unit; columns: majority class of tracks born near
  # the cell after the deploy ('none' = no new track there)
  out["confusion_expected_vs_most_common_near"] = {k: dict(v.most_common(6)) for k, v in sorted(confusion.items())}
  out["events_without_detector_label"] = dict(skipped)
  return out


def deck_consistency(frames: Sequence[dict], idx2unit, team_deck: Sequence[str],
                     opponent_deck: Optional[Sequence[str]]) -> dict:
  """Dense weak labels on every fused field unit: a side-0 unit must be a unit
  of our deck; with a known opponent deck, side-1 likewise.  Classes that only
  one deck can produce identify the side (assuming the class is right)."""
  ours = deck_units(team_deck)
  theirs = deck_units(opponent_deck) if opponent_deck is not None else None
  c = Counter()
  bad = {0: Counter(), 1: Counter()}
  classes = {0: Counter(), 1: Counter()}
  for f in frames:
    for u in f["units"]:
      name = unit_name(idx2unit, u.get("cls"))
      bel = u.get("bel")
      if not is_field_unit(name) or bel not in (0, 1):
        continue
      classes[bel][name] += 1
      c[f"side{bel}_units"] += 1
      allowed = ours if bel == 0 else theirs
      if allowed is not None:
        c[f"side{bel}_judged"] += 1
        if name not in allowed:
          c[f"side{bel}_implausible"] += 1
          bad[bel][name] += 1
      if theirs is not None:
        only_ours, only_theirs = name in ours and name not in theirs, name in theirs and name not in ours
        if only_ours or only_theirs:
          c["side_identifiable"] += 1
          c["side_identifiable_ok"] += (bel == 0) == only_ours
          if only_ours:
            c["our_only_units"] += 1
            c["our_only_as_opponent"] += bel == 1
  out = {
    "side0_units": c["side0_units"], "side1_units": c["side1_units"],
    "side0_implausible_rate": _rate(c["side0_implausible"], c["side0_judged"]),
    "side1_implausible_rate": _rate(c["side1_implausible"], c["side1_judged"]),
    "side_accuracy_on_deck_identifiable_units": _rate(c["side_identifiable_ok"], c["side_identifiable"]),
    "deck_identifiable_units": c["side_identifiable"],
    "our_only_units_seen_as_opponent_rate": _rate(c["our_only_as_opponent"], c["our_only_units"]),
    "distinct_classes": {f"side{k}": len(v) for k, v in classes.items()},
    "top_implausible": {f"side{k}": dict(v.most_common(8)) for k, v in bad.items()},
  }
  return out


def track_stability(frames: Sequence[dict], idx2unit, min_obs: int = 3) -> dict:
  """Raw YOLO boxes [x1,y1,x2,y2,id,conf,cls,bel] grouped by track id."""
  tracks: Dict[Tuple[str, int], Counter] = defaultdict(Counter)
  bels: Dict[Tuple[str, int], Counter] = defaultdict(Counter)
  for f in frames:
    for b in f.get("raw_boxes", ()):
      name = unit_name(idx2unit, int(b[6]))
      if not is_field_unit(name):
        continue
      key = (f.get("segment", ""), int(b[4]))
      tracks[key][name] += 1
      bels[key][int(b[7])] += 1
  long = [k for k, v in tracks.items() if sum(v.values()) >= min_obs]
  changed = sum(len(tracks[k]) > 1 for k in long)
  minority = sum(sum(tracks[k].values()) - tracks[k].most_common(1)[0][1] for k in long)
  total = sum(sum(tracks[k].values()) for k in long)
  bel_changed = sum(len(bels[k]) > 1 for k in long)
  bel_minority = sum(sum(bels[k].values()) - bels[k].most_common(1)[0][1] for k in long)
  return {"tracks": len(long), "tracks_changing_class": changed, "tracks_changing_class_rate": _rate(changed, len(long)),
          "obs_disagreeing_with_track_majority_class": _rate(minority, total),
          "tracks_changing_side": bel_changed, "obs_disagreeing_with_track_majority_side": _rate(bel_minority, total)}


# ---- elixir and timer ---------------------------------------------------
def elixir_metrics(frames: Sequence[dict]) -> dict:
  """Each frame: ``elixir`` (perceived), ``game_time``, ``sim`` = simulated
  continuous elixir at offsets (-0.5, -0.25, 0, +0.25, +0.5) s.  Tolerant
  match: the perceived integer equals floor(sim) somewhere in that window
  (the replay/clock alignment is +-0.46 s at p90)."""
  c = Counter()
  for f in frames:
    period = "single" if f["game_time"] < 120 else "double"
    for key in (period, "all"):
      c[key + "_n"] += 1
    el = f.get("elixir")
    if el is None:
      for key in (period, "all"):
        c[key + "_unreadable"] += 1
      continue
    values = {math.floor(v + 1e-9) for v in f["sim"]}
    centre = math.floor(f["sim"][2] + 1e-9)
    for key in (period, "all"):
      c[key + "_ok"] += int(el) in values
      c[key + "_gross"] += abs(int(el) - centre) >= 2
  return {k: {"frames": c[k + "_n"], "consistent_rate": _rate(c[k + "_ok"], c[k + "_n"] - c[k + "_unreadable"]),
              "gross_error_rate(>=2)": _rate(c[k + "_gross"], c[k + "_n"] - c[k + "_unreadable"]),
              "unreadable_rate": _rate(c[k + "_unreadable"], c[k + "_n"])} for k in ("single", "double", "all")}


def timer_metrics(frames: Sequence[dict]) -> dict:
  """Each frame: OCR ``time`` and ``expected`` elapsed seconds (clock fit)."""
  c = Counter()
  wrong = []
  for f in frames:
    c["n"] += 1
    t = f.get("time")
    if t is None:
      c["unreadable"] += 1
      continue
    err = abs(t - f["expected"])
    c["ok"] += err <= 1.0
    if err > 2.0:
      c["wrong"] += 1
      if len(wrong) < 6:
        wrong.append({"wall": round(f["wall"], 2), "read": t, "expected": round(f["expected"], 2)})
  read = c["n"] - c["unreadable"]
  return {"frames": c["n"], "unreadable_rate": _rate(c["unreadable"], c["n"]), "correct_rate(<=1s)": _rate(c["ok"], read),
          "wrong_rate(>2s)": _rate(c["wrong"], read), "wrong_examples": wrong}


def stage_speed(frames: Sequence[dict]) -> dict:
  stages: Dict[str, List[float]] = defaultdict(list)
  for f in frames:
    if f.get("perception_ms") is not None:
      stages["total_perception"].append(f["perception_ms"])
    if f.get("sar_ms") is not None:
      stages["state_get_and_filter"].append(f["sar_ms"])
    for k, v in (f.get("stage_ms") or {}).items():
      stages[k].append(v)
  return {k: {"n": len(v), **_quantiles(v), "mean": round(sum(v) / len(v), 2)} for k, v in sorted(stages.items()) if v}


# ---- live run logs ------------------------------------------------------
LOG_PATTERNS = {
  "author_bel_correction": re.compile(r"Find id=\d+ has wrong bel"),
  "bar_body_class_mismatch": re.compile(r"don't have same class"),
  "bar_body_side_mismatch": re.compile(r"don't have same belong"),
  "duplicate_card_warning": re.compile(r"two same card"),
  "duplicate_card_is_corrector_sentinel": re.compile(r"two same card cannon in \['cannon', 'cannon', 'cannon', 'cannon', 'cannon'\]"),
  "tower_bar_misalign": re.compile(r"tower_bar and tower misalign"),
}


def live_run_metrics(events: Sequence[dict], log_text: str, idx_units_of_our_deck: Iterable[str]) -> dict:
  ours = set(idx_units_of_our_deck)
  kinds = [e.get("event") for e in events]
  last_tick = max((i for i, k in enumerate(kinds) if k == "decision_tick"), default=-1)
  skipped = Counter()
  for i, e in enumerate(events):
    if e.get("event") == "frame_skipped":
      where = "after_last_decision" if i > last_tick else "during_battle"
      reason = (e.get("card_correction") or {}).get("reason") or e.get("readiness_reason") or e.get("reason")
      skipped[(where, reason)] += 1
  ticks = [e for e in events if e.get("event") == "decision_tick"]
  tick_reasons = Counter((e.get("card_correction") or {}).get("reason") for e in ticks)
  perceived = len(ticks) + sum(skipped.values())
  # opponent-side raw detections (only side-1 boxes are logged per tick)
  by_track: Dict[int, Counter] = defaultdict(Counter)
  class_ticks = Counter()
  our_as_opp = Counter()
  for e in ticks:
    seen = set()
    for d in (e.get("opponent_perception") or {}).get("raw_detections", ()):
      name = d.get("name")
      if not is_field_unit(name):
        continue
      seen.add(name)
      if d.get("track_id") is not None:
        by_track[int(d["track_id"])][name] += 1
      if name in ours:
        our_as_opp[name] += 1
    class_ticks.update(seen)
  multi = [t for t, v in by_track.items() if sum(v.values()) >= 2]
  logs = {k: len(p.findall(log_text)) for k, p in LOG_PATTERNS.items()}
  return {
    "decision_ticks": len(ticks), "decision_card_reasons": dict(tick_reasons),
    "frames_perceived": perceived,
    "skipped": {f"{w}:{r}": n for (w, r), n in skipped.most_common()},
    "skipped_rate_of_perceived": _rate(sum(skipped.values()), perceived),
    "skipped_during_battle_rate": _rate(sum(n for (w, _), n in skipped.items() if w == "during_battle"), perceived),
    "opponent_raw_distinct_classes": len(class_ticks),
    "opponent_raw_rare_classes(<=2 ticks)": {k: v for k, v in class_ticks.items() if v <= 2},
    "our_deck_classes_as_opponent_raw_boxes": dict(our_as_opp),
    "opponent_tracks_seen_twice": len(multi),
    "opponent_tracks_changing_class": sum(len(by_track[t]) > 1 for t in multi),
    "log_warnings": logs,
  }


def verification_metrics(results: Sequence[dict]) -> dict:
  unusable_before, ms = [], []
  for r in results:
    frames = r.get("verification") or []
    k = next((i for i, v in enumerate(frames) if v.get("verification_usable")), None)
    if k is not None:
      unusable_before.append(k)
    if r.get("verification_ms") is not None:
      ms.append(r["verification_ms"])
  reasons = Counter()
  for r in results:
    for v in r.get("verification") or []:
      if not v.get("verification_usable"):
        reasons[(v.get("fast_hand_evidence") or {}).get("reason")] += 1
  return {"actions": len(results), "unusable_reads_before_first_usable": _quantiles(unusable_before),
          "verification_ms": _quantiles(ms), "unusable_reasons": dict(reasons)}
