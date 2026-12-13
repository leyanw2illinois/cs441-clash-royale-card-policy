"""Offline evaluation of ``spell_targeting`` (no phone, no network, no YOLO).

Reads the per-frame units the perception benchmark already extracted at the
live cadence (2.5 Hz; ``full_U_*`` user games, ``full_B_*`` bot recordings in
the local cache) and the replay / live-log plays.

  motion     enemy-unit position prediction error at 1-4 s (my tracker's
             velocity vs the detector's own ByteTrack id as the future truth)
  calibrate  spell timing: tap -> Fireball explosion / Log roll, from our own
             plays (bot taps are exact; replay times as a check)
  rule       for every Fireball / Log the human (U) or bot (B) threw: what the
             rule would do from the frame one tap-latency before the throw, the
             value the rule predicts for its cell and for the thrower's cell,
             and the value *realised* by each cell (enemy units actually inside
             the area at the measured impact time)

Splits are the benchmark's (dev used to choose, holdout / phone_ab reported).
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

IOS = Path(__file__).resolve().parent
sys.path.insert(0, str(IOS))

import numpy as np  # noqa: E402

import perception_truth as T  # noqa: E402
import spell_targeting as S  # noqa: E402

TAUS = (1.0, 2.0, 3.0, 4.0)


def _idx2unit():
  try:
    from katacr.constants.label_list import idx2unit
  except ModuleNotFoundError:     # author checkout is read, never modified
    sys.path.insert(0, "/Users/leyanwang/tools/KataCR")
    from katacr.constants.label_list import idx2unit
  return idx2unit


UNIT_VARIANT: Optional[str] = None   # set by --units: post-process units like the live switch


def load_frames(family: str, key: str, cache: Path, variant: Optional[str] = None) -> List[Dict[str, Any]]:
  path = cache / f"full_{family}_{key}.jsonl"
  rows = [json.loads(line) for line in path.open()][1:]
  rows = [r for r in rows if "units" in r]
  rows.sort(key=lambda r: r["wall"])
  variant = variant or UNIT_VARIANT
  if variant:
    import unit_postprocess as U
    if family == "U":
      g = [g for g in T.load_user_games(with_sar=False, splits=("dev", "holdout")) if g.stem == key][0]
      deck, plays = g.team_deck, [(p.card, p.cell, p.wall) for p in g.team_plays() if p.cell]
    else:
      _t0, _t1, bp = T.load_bot_plays(T.B_PAIRS[key][1])
      deck, plays = list(T.OUR_DECK), [(p.card, p.cell, p.place_wall) for p in bp if p.cell and p.card]
    rows = U.apply_variant(variant, rows, idx2unit=_idx2unit(), team_deck=deck, own_plays=plays)
  return rows


def games(splits: Sequence[str]) -> List[Tuple[str, str, str]]:
  """(family, key, split) of every game with extracted frames."""
  out = [("U", stem, split) for stem, (split, _src) in T.U_GAMES.items() if split in splits]
  out += [("B", key, split) for key, (split, _live) in T.B_PAIRS.items() if split in splits]
  return out


def uname(u, idx2unit) -> Optional[str]:
  return S.unit_name(u.get("cls"), idx2unit)


def body_id(u) -> Optional[int]:
  b = u.get("body")
  return None if not isinstance(b, dict) or b.get("id") is None else int(b["id"])


# ---- motion -----------------------------------------------------------------
def motion_errors(frames, idx2unit, models: Dict[str, S.MotionModel], taus=TAUS, tol=0.21):
  """{model: {tau: [errors]}} plus the same restricted to units that moved."""
  tracker = S.UnitTracker(idx2unit=idx2unit)
  walls = [f["wall"] for f in frames]
  by_frame_body = []
  for f in frames:
    m = {}
    for u in f["units"]:
      bid = body_id(u)
      if bid is not None and u.get("bel") == 1 and S.is_target(uname(u, idx2unit)):
        m[bid] = np.array(u["xy"], dtype=float)
    by_frame_body.append(m)
  err = {name: defaultdict(list) for name in models}
  moving = {name: defaultdict(list) for name in models}
  for i, f in enumerate(frames):
    assign = tracker.update(f["units"], f["wall"])
    for u, tid in zip(f["units"], assign):
      bid = body_id(u)
      if tid is None or bid is None or u.get("bel") != 1 or bid not in by_frame_body[i]:
        continue
      tr = tracker.tracks[tid]
      now_xy = by_frame_body[i][bid]
      for tau in taus:
        j = bisect.bisect_left(walls, f["wall"] + tau - tol)
        if j >= len(frames) or abs(walls[j] - (f["wall"] + tau)) > tol or bid not in by_frame_body[j]:
          continue
        truth = by_frame_body[j][bid]
        moved = float(np.hypot(*(truth - now_xy))) > 1.0
        for name, model in models.items():
          e = float(np.hypot(*(model.predict(tr, tau) - truth)))
          err[name][tau].append(e)
          if moved:
            moving[name][tau].append(e)
  return err, moving


def _q(v, q):
  if not v:
    return None
  v = sorted(v)
  return round(v[min(len(v) - 1, int(q * len(v)))], 3)


def cmd_motion(args):
  idx2unit = _idx2unit()
  models = {
    "static": S.MotionModel(kind="static"),
    "cv": S.MotionModel(kind="cv"),
    "cv_cap1.5": S.MotionModel(kind="cv_cap", cap_s=1.5),
    "cv_cap2": S.MotionModel(kind="cv_cap", cap_s=2.0),
    "cv_cap3": S.MotionModel(kind="cv_cap", cap_s=3.0),
    "cv_w0.8": S.MotionModel(kind="cv", window_s=0.8, min_span_s=0.4),
    "cv_w2": S.MotionModel(kind="cv", window_s=2.0),
  }
  report = {"schema": "katacr.spell_motion/v1", "phone_used": False, "splits": {}}
  for split in args.splits:
    agg = {n: defaultdict(list) for n in models}
    agg_m = {n: defaultdict(list) for n in models}
    for fam, key, _ in games([split]):
      frames = load_frames(fam, key, args.cache)
      e, m = motion_errors(frames, idx2unit, models)
      for n in models:
        for tau in TAUS:
          agg[n][tau] += e[n][tau]
          agg_m[n][tau] += m[n][tau]
    report["splits"][split] = {
      n: {str(tau): {"n": len(agg[n][tau]), "median": _q(agg[n][tau], .5), "p75": _q(agg[n][tau], .75), "p90": _q(agg[n][tau], .9),
                     "moving_n": len(agg_m[n][tau]), "moving_median": _q(agg_m[n][tau], .5),
                     "moving_p90": _q(agg_m[n][tau], .9)} for tau in TAUS}
      for n in models}
  args.output.write_text(json.dumps(report, indent=1))
  for split, rows in report["splits"].items():
    print("==", split)
    for n, r in rows.items():
      print(f"{n:10s}", "  ".join(f"{t}s med {r[t]['median']} p90 {r[t]['p90']} mv {r[t]['moving_median']}"
                                 for t in map(str, TAUS)))


# ---- spell timing -------------------------------------------------------------
def spell_detections(frames, cls_id, t0, lo, hi):
  out = []
  for f in frames:
    dt = f["wall"] - t0
    if lo <= dt <= hi:
      for b in f.get("raw_boxes", []):
        if int(b[6]) == cls_id:
          x = ((b[0] + b[2]) / 2 - 4) / (570 / 18)
          y = ((b[1] + b[3]) / 2 - 82) / (802 / 32)
          out.append((dt, x, y))
  return out


def own_spell_plays(fam, key) -> List[Tuple[str, float, Tuple[int, int]]]:
  """(card, tap wall, cell) of our own Fireball / Log plays."""
  if fam == "U":
    g = [g for g in T.load_user_games(with_sar=False, splits=("dev", "holdout")) if g.stem == key][0]
    return [(p.card, p.wall, p.cell) for p in g.team_plays() if p.card in S.SPELLS and p.cell]
  _split, live = T.B_PAIRS[key]
  _t0, _t1, plays = T.load_bot_plays(live)
  return [(p.card, p.place_wall, p.cell) for p in plays if p.card in S.SPELLS and p.cell]


def cmd_calibrate(args):
  _idx2unit()
  from katacr.constants.label_list import unit2idx
  fb_rows, log_rows = [], []
  for fam, key, split in games(args.splits):
    frames = load_frames(fam, key, args.cache)
    for card, wall, cell in own_spell_plays(fam, key):
      c = np.array(S.cell_to_xy(cell))
      if card == "fireball":
        det = spell_detections(frames, unit2idx["fireball"], wall, 1.2, 4.5)
        near = [d for d in det if math.hypot(d[1] - c[0], d[2] - c[1]) <= 1.5]
        if near:
          dist = math.hypot(c[0] - S.OWN_KING_XY[0], c[1] - S.OWN_KING_XY[1])
          fb_rows.append({"family": fam, "split": split, "key": key, "dist": round(dist, 2),
                          "first_near_target_s": round(near[0][0], 2)})
      else:
        det = spell_detections(frames, unit2idx["the-log"], wall, 0.0, 4.5)
        # rolling: in the deploy column, at least 1.5 tiles ahead of the deploy row
        roll = [d for d in det if abs(d[1] - c[0]) <= 1.5 and c[1] - d[2] >= 1.5]
        if len(roll) >= 2:
          a = np.array(roll)
          slope, icpt = np.polyfit(a[:, 0], a[:, 2], 1)
          log_rows.append({"family": fam, "split": split, "key": key, "n": len(roll),
                           "speed": round(-slope, 2),
                           "start_s": round((c[1] - icpt) / slope, 2) if slope < 0 else None})
  # Fireball: first sighting within 1.5 tiles of the target ~ impact + half a
  # frame interval; fit impact = delay + dist / speed with speed fixed (10 t/s)
  # and report the residual delay
  fb_delays = [r["first_near_target_s"] - r["dist"] / S.FIREBALL.speed - 0.2 for r in fb_rows]
  speeds = [r["speed"] for r in log_rows if r["n"] >= 3 and 1.5 <= r["speed"] <= 6]
  starts = [r["start_s"] for r in log_rows if r["n"] >= 3 and r["start_s"] is not None and 0 <= r["start_s"] <= 3]
  report = {"schema": "katacr.spell_timing/v1", "phone_used": False, "splits": list(args.splits),
            "fireball": {"n": len(fb_rows), "delay_after_flight_at_10_tiles_per_s":
                         {"median": _q(fb_delays, .5), "p25": _q(fb_delays, .25), "p75": _q(fb_delays, .75)},
                         "rows": fb_rows},
            "log": {"n": len(log_rows), "speed": {"median": _q(speeds, .5), "p25": _q(speeds, .25),
                                                   "p75": _q(speeds, .75), "n": len(speeds)},
                    "roll_start_s": {"median": _q(starts, .5), "p25": _q(starts, .25), "p75": _q(starts, .75),
                                     "n": len(starts)},
                    "rows": log_rows}}
  args.output.write_text(json.dumps(report, indent=1))
  print(json.dumps({k: (v if k != "fireball" and k != "log" else {kk: vv for kk, vv in v.items() if kk != "rows"})
                    for k, v in report.items()}, indent=1))


# ---- the rule against the throws that happened ------------------------------------
def realised_value(card: str, cell: Tuple[int, int], tap_wall: float, frames, walls, idx2unit,
                   enemy_side: int = 1) -> Optional[Dict[str, Any]]:
  """Elixir value of the enemy units / towers actually inside the spell when it
  landed (frames just before the measured impact; for the Log, the frames of
  the whole roll).  Uses the detector's units (same side convention as the
  policy) - an estimate, not ground truth."""
  spec = S.SPELLS[card]
  c = np.array(S.cell_to_xy(cell))
  if card == "fireball":
    t_imp = tap_wall + spec.deploy_delay_s + math.hypot(c[0] - S.OWN_KING_XY[0], c[1] - S.OWN_KING_XY[1]) / spec.speed
    j = bisect.bisect_right(walls, t_imp) - 1
    if j < 0 or t_imp - walls[j] > 0.45:
      return None
    hits, value = [], 0.0
    for u in frames[j]["units"]:
      name = uname(u, idx2unit)
      if u.get("bel") != enemy_side or u.get("xy") is None:
        continue
      xy = np.array(u["xy"], dtype=float)
      if name in S.TOWERS:
        r = S.KING_RADIUS if name == "king-tower" else S.TOWER_RADIUS
        if np.hypot(*(xy - c)) <= spec.radius + r:
          v = -S.KING_WAKE_PENALTY if name == "king-tower" else spec.tower_damage / S.PRINCESS_TOWER_HP * S.TOWER_ELIXIR_EQUIV
          value += v
          hits.append(name)
        continue
      if not S.is_target(name):
        continue
      hp, share, radius = S.unit_stats(name)
      if np.hypot(*(xy - c)) <= spec.radius + radius:
        value += share * min(1.0, spec.damage / hp)
        hits.append(name)
    return {"value": round(value, 3), "hits": hits, "impact_offset_s": round(t_imp - walls[j], 2)}
  # Log: sweep over the roll
  t0 = tap_wall + spec.deploy_delay_s
  t1 = t0 + spec.roll_range / spec.speed
  j0 = bisect.bisect_left(walls, t0)
  j1 = bisect.bisect_right(walls, t1)
  if j1 - j0 < 2:
    return None
  hit_ids, hits, value = set(), [], 0.0
  step = spec.speed * 0.45
  for j in range(j0, j1):
    front = c[1] - spec.speed * (walls[j] - t0)
    for u in frames[j]["units"]:
      name = uname(u, idx2unit)
      if u.get("bel") != enemy_side or u.get("xy") is None or not S.is_target(name):
        continue
      if S.base_name(name) in S.AIR_UNITS:
        continue
      bid = body_id(u)
      key = bid if bid is not None else (name, round(u["xy"][0]), round(u["xy"][1]))
      if key in hit_ids:
        continue
      hp, share, radius = S.unit_stats(name)
      if abs(u["xy"][0] - c[0]) <= spec.half_width + radius and abs(u["xy"][1] - front) <= spec.depth / 2 + radius + step / 2:
        hit_ids.add(key)
        value += share * min(1.0, spec.damage / hp)
        hits.append(name)
  return {"value": round(value, 3), "hits": hits}


def run_rule(fam, key, split, cache, idx2unit, motion: S.MotionModel, tap_latency: float,
             log_min_y: int, cards=("fireball", "the-log")) -> List[Dict[str, Any]]:
  frames = load_frames(fam, key, cache)
  walls = [f["wall"] for f in frames]
  plays = [p for p in own_spell_plays(fam, key) if p[0] in cards]
  tracker = S.UnitTracker(idx2unit=idx2unit)
  rows = []
  k = 0
  plays.sort(key=lambda p: p[1])
  pending = [(p[1] - tap_latency, p) for p in plays]
  for i, f in enumerate(frames):
    tracker.update(f["units"], f["wall"])
    nxt = walls[i + 1] if i + 1 < len(walls) else float("inf")
    while k < len(pending) and pending[k][0] < nxt:
      dec_wall, (card, tap_wall, cell) = pending[k]
      k += 1
      if dec_wall < f["wall"] - 0.6:     # no frame close enough before the decision
        continue
      towers = [u for u in f["units"] if uname(u, idx2unit) in S.TOWERS]
      min_y = log_min_y if card == "the-log" else 0
      d = S.decide(card, cell if cell[1] >= min_y else (cell[0], min_y), tracker.current(1), towers,
                   now=f["wall"], tap_in_s=tap_wall - f["wall"], idx2unit=idx2unit, motion=motion, min_y=min_y)
      row = {"family": fam, "key": key, "split": split, "card": card, "thrower_cell": list(cell),
             "decision_frame_age_s": round(tap_wall - f["wall"], 2), **d.as_dict()}
      row["realised_thrower"] = realised_value(card, tuple(cell), tap_wall, frames, walls, idx2unit)
      row["realised_rule"] = (realised_value(card, d.best_cell, tap_wall, frames, walls, idx2unit)
                              if d.best_cell != tuple(cell) else row["realised_thrower"])
      rows.append(row)
  return rows


def summarize_rule(rows):
  out = {}
  for card in ("fireball", "the-log"):
    r = [x for x in rows if x["card"] == card and x["realised_thrower"] and x["realised_rule"]]
    if not r:
      out[card] = {"n": 0}
      continue
    thr = [x["realised_thrower"]["value"] for x in r]
    rul = [x["realised_rule"]["value"] for x in r]
    refused = [x for x in r if x["action"] == "refuse"]
    kept = [x for x in r if x["action"] != "refuse"]
    out[card] = {
      "n": len(r),
      "actions": {a: sum(x["action"] == a for x in r) for a in ("keep", "move", "refuse")},
      "realised_value_thrower_cell": {"mean": round(st.mean(thr), 3), "share_ge_threshold":
                                      round(sum(v >= S.SPELLS[card].min_value for v in thr) / len(r), 3),
                                      "share_zero": round(sum(v <= 0 for v in thr) / len(r), 3)},
      "realised_value_rule_best_cell": {"mean": round(st.mean(rul), 3), "share_ge_threshold":
                                        round(sum(v >= S.SPELLS[card].min_value for v in rul) / len(r), 3),
                                        "share_zero": round(sum(v <= 0 for v in rul) / len(r), 3)},
      "rule_cell_better": sum(b > a + 1e-9 for a, b in zip(thr, rul)),
      "rule_cell_worse": sum(b < a - 1e-9 for a, b in zip(thr, rul)),
      "refused": {"n": len(refused),
                  "thrower_realised_mean": round(st.mean([x["realised_thrower"]["value"] for x in refused]), 3)
                  if refused else None},
      "not_refused": {"n": len(kept),
                      "thrower_realised_mean": round(st.mean([x["realised_thrower"]["value"] for x in kept]), 3)
                      if kept else None,
                      "rule_cell_realised_mean": round(st.mean([(x["realised_rule"] if x["action"] == "move"
                                                                  else x["realised_thrower"])["value"]
                                                                 for x in kept]), 3) if kept else None},
      "predicted_vs_realised_rule_cell": {
        "corr": _corr([x["best_value"] for x in r], rul)},
    }
  return out


def _corr(a, b):
  if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
    return None
  return round(float(np.corrcoef(a, b)[0, 1]), 3)


def cmd_rule(args):
  global UNIT_VARIANT
  UNIT_VARIANT = None if args.units == "raw" else args.units
  idx2unit = _idx2unit()
  motion = S.DEFAULT_MOTION if args.motion == S.DEFAULT_MOTION.kind else S.MotionModel(kind=args.motion)
  report = {"schema": "katacr.spell_rule_eval/v1", "phone_used": False, "motion": motion.__dict__, "units": args.units,
            "tap_latency_s": args.tap_latency, "log_min_y": args.log_min_y,
            "spells": {c: s.__dict__ for c, s in S.SPELLS.items()}, "splits": {}, "rows": []}
  for split in args.splits:
    rows = []
    for fam, key, _ in games([split]):
      rows += run_rule(fam, key, split, args.cache, idx2unit, motion, args.tap_latency, args.log_min_y)
    report["splits"][split] = summarize_rule(rows)
    report["rows"] += rows
  args.output.write_text(json.dumps(report, indent=1))
  print(json.dumps(report["splits"], indent=1))


# ---- every decision frame: does "predicted >= threshold" mean a good throw? ----
def frame_targets(frame, idx2unit, spec: S.SpellSpec, enemy_side: int = 1):
  """Enemy units / towers in one frame: (key, xy, value, radius)."""
  out = []
  for k, u in enumerate(frame["units"]):
    name = uname(u, idx2unit)
    if u.get("bel") != enemy_side or u.get("xy") is None or name is None:
      continue
    xy = np.array(u["xy"], dtype=float)
    if name in S.TOWERS:
      if name == "king-tower":
        if spec.radius > 0:
          out.append((("tower", name), xy, -S.KING_WAKE_PENALTY, S.KING_RADIUS))
      else:
        out.append((("tower", round(float(xy[0]))), xy, spec.tower_damage / S.PRINCESS_TOWER_HP * S.TOWER_ELIXIR_EQUIV,
                    S.TOWER_RADIUS))
      continue
    if not S.is_target(name) or (S.base_name(name) in S.AIR_UNITS and not spec.hits_air):
      continue
    hp, share, radius = S.unit_stats(name)
    bid = body_id(u)
    key = ("id", bid) if bid is not None else ("pos", name, round(xy[0]), round(xy[1]))
    out.append((key, xy, share * min(1.0, spec.damage / hp), radius))
  return out


def realised_all_cells(card: str, cells: np.ndarray, tap_wall: float, frames, walls, idx2unit
                       ) -> Optional[np.ndarray]:
  """Value each cell would have realised (detections at the measured impact
  time; for the Log every frame of the roll).  NaN where no frame is close."""
  spec = S.SPELLS[card]
  centres = cells + np.array(S.CELL_TO_XY)
  walls_a = np.asarray(walls)
  out = np.full(len(cells), np.nan)
  if spec.radius > 0:
    t_imp = tap_wall + spec.deploy_delay_s + np.hypot(centres[:, 0] - S.OWN_KING_XY[0],
                                                      centres[:, 1] - S.OWN_KING_XY[1]) / spec.speed
    j = np.searchsorted(walls_a, t_imp, side="right") - 1
    valid = (j >= 0) & (t_imp - walls_a[np.maximum(j, 0)] <= 0.45)
    for jj in np.unique(j[valid]):
      sel = valid & (j == jj)
      v = np.zeros(int(sel.sum()))
      for _key, xy, val, r in frame_targets(frames[int(jj)], idx2unit, spec):
        v += val * (np.hypot(centres[sel, 0] - xy[0], centres[sel, 1] - xy[1]) <= spec.radius + r)
      out[sel] = v
    return out
  t0 = tap_wall + spec.deploy_delay_s
  t1 = t0 + spec.roll_range / spec.speed
  js = [j for j in range(bisect.bisect_left(walls, t0), bisect.bisect_right(walls, t1))]
  if len(js) < 2 or walls[js[-1]] < t1 - 0.6:
    return None
  step = spec.speed * float(np.median(np.diff(walls_a[js])))
  hit: Dict[Any, np.ndarray] = {}
  value: Dict[Any, float] = {}
  for j in js:
    front = centres[:, 1] - spec.speed * (walls[j] - t0)
    for key, xy, val, r in frame_targets(frames[j], idx2unit, spec):
      if key[0] == "tower":
        m = (np.abs(centres[:, 0] - xy[0]) <= spec.half_width + r) & (np.abs(xy[1] - front) <= r + step / 2)
      else:
        m = (np.abs(centres[:, 0] - xy[0]) <= spec.half_width + r) & \
            (np.abs(xy[1] - front) <= spec.depth / 2 + r + step / 2)
      hit[key] = hit.get(key, np.zeros(len(cells), bool)) | m
      value[key] = val
  out[:] = 0.0
  for key, m in hit.items():
    out += value[key] * m
  return out


FRAME_MODELS = {
  "static": (S.MotionModel(kind="static"), S.MIN_TRACK_POINTS),
  "cv_cap3": (S.DEFAULT_MOTION, S.MIN_TRACK_POINTS),
  "cv_cap3_any_track": (S.DEFAULT_MOTION, 1),
  "cv_cap3_track3": (S.DEFAULT_MOTION, 3),
}
SWEEP = {"fireball": (2.0, 2.5, 3.0, 3.5, 4.0), "the-log": (0.5, 0.75, 1.0, 1.5, 2.0)}


def frame_rows(fam, key, split, cache, idx2unit, tap_latency, log_min_y, stride, models=FRAME_MODELS):
  frames = load_frames(fam, key, cache)
  walls = [f["wall"] for f in frames]
  tracker = S.UnitTracker(idx2unit=idx2unit)
  rows = []
  for i, f in enumerate(frames):
    tracker.update(f["units"], f["wall"])
    if not f.get("ready") or i % stride:
      continue
    tap = f["wall"] + tap_latency
    if tap + 5.0 > walls[-1]:
      break
    towers = [u for u in f["units"] if uname(u, idx2unit) in S.TOWERS]
    for card in ("fireball", "the-log"):
      min_y = log_min_y if card == "the-log" else 0
      cells = S.candidate_cells(S.SPELLS[card], min_y=min_y)
      real = realised_all_cells(card, cells, tap, frames, walls, idx2unit)
      if real is None or np.isnan(real).all():
        continue
      row = {"family": fam, "key": key, "split": split, "wall": f["wall"], "card": card,
             "oracle": float(np.nanmax(real)), "models": {}}
      for name, (model, min_points) in models.items():
        c2, vals, nt = S.cell_values(card, tracker.current(1), towers, now=f["wall"], tap_in_s=tap_latency,
                                     idx2unit=idx2unit, motion=model, min_y=min_y, min_points=min_points)
        b = int(np.argmax(vals))
        if np.isnan(real[b]):
          continue
        row["models"][name] = {"pred": round(float(vals[b]), 3), "real": round(float(real[b]), 3),
                               "cell": [int(c2[b, 0]), int(c2[b, 1])], "targets": nt}
      rows.append(row)
  return rows


def summarize_frames(rows, card):
  spec = S.SPELLS[card]
  out = {}
  rows = [r for r in rows if r["card"] == card]
  opp = [r for r in rows if r["oracle"] >= spec.cost]
  out["frames"] = len(rows)
  out["frames_with_opportunity_ge_cost"] = len(opp)
  for name in FRAME_MODELS:
    rs = [r for r in rows if name in r["models"]]
    m = {"frames": len(rs), "thresholds": {}}
    for thr in SWEEP[card]:
      acc = [r["models"][name] for r in rs if r["models"][name]["pred"] >= thr]
      opp_m = [r for r in opp if name in r["models"]]
      rec = sum(r["models"][name]["pred"] >= thr for r in opp_m)
      m["thresholds"][str(thr)] = {
        "accepted": len(acc),
        "realised_mean": round(st.mean([a["real"] for a in acc]), 3) if acc else None,
        "share_realised_ge_cost": round(sum(a["real"] >= spec.cost for a in acc) / len(acc), 3) if acc else None,
        "share_realised_ge_half_cost": round(sum(a["real"] >= spec.cost / 2 for a in acc) / len(acc), 3) if acc else None,
        "false_accept_share_realised_lt_1": round(sum(a["real"] < 1.0 for a in acc) / len(acc), 3) if acc else None,
        "opportunities_taken": f"{rec}/{len(opp_m)}",
      }
    bins = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 6), (6, 99)]
    m["calibration"] = {f"{a}-{b}": {"n": len(x), "realised_mean": round(st.mean(x), 3) if x else None}
                        for a, b in bins
                        for x in [[r["models"][name]["real"] for r in rs if a <= r["models"][name]["pred"] < b]]}
    out[name] = m
  return out


def cmd_frames(args):
  global UNIT_VARIANT
  UNIT_VARIANT = None if args.units == "raw" else args.units
  if args.sigma0 is not None or args.sigma1 is not None:
    import dataclasses
    for name, (model, mp) in list(FRAME_MODELS.items()):
      if model.kind != "static":
        FRAME_MODELS[name] = (dataclasses.replace(model, sigma0=args.sigma0 if args.sigma0 is not None else model.sigma0,
                                                  sigma1=args.sigma1 if args.sigma1 is not None else model.sigma1), mp)
  idx2unit = _idx2unit()
  report = {"schema": "katacr.spell_frames_eval/v1", "phone_used": False, "tap_latency_s": args.tap_latency,
            "units": args.units,
            "log_min_y": args.log_min_y, "stride": args.stride,
            "models": {k: {"motion": v[0].__dict__, "min_track_points": v[1]} for k, v in FRAME_MODELS.items()},
            "spells": {c: s.__dict__ for c, s in S.SPELLS.items()}, "splits": {}}
  all_rows = []
  for split in args.splits:
    rows = []
    for fam, key, _ in games([split]):
      rows += frame_rows(fam, key, split, args.cache, idx2unit, args.tap_latency, args.log_min_y, args.stride)
      print(split, key, len(rows), flush=True)
    report["splits"][split] = {card: summarize_frames(rows, card) for card in ("fireball", "the-log")}
    all_rows += rows
  args.output.write_text(json.dumps(report, indent=1))
  if args.rows:
    args.rows.write_text("\n".join(json.dumps(r) for r in all_rows))


# ---- the bot's own Fireball / Log picks in the recorded live games ------------------
def policy_rows(key, split, cache, idx2unit, tap_latency, log_min_y):
  _split, live = T.B_PAIRS[key]
  frames = load_frames("B", key, cache)
  walls = [f["wall"] for f in frames]
  ticks = []
  for line in (live / "events.jsonl").open():
    e = json.loads(line)
    if e.get("event") != "decision_tick" or not e.get("raw_candidate") or not e.get("captured_at"):
      continue
    cand = e.get("effective_candidate") or e["raw_candidate"]
    card = T.base_card(e["cards"][int(cand["slot"])])
    if card in S.SPELLS:
      ticks.append((T.iso(e["captured_at"]), card, (int(cand["x"]), int(cand["y"])), e.get("candidate_rejected"),
                    int(cand.get("delay", 0))))
  ticks.sort()
  tracker = S.UnitTracker(idx2unit=idx2unit)
  rows, k = [], 0
  for i, f in enumerate(frames):
    tracker.update(f["units"], f["wall"])
    nxt = walls[i + 1] if i + 1 < len(walls) else float("inf")
    while k < len(ticks) and ticks[k][0] < nxt:
      t, card, cell, rejected, delay = ticks[k]
      k += 1
      if t < f["wall"] - 0.6:
        continue
      towers = [u for u in f["units"] if uname(u, idx2unit) in S.TOWERS]
      min_y = log_min_y if card == "the-log" else 0
      tap = t + tap_latency
      legal = cell[1] >= min_y
      d = S.decide(card, cell if legal else (cell[0], min_y), tracker.current(1), towers, now=f["wall"],
                   tap_in_s=tap - f["wall"], idx2unit=idx2unit, min_y=min_y)
      row = {"key": key, "split": split, "card": card, "policy_cell": list(cell), "policy_cell_legal": legal,
             "live_rejected": rejected, "predicted_delay": delay, **d.as_dict()}
      row["realised_policy"] = realised_value(card, cell, tap, frames, walls, idx2unit)
      row["realised_rule"] = realised_value(card, d.best_cell, tap, frames, walls, idx2unit)
      rows.append(row)
  return rows


def cmd_policy(args):
  global UNIT_VARIANT
  UNIT_VARIANT = None if args.units == "raw" else args.units
  idx2unit = _idx2unit()
  rows = []
  for _fam, key, split in [g for g in games(args.splits) if g[0] == "B"]:
    rows += policy_rows(key, split, args.cache, idx2unit, args.tap_latency, args.log_min_y)
  summary = {}
  for card in ("fireball", "the-log"):
    r = [x for x in rows if x["card"] == card and x["realised_policy"] and x["realised_rule"]]
    acted = [x for x in r if x["action"] != "refuse"]
    summary[card] = {
      "ticks": len([x for x in rows if x["card"] == card]), "scored": len(r),
      "actions": {a: sum(x["action"] == a for x in r) for a in ("keep", "move", "refuse")},
      "policy_cell_realised_mean": round(st.mean([x["realised_policy"]["value"] for x in r]), 3) if r else None,
      "refused_policy_cell_realised_mean": round(st.mean([x["realised_policy"]["value"] for x in r
                                                          if x["action"] == "refuse"]), 3)
      if any(x["action"] == "refuse" for x in r) else None,
      "acted_policy_cell_realised_mean": round(st.mean([x["realised_policy"]["value"] for x in acted]), 3) if acted else None,
      "acted_rule_cell_realised_mean": round(st.mean([x["realised_rule"]["value"] for x in acted]), 3) if acted else None,
    }
  report = {"schema": "katacr.spell_policy_ticks/v1", "phone_used": False, "units": args.units,
            "tap_latency_s": args.tap_latency, "summary": summary, "rows": rows}
  args.output.write_text(json.dumps(report, indent=1))
  print(json.dumps(summary, indent=1))


def main(argv=None):
  import perception_extract as X
  X.offline_environment()          # no network / device access from here on
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = p.add_subparsers(dest="cmd", required=True)
  for name in ("motion", "calibrate", "rule", "frames", "policy"):
    q = sub.add_parser(name)
    q.add_argument("--cache", type=Path, default=T.DEFAULT_CACHE)
    q.add_argument("--splits", nargs="+", default=["dev"])
    q.add_argument("--output", type=Path, required=True)
    if name == "policy":
      q.add_argument("--tap-latency", type=float, default=S.TAP_LATENCY_S)
      q.add_argument("--log-min-y", type=int, default=17)
      q.add_argument("--units", default="anchor_deck", choices=("raw", "anchor_deck"))
    if name == "rule":
      q.add_argument("--motion", default="cv_cap", choices=S.MOTION_MODELS)
      q.add_argument("--tap-latency", type=float, default=S.TAP_LATENCY_S)
      q.add_argument("--log-min-y", type=int, default=17)
      q.add_argument("--units", default="anchor_deck", choices=("raw", "anchor_deck"))
    if name == "frames":
      q.add_argument("--tap-latency", type=float, default=S.TAP_LATENCY_S)
      q.add_argument("--log-min-y", type=int, default=17)
      q.add_argument("--stride", type=int, default=1)
      q.add_argument("--rows", type=Path)
      q.add_argument("--units", default="anchor_deck", choices=("raw", "anchor_deck"))
      q.add_argument("--sigma0", type=float)
      q.add_argument("--sigma1", type=float)
  args = p.parse_args(argv)
  {"motion": cmd_motion, "calibrate": cmd_calibrate, "rule": cmd_rule, "frames": cmd_frames,
   "policy": cmd_policy}[args.cmd](args)


if __name__ == "__main__":
  main()
