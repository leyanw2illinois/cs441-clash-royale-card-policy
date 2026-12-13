#!/usr/bin/env python3
"""Offline perception benchmark: hand, arena units, elixir, timer, speed.

One command (offline; never connects to the phone, WDA or the network)::

  ~/venvs/katacr-mac/bin/python ios/perception_benchmark.py run \
      --output-dir ios/test_out/perception_20261108 --name BASELINE

``run`` = ``extract`` (only caches that do not exist yet) + ``evaluate``.
Heavy caches (decoded frames, per-frame records) live outside the synced
project folder, in ``--cache`` (default ``~/tools/KataCR-perception-cache/20261108``).
Splits are fixed in ``perception_truth.py``; ``evaluate`` reports dev and
holdout separately, and ``--split dev`` is what any tuning may look at.

Opt-in variants (default off, same inputs) are scored with ``--hand-variant``
and ``--unit-variant``; every report lists false accepts next to rejections.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

IOS = Path(__file__).resolve().parent
if str(IOS) not in sys.path:
  sys.path.insert(0, str(IOS))

import perception_truth as T  # noqa: E402
import perception_metrics as M  # noqa: E402

SCHEMA = "katacr.perception_benchmark/v1"


# ---- caches ---------------------------------------------------------------
def _read_jsonl(path: Path):
  rows = [json.loads(line) for line in path.open()]
  return rows[0]["meta"], rows[1:]


def hand_cache(cache: Path, family: str, name: str) -> Path:
  return cache / f"hand_{family}_{name}.jsonl"


def full_cache(cache: Path, name: str, family: str = "U") -> Path:
  return cache / f"full_{family}_{name}.jsonl"


def u_frames(game: T.UserGame, cache: Path, *, every: int, mjpeg_fps: float):
  import perception_extract as X
  src = T.U_SOURCES[game.source]
  w0, w1 = game.walls[0] - 0.05, game.walls[-1] + 0.05
  if src["kind"] == "video":
    return X.cached_frames(cache / src["cache"], w0, w1, every=every)
  return X.mjpeg_frames(src["dirs"], w0, w1, fps=mjpeg_fps)


L_KINDS = ("before", "between", "after")


def b_pair_ready(rec: str, live: Path) -> bool:
  """A recording/live-run pair exists and the live run finished."""
  return ((T.PHONE_DATA / rec / "frames.jsonl").exists() and (live / "events.jsonl").exists() and
          (live / "summary.json").exists() and
          json.loads((live / "summary.json").read_text()).get("finished_at") is not None)


def l_frames(run: str):
  """Saved live action screenshots; ``wall`` encodes action number + kind."""
  import cv2
  for path in sorted((T.TEST_OUT / run).glob("action_*/*.png")):
    kind = path.stem
    if kind not in L_KINDS:
      continue
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
      continue
    yield int(path.parent.name.split("_")[1]) + L_KINDS.index(kind) / 10.0, image


def l_hand_frames(run: str, rows: List[dict]) -> List[dict]:
  """Truth from the live verified deck cycle of each action: ``before`` =
  hand at the decision, ``after`` = confirmed rotated hand, ``between`` (card
  raised after the first tap) = pre-play hand, post-play hand also right."""
  out = []
  for r in rows:
    number, kind = int(r["wall"]), L_KINDS[int(round((r["wall"] % 1) * 10))]
    path = T.TEST_OUT / run / f"action_{number:03d}" / "result.json"
    if not path.exists():
      continue
    cycle = json.loads(path.read_text()).get("verified_deck_cycle") or {}
    begin, confirm = cycle.get("begin") or {}, cycle.get("confirmation") or {}
    pre = ["?"] + list(begin["hand"]) if begin.get("hand") else None
    post = ["?"] + list(confirm["hand"]) if confirm.get("hand") else None
    truth = post if kind == "after" else pre
    out.append({**r, "kind": kind, "truth": truth, "phase": "held" if kind == "between" else "steady",
                "truth_alt": [post] if kind == "between" else []})
  return out


def ensure_frame_cache(cache: Path, games: List[T.UserGame]) -> None:
  """Decode each HDR recording once (perception_frame_cache.py) if missing."""
  import perception_frame_cache as F
  for source, src in T.U_SOURCES.items():
    if src["kind"] != "video" or (cache / src["cache"] / "summary.json").exists():
      continue
    argv = ["--video", src["video"], "--sdr-white-nits", str(src["sdr_white_nits"]), "--out", str(cache / src["cache"])]
    for g in games:
      if g.source == source:
        argv += ["--windows", str(g.walls[0] - 3), str(g.walls[-1] + 3)]
    F.main(argv)


def extract(args) -> None:
  import perception_extract as X
  X.offline_environment()
  cache: Path = args.cache
  cache.mkdir(parents=True, exist_ok=True)
  games = T.load_user_games(with_sar=False)
  if "U" in args.family:
    ensure_frame_cache(cache, games)
  if args.pass_ == "hand":
    if "U" in args.family:
      for g in games:
        out = hand_cache(cache, "U", g.stem)
        if out.exists():
          continue
        t = time.time()
        n = X.run_hand(u_frames(g, cache, every=1, mjpeg_fps=5.0), out, {"family": "U", "game": g.stem})
        print(json.dumps({"hand_U": g.stem, "frames": n, "s": round(time.time() - t)}), flush=True)
    if "L" in args.family:
      for run in T.L_RUNS:
        out = hand_cache(cache, "L", run)
        if out.exists() or not (T.TEST_OUT / run).is_dir():
          continue
        n = X.run_hand(l_frames(run), out, {"family": "L", "run": run})
        print(json.dumps({"hand_L": run, "frames": n}), flush=True)
    if "B" in args.family:
      for rec, (_split, live) in T.B_PAIRS.items():
        out = hand_cache(cache, "B", rec)
        if out.exists() or not b_pair_ready(rec, live):
          continue
        t0, t1, _plays = T.load_bot_plays(live)
        t = time.time()
        n = X.run_hand(X.mjpeg_frames([str(T.PHONE_DATA / rec)], t0 - 1, t1 + 1, fps=1000.0), out,
                       {"family": "B", "recording": rec, "live_run": str(live)})
        print(json.dumps({"hand_B": rec, "frames": n, "s": round(time.time() - t)}), flush=True)
  if args.pass_ == "full":
    if "U" in args.family:
      todo = [g for g in games if not full_cache(cache, g.stem).exists()]
      for g in todo:   # one heavy job at a time
        t = time.time()
        n = X.run_full([(g.stem, u_frames(g, cache, every=2, mjpeg_fps=2.5))], full_cache(cache, g.stem),
                       {"family": "U", "game": g.stem, "cadence_hz": 2.5})
        print(json.dumps({"full_U": g.stem, "frames": n, "s": round(time.time() - t)}), flush=True)
    if "B" in args.family:
      for rec, (_split, live) in T.B_PAIRS.items():
        out = full_cache(cache, rec, "B")
        if out.exists() or not b_pair_ready(rec, live):
          continue
        t0, t1, _plays = T.load_bot_plays(live)
        t = time.time()
        n = X.run_full([(rec, X.mjpeg_frames([str(T.PHONE_DATA / rec)], t0 - 1, t1 + 1, fps=2.5))], out,
                       {"family": "B", "recording": rec, "live_run": str(live), "cadence_hz": 2.5})
        print(json.dumps({"full_B": rec, "frames": n, "s": round(time.time() - t)}), flush=True)


# ---- evaluation -------------------------------------------------------------
def _idx2unit():
  import training_camp_shadow as shadow
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.constants.label_list import idx2unit
  return {int(k): v for k, v in idx2unit.items()}


def u_hand_frames(game: T.UserGame, rows: List[dict]) -> List[dict]:
  team_walls = [p.wall for p in game.team_plays()]
  out = []
  for r in rows:
    if not (game.walls[0] - 0.1 <= r["wall"] <= game.walls[-1] + 0.1):
      continue
    phase = T.play_phase(r["wall"], team_walls)
    alt = []
    if phase == "held":     # the play registers soon: the post-play hand is also right
      nxt = min(w for w in team_walls if w >= r["wall"])
      alt.append(game.hand_at(nxt + 0.25, tolerance=0.3))
    elif phase == "refill":
      prev = max(w for w in team_walls if w <= r["wall"])
      alt.append(game.hand_at(prev - 0.25, tolerance=0.3))
    out.append({**r, "truth": game.hand_at(r["wall"]), "truth_alt": alt, "phase": phase})
  return out


def b_hand_frames(rows: List[dict], plays: List[T.BotPlay], t0: float, t1: float) -> List[dict]:
  """Interval truth: the majority strict read between two bot placements
  (only the bot plays these cards).  Phases: 'held' = 0.8 s before the
  placement (card selected), 'refill' = 1.5 s after it."""
  places = sorted(p.place_wall for p in plays)
  framed = []
  for r in rows:
    if not t0 <= r["wall"] <= t1:
      continue
    k = sum(1 for p in places if p <= r["wall"])
    nxt = places[k] if k < len(places) else None
    if k > 0 and r["wall"] - places[k - 1] < 1.5:
      phase = "refill"
    elif nxt is not None and nxt - r["wall"] <= 0.8:
      phase = "held"
    else:
      phase = "steady"
    framed.append({**r, "interval": k, "phase": phase})
  majority: Dict[int, List[str]] = {}
  for k in {f["interval"] for f in framed}:
    reads = Counter(tuple(f["cards"]) for f in framed
                    if f["interval"] == k and f["accepted"] and f["phase"] == "steady")
    if reads:
      majority[k] = list(reads.most_common(1)[0][0])
  for f in framed:
    k = f["interval"]
    f["truth"] = majority.get(k)
    # the placement time is estimated from the live log (~0.5 s jitter):
    # inside a transition both the pre- and the post-play hand are right
    if f["phase"] == "held":
      f["truth_alt"] = [majority.get(k + 1)]
    elif f["phase"] == "refill":
      f["truth_alt"] = [majority.get(k - 1)]
  return framed


def apply_hand_variant(name: str, frames: List[dict]) -> List[dict]:
  if name == "baseline":
    return frames
  import hand_variants as H
  return H.apply_variant(name, frames)


def apply_unit_variant(name: str, frames: List[dict], idx2unit, team_deck, own_plays=()) -> List[dict]:
  """``own_plays``: (card, cell, wall) of our side's plays -- what the live
  loop knows about its own executed actions (here from the replay)."""
  if name == "baseline":
    return frames
  import unit_postprocess as U
  return U.apply_variant(name, frames, idx2unit=idx2unit, team_deck=team_deck, own_plays=own_plays)


def evaluate(args) -> Dict[str, Any]:
  cache: Path = args.cache
  idx2unit = _idx2unit()
  games = [g for g in T.load_user_games(with_sar=False) if g.split in args.splits]
  result: Dict[str, Any] = {"schema": SCHEMA, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                            "phone_used": False, "splits": list(args.splits), "cache": str(cache),
                            "hand_variants": args.hand_variant, "unit_variants": args.unit_variant,
                            "live_gap_s": args.live_gap,
                            "split_definition": {"U": {k: v[0] for k, v in T.U_GAMES.items()},
                                                 "B": {k: v[0] for k, v in T.B_PAIRS.items()},
                                                 "L": T.L_RUNS}}
  # -- hand
  hand: Dict[str, Any] = {}
  for variant in args.hand_variant:
    for split in args.splits:
      u_all, plays_all = [], []
      for g in games:
        if g.split != split or not hand_cache(cache, "U", g.stem).exists():
          continue
        _, rows = _read_jsonl(hand_cache(cache, "U", g.stem))
        frames = apply_hand_variant(variant, u_hand_frames(g, rows))
        u_all += frames
        plays_all += [p.wall for p in g.team_plays()]
      b_all, b_plays = [], []
      for rec, (rsplit, live) in T.B_PAIRS.items():
        if rsplit != split or not hand_cache(cache, "B", rec).exists():
          continue
        _, rows = _read_jsonl(hand_cache(cache, "B", rec))
        t0, t1, plays = T.load_bot_plays(live)
        base = b_hand_frames(rows, plays, t0, t1)     # truth fixed from the baseline reader
        frames = apply_hand_variant(variant, base)
        b_all += frames
        b_plays += [p.place_wall for p in plays]
      l_all = []
      for run, rsplit in T.L_RUNS.items():
        if rsplit != split or not hand_cache(cache, "L", run).exists():
          continue
        _, rows = _read_jsonl(hand_cache(cache, "L", run))
        l_all += apply_hand_variant(variant, l_hand_frames(run, rows))
      hand[f"{variant}:{split}"] = {"user_games_U": M.hand_metrics(u_all, plays_all),
                                    "bot_recordings_B": M.hand_metrics(b_all, b_plays),
                                    "live_screenshots_L": M.hand_metrics(l_all)}
  result["hand"] = hand
  # -- units / elixir / timer / speed (full pass, user games)
  units: Dict[str, Any] = {}
  other: Dict[str, Any] = {}
  for split in args.splits:
    sgames = [g for g in games if g.split == split and full_cache(cache, g.stem).exists()]
    if not sgames:
      continue
    loaded = {g.stem: _read_jsonl(full_cache(cache, g.stem))[1] for g in sgames}
    if args.live_gap > 0:
      # live: no arena perception while our play is being confirmed
      for g in sgames:
        own = [p.wall for p in g.team_plays()]
        loaded[g.stem] = [r for r in loaded[g.stem]
                          if not any(0.0 < r["wall"] - w <= args.live_gap for w in own)]
    for variant in args.unit_variant:
      ev, dc, ts = [], [], []
      per_game = {}
      for g in sgames:
        frames = apply_unit_variant(variant, [r for r in loaded[g.stem] if "units" in r], idx2unit, g.team_deck,
                                    [(p.card, p.cell, p.wall) for p in g.team_plays()])
        events = [{"side": p.side, "card": p.card, "wall": p.wall, "cell": p.cell} for p in g.plays]
        per_game[g.stem] = {"deploy": M.deploy_event_metrics(events, frames, idx2unit),
                            "deck": M.deck_consistency(frames, idx2unit, g.team_deck, g.opponent_deck)}
        ev.append((events, frames))
        ts += frames
      # pooled deploy metrics: concatenate per game (walls never overlap)
      all_events = [e for evs, _ in ev for e in evs]
      all_frames = sorted((f for _, fr in ev for f in fr), key=lambda f: f["wall"])
      units[f"{variant}:{split}"] = {
        "deploy_events": M.deploy_event_metrics(all_events, all_frames, idx2unit),
        "deck_consistency": _pool_deck(per_game),
        "track_stability": M.track_stability(ts, idx2unit),
        "per_game": {k: {"team": v["deploy"]["team"], "opponent": v["deploy"]["opponent"],
                         "side_accuracy_on_deck_identifiable_units": v["deck"]["side_accuracy_on_deck_identifiable_units"],
                         "side0_implausible_rate": v["deck"]["side0_implausible_rate"],
                         "side1_implausible_rate": v["deck"]["side1_implausible_rate"],
                         "distinct_classes": v["deck"]["distinct_classes"]} for k, v in per_game.items()},
      }
    el, tm, sp = [], [], []
    for g in sgames:
      rows = [r for r in loaded[g.stem] if "units" in r and r["wall"] - g.offset >= 1.0]
      el += elixir_frames(g, rows)
      tm += [{"wall": r["wall"], "time": r.get("time"), "expected": T.expected_timer(r["wall"], g.offset)}
             for r in rows]
      sp += loaded[g.stem]
    other[split] = {
      "elixir": M.elixir_metrics(el),
      "timer": M.timer_metrics(tm),
      "speed_ms": M.stage_speed(sp),
      "frames": len(sp), "games": [g.stem for g in sgames],
    }
  result["units"] = units
  # bot recordings: only our own plays are known (card, cell, placement time)
  units_b: Dict[str, Any] = {}
  for split in args.splits:
    recs = [(rec, live) for rec, (s, live) in T.B_PAIRS.items()
            if s == split and full_cache(cache, rec, "B").exists()]
    if not recs:
      continue
    for variant in args.unit_variant:
      evs, frs, dcs = [], [], []
      for rec, live in recs:
        _, rows = _read_jsonl(full_cache(cache, rec, "B"))
        _, _, plays = T.load_bot_plays(live)
        plays = [p for p in plays if p.card and p.cell]
        frames = apply_unit_variant(variant, [r for r in rows if "units" in r], idx2unit, T.OUR_DECK,
                                    [(p.card, p.cell, p.place_wall) for p in plays])
        evs += [{"side": "team", "card": p.card, "wall": p.place_wall, "cell": p.cell} for p in plays]
        frs += frames
        dcs.append(M.deck_consistency(frames, idx2unit, T.OUR_DECK, None))
      frs.sort(key=lambda f: f["wall"])
      d = M.deploy_event_metrics(evs, frs, idx2unit)
      side0 = sum(x["side0_units"] for x in dcs)
      units_b[f"{variant}:{split}"] = {
        "team": d["team"], "per_card": {k: v for k, v in d["per_card"].items() if k.startswith("team:")},
        "side0_units": side0, "side1_units": sum(x["side1_units"] for x in dcs),
        "side0_implausible_rate(unit-weighted)": None if not side0 else round(
          sum((x["side0_implausible_rate"] or 0) * x["side0_units"] for x in dcs) / side0, 4),
        "track_stability": M.track_stability(frs, idx2unit),
      }
  result["units_bot_recordings"] = units_b
  result["elixir_timer_speed"] = other
  # -- live runs
  live = {}
  ours = T.deck_units(T.OUR_DECK)
  for run, split in T.L_RUNS.items():
    if split not in args.splits:
      continue
    d = T.TEST_OUT / run
    if not (d / "events.jsonl").exists():
      continue
    events = [json.loads(line) for line in (d / "events.jsonl").open()]
    log = (T.TEST_OUT / f"{run}.log").read_text(errors="replace") if (T.TEST_OUT / f"{run}.log").exists() else ""
    results = [json.loads(p.read_text()) for p in sorted(d.glob("action_*/result.json"))]
    live[run] = {"split": split, **M.live_run_metrics(events, log, ours), "verification": M.verification_metrics(results)}
  result["live_runs"] = live
  return result


ELIXIR_OFFSETS = (-0.5, -0.25, 0.0, 0.25, 0.5)
# Fitted on dev games only (exact-match grid over 5.5..6.5): the replay's
# tick 0 precedes the first visible elixir tick by about one regeneration.
ELIXIR_START = 6.0


def elixir_frames(game: T.UserGame, rows: List[dict]) -> List[dict]:
  grid = sorted({r["wall"] + d for r in rows for d in ELIXIR_OFFSETS})
  sim = dict(zip(grid, T.simulate_elixir(game.team_plays(), game.offset, grid, start_elixir=ELIXIR_START)))
  return [{"wall": r["wall"], "game_time": r["wall"] - game.offset, "elixir": r.get("elixir"),
           "sim": [sim[r["wall"] + d] for d in ELIXIR_OFFSETS]} for r in rows]


def _pool_deck(per_game: Dict[str, Any]) -> Dict[str, Any]:
  keys = ("side_accuracy_on_deck_identifiable_units", "side0_implausible_rate", "side1_implausible_rate",
          "our_only_units_seen_as_opponent_rate")
  out = {}
  weights = {k: v["deck"]["deck_identifiable_units"] for k, v in per_game.items()}
  for key in keys:
    vals = [(v["deck"][key], (v["deck"]["side0_units"] + v["deck"]["side1_units"])) for v in per_game.values()
            if v["deck"][key] is not None]
    tot = sum(w for _, w in vals)
    out[key + "(unit-weighted)"] = None if not tot else round(sum(a * w for a, w in vals) / tot, 4)
  out["deck_identifiable_units"] = sum(weights.values())
  out["top_implausible_side0"] = dict(sum((Counter(v["deck"]["top_implausible"]["side0"]) for v in per_game.values()), Counter()).most_common(10))
  out["top_implausible_side1"] = dict(sum((Counter(v["deck"]["top_implausible"]["side1"]) for v in per_game.values()), Counter()).most_common(10))
  return out


def main(argv=None) -> int:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = p.add_subparsers(dest="command", required=True)
  for name in ("extract", "evaluate", "run"):
    s = sub.add_parser(name)
    s.add_argument("--cache", type=Path, default=T.DEFAULT_CACHE)
    if name in ("extract", "run"):
      s.add_argument("--pass", dest="passes", choices=("hand", "full"), action="append")
      s.add_argument("--family", default="UBL", help="U user games, B bot recordings, L live screenshots")
    if name in ("evaluate", "run"):
      s.add_argument("--output-dir", type=Path, required=True)
      s.add_argument("--name", default="BASELINE")
      s.add_argument("--splits", nargs="+", default=["dev", "holdout"], choices=("dev", "holdout", "phone_ab"))
      s.add_argument("--hand-variant", nargs="+", default=["baseline"])
      s.add_argument("--unit-variant", nargs="+", default=["baseline"])
      s.add_argument("--live-gap", type=float, default=0.0,
                     help="drop arena frames this many seconds after each own play (live confirmation pause)")
  args = p.parse_args(argv)
  if args.command in ("extract", "run"):
    for pass_ in (args.passes or ["hand", "full"]):
      args.pass_ = pass_
      extract(args)
  if args.command in ("evaluate", "run"):
    result = evaluate(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / f"{args.name}.json"
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False, default=str))
    try:
      import perception_report
      (args.output_dir / f"{args.name}_REPORT.md").write_text(perception_report.render(result))
    except ModuleNotFoundError:
      pass
    print(json.dumps({"written": str(out)}))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
