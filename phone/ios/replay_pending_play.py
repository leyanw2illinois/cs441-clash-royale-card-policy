"""Offline replay of the non-blocking play confirmation (stage 2, step f).  No phone, no network.

Real ``KnownDeckCardCorrector.process_part3`` (pending branch included) + real ``VerifiedDeckCycle``
+ real ``PendingPlayTracker`` through ``PendingPlayCoordinator`` on recorded frames.

Inputs (all produced in stage 1, see ``analysis_play_lock_20261115/``):
  * paired recordings / live runs (``rec_common.PAIRS``), cached elixir OCR ``rec_reads/*.jsonl``;
  * ``between_reads_night_20261114.jsonl`` (elixir of before/between frames), ``plays.jsonl`` (logged reads);
  * ``runs_index.json`` (the 10 historical unconfirmed executions).

Classifier probabilities and timer OCR of each frame are computed once with the real models and cached
in ``stage2/cache/`` (the corrector's own ``_card_probabilities`` / ``_cost_probabilities`` are memoised
per frame; everything after them, i.e. ``process_part3`` itself, runs live for every context).

Harness-only simplifications (stated in the report): no ``BattleContinuityGuard`` (recordings have no
baseline); the verified cycle is seeded directly from the logged pre-play hand (live: strict reads);
recorder arrival time is used as capture time.

    python replay_pending_play.py precompute | positives | negatives | scan | logs_elixir | demo | unconfirmed | all
"""

from __future__ import annotations

import bisect
import json
import math
import pickle
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

IOS = Path(__file__).resolve().parent
ANALYSIS = IOS / "analysis_play_lock_20261115"
STAGE2 = ANALYSIS / "stage2"
CACHE = STAGE2 / "cache"
for path in (str(IOS), str(ANALYSIS)):
  if path not in sys.path:
    sys.path.insert(0, path)

import pending_play as pp                                   # noqa: E402
from pending_play_coordinator import PendingPlayCoordinator  # noqa: E402
from rec_common import PAIRS, REC_ROOT, COSTS, Recording, plays_of, live_rows, iso  # noqa: E402

TICK_PERIOD = 0.55
TICK_OFFSETS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
TICK_TOLERANCE = 0.25
DEADLINE_FRAME_ID = 10 ** 9


# ------------------------------------------------------------------ models + cache
class Reader:
  """Real corrector / OCR with a per-frame memo of the classifier probabilities and timer."""

  def __init__(self):
    from hand_reader import HandReader
    hand = HandReader()                                     # offline(): sockets refused, CPU JAX
    self.shadow = hand.shadow
    self.corrector = hand.corrector
    self.ocr = hand.ocr
    self.process_part = hand.process_part
    self.cache: Dict[Any, Dict[str, Any]] = {}
    self.dirty = set()
    self.current = None
    original_card, original_cost = self.corrector._card_probabilities, self.corrector._cost_probabilities

    def card(part3, pil):
      entry = self.cache[self.current]
      if "card" not in entry:
        entry["card"] = original_card(part3, pil)
      return entry["card"]

    def cost(part3, pil):
      entry = self.cache[self.current]
      if "cost" not in entry:
        entry["cost"] = original_cost(part3, pil)
      return entry["cost"]
    self.corrector._card_probabilities = card
    self.corrector._cost_probabilities = cost
    import training_camp_live as live
    self.similarity = live.ResidentBattleLoop._hand_art_similarity

  def load_cache(self, name: str) -> None:
    path = CACHE / f"{name}.pkl"
    if path.exists():
      with path.open("rb") as fh:
        self.cache.update(pickle.load(fh))

  def save_cache(self, name: str) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    keys = [key for key in self.cache if key[0] == name]
    with (CACHE / f"{name}.pkl").open("wb") as fh:
      pickle.dump({key: self.cache[key] for key in keys}, fh)

  def ensure(self, key, image, *, need_elixir: bool) -> Dict[str, Any]:
    entry = self.cache.setdefault(key, {})
    part3 = None
    if "card" not in entry or "cost" not in entry or "timer" not in entry or (need_elixir and "elixir" not in entry):
      part3 = self.process_part(image, 3)
      self.current = key
      if "card" not in entry:
        self.corrector._card_probabilities(part3, False)
      if "cost" not in entry:
        self.corrector._cost_probabilities(part3, False)
      if "timer" not in entry:
        try:
          entry["timer"] = self.ocr.process_part1(self.process_part(image, 1), pil=False)
        except Exception:
          entry["timer"] = None
      if need_elixir and "elixir" not in entry:
        try:
          entry["elixir"] = self.ocr.process_part3_elixir(part3, pil=False)
        except Exception:
          entry["elixir"] = None
      self.dirty.add(key[0])
    return entry

  def perceive(self, key, image, *, elixir="cached") -> Dict[str, Any]:
    """What the live tick would see: timer OCR, hand via the real process_part3, elixir OCR."""
    entry = self.ensure(key, image, need_elixir=elixir == "cached")
    self.current = key
    cards = self.corrector.process_part3(None, pil=False)
    return {"time": entry["timer"], "elixir": entry.get("elixir") if elixir == "cached" else elixir,
            "cards": list(cards), "card_correction": dict(self.corrector.last_diagnostics)}


def seed_cycle(cycle, pre_cards, queue_rest=(None, None, None)):
  """Harness only: the verified memory the live cycle would hold before this play."""
  cycle.hand = tuple(pre_cards[1:])
  cycle.queue = (pre_cards[0], *queue_rest)
  cycle.last_frame_id = None


def new_coordinator(reader: Reader, episode: str, ratio: str, pre_cards, queue_rest=(None, None, None)):
  corrector = reader.corrector
  corrector.reset_verified_cycle(episode)
  corrector.set_expected_hand(None)
  seed_cycle(corrector.verified_cycle, pre_cards, queue_rest)
  return PendingPlayCoordinator(corrector, episode_id=episode, similarity_fn=reader.similarity, ratio=ratio)


def feed(reader: Reader, coord: PendingPlayCoordinator, key, frame_id, captured, image, *, elixir="cached"):
  coord.prepare_frame(image, frame_id)
  try:
    info = reader.perceive(key, image, elixir=elixir)
  finally:
    coord.finish_frame()
  read = coord.evidence(frame_id, captured, info)
  usable = coord.tick_usable(read, info)
  out = coord.observe(read)
  return info, read, usable, out


def deadline_frame(coord, captured):
  return coord.observe(pp.EvidenceRead(frame_id=DEADLINE_FRAME_ID, captured=captured))


# ------------------------------------------------------------------ data
def recording_reads(name):
  path = ANALYSIS / "rec_reads" / f"{name}.jsonl"
  return [json.loads(line) for line in path.open()] if path.exists() else []


def load_recording(reader: Reader, name: str, reads=None) -> None:
  """Cache of this recording plus the stage-1 elixir OCR of each frame (rec_reads)."""
  reader.load_cache(name)
  for row in (reads if reads is not None else recording_reads(name)):
    reader.cache.setdefault((name, row["i"]), {}).setdefault("elixir", row.get("elixir"))


def pairs():
  for rec_dir, run_dir, note in PAIRS:
    reads = recording_reads(rec_dir.name)
    if reads:
      yield rec_dir, run_dir, note, reads


def gesture_times(play):
  end = play["tap2_done"]
  start = min(max(play["tap1_start_est"], play["t_src"] + 0.01), play["tap2_start"])
  return start, end


def precompute(reader: Reader):
  import time
  for rec_dir, _run_dir, _note, reads in pairs():
    name = rec_dir.name
    load_recording(reader, name, reads)
    rec = Recording(rec_dir)
    started, n = time.time(), 0
    for row in reads:
      key = (name, row["i"])
      entry = reader.cache.setdefault(key, {})
      entry.setdefault("elixir", row.get("elixir"))
      if "card" in entry and "timer" in entry:
        continue
      reader.ensure(key, rec.image(row["i"]), need_elixir=False)
      n += 1
      if n % 500 == 0:
        print(name, n, round(time.time() - started, 1), flush=True)
    reader.save_cache(name)
    print("cached", name, len(reads), "frames,", n, "new,", round(time.time() - started, 1), "s", flush=True)


# ------------------------------------------------------------------ positives
def replay_play(reader, rec, name, ratio, play, indices, *, label):
  pre = play["pre_cards"]
  coord = new_coordinator(reader, f"replay-{name}-{play['frame_id']}-{label}", ratio, pre)
  start, end = gesture_times(play)
  i0 = min(bisect.bisect_left(rec.pts, play["t_src"]), len(rec.pts) - 1)
  coord.register_play(action_id="p", slot=play["slot"], card=play["card"], cost=play["cost"], pre_cards=pre,
                      pre_elixir=int(play["pre_elixir"]), decision_image=rec.image(i0), decision_frame_id=i0,
                      decision_captured=play["t_src"], decision_game_time=int(play["game_time"]),
                      gesture_start=start, gesture_end=end, expected_new_cost=COSTS[pre[0]])
  result = {"accepted_ms": None, "settled_ms": None, "failed": None, "cycle_confirmed": False, "reads": 0,
            "usable_ticks": 0, "accept_elixir": None, "events": []}
  for i in indices:
    if rec.pts[i] <= start or i <= i0:
      continue
    was_sent = coord.tracker.get("p").state == pp.STATE_SENT
    _info, read, usable, out = feed(reader, coord, (name, i), i, rec.pts[i], rec.image(i))
    # --pipelined-plays: could a second play go on this tick while this one is still SENT (slot EMPTY + elixir drop)?
    # (the harness seeds no queue[1], so the "projected Next known" part of tick usability is not modelled here;
    # the elixir plausibility part is)
    if (was_sent and coord.tracker.tick_elixir_plausible(read)[0] and result.get("pipelined_rule_ms") is None and
        pp.PendingPlayTracker.sent_play_rule(coord.tracker.get("p"), read)[0]):
      result["pipelined_rule_ms"] = (rec.pts[i] - end) * 1000.0
    result["reads"] += 1
    result["usable_ticks"] += usable[0] and coord.tracker.has_unsettled()
    for event in out["events"]:
      result["events"].append([event["event"], round((rec.pts[i] - end) * 1000), event.get("reason")])
      if event["event"] == "play_accepted":
        result["accepted_ms"] = event["since_gesture_ms"]
        result["accept_elixir"] = [r["elixir_evidence"]["elixir"] for r in event["proof"]["reads"]]
      elif event["event"] == "play_settled":
        result["settled_ms"] = event["since_gesture_ms"]
        # counterfactual only (not a rule): was the played slot seen EMPTY before the settle?
        result["seen_empty_before_settle"] = coord.tracker.get("p").seen_empty
        # played-slot similarity to the decision frame at the two proof reads (settle slot-content condition)
        result["settle_slot_similarity"] = [r.get("played_slot_similarity") for r in event["proof"]["reads"]]
        result["settle_frames"] = [r["frame_id"] for r in event["proof"]["reads"]]
        result["decision_frame"] = i0
      elif event["event"] == "play_failed":
        result["failed"] = [event["reason"], event.get("detail")]
    for item in out["cycle"]:
      result["cycle_confirmed"] = item["proof"].get("accepted") is True
    if not coord.tracker.has_unsettled():
      break
  if coord.tracker.has_unsettled():
    out = deadline_frame(coord, end + pp.SETTLE_WINDOW_SECONDS + 0.01)
    for event in out["events"]:
      if event["event"] == "play_failed":
        result["failed"] = [event["reason"], event.get("detail")]
  first = coord.tracker.get("p").first_empty
  result["first_empty_ms"] = first["since_gesture_ms"] if first else None   # recorder frame, ms after tap-2 request end
  result["fatal"] = coord.fatal
  return result


def tick_indices(rec, t0, offset, horizon=4.6):
  out, k = [], 0
  while offset + k * TICK_PERIOD <= horizon:
    target = t0 + offset + k * TICK_PERIOD
    j = bisect.bisect_left(rec.pts, target)
    if j < len(rec.pts) and rec.pts[j] - target <= TICK_TOLERANCE and (not out or j > out[-1]):
      out.append(j)
    k += 1
  return out


def positives(reader: Reader):
  rows = []
  for rec_dir, run_dir, note, reads in pairs():
    name = rec_dir.name
    load_recording(reader, name, reads)
    rec = Recording(rec_dir)
    pts = [r["pts"] for r in reads]
    have = {r["i"] for r in reads}
    _rows, plays = plays_of(run_dir)
    ratio = None
    full_rate = float(note.split()[0]) >= 15
    for play in plays:
      if not (pts and pts[0] < play["t_src"] and pts[-1] > play["tap2_done"] + 2.0):
        continue
      if play["cost"] is None:
        continue
      ratio = ratio or reader.shadow.supported_ratio(rec.image(reads[0]["i"]))
      start, end = gesture_times(play)
      every = [i for i in rec.indices(start, end + 4.4) if i in have]
      base = {"rec": name, "frame_id": play["frame_id"], "card": play["card"], "cost": play["cost"], "slot": play["slot"],
              "pre_elixir": play["pre_elixir"], "game_time": play["game_time"], "full_rate": full_rate,
              "live_confirmed": play["confirmed"], "t_live_ms": (play["t_confirm_end"] - play["tap2_done"]) * 1000}
      rows.append({**base, "mode": "frame_rate", **replay_play(reader, rec, name, ratio, play, every, label="all")})
      for offset in TICK_OFFSETS:
        idx = [i for i in tick_indices(rec, end, offset) if i in have]
        rows.append({**base, "mode": f"tick{offset:.1f}",
                     **replay_play(reader, rec, name, ratio, play, idx, label=f"t{offset}")})
    reader.save_cache(name)
  (STAGE2 / "replay_positives.json").write_text(json.dumps(rows, indent=0, default=str))
  return rows


def _fmt(values, n):
  got = sorted(v for v in values if v is not None)
  if not got:
    return f"   0/{n:<4d}      -      -      -"
  return (f"{len(got):4d}/{n:<4d} {100 * len(got) / n:5.1f}% med {st.median(got):5.0f} "
          f"p90 {got[int(.9 * (len(got) - 1))]:5.0f} max {got[-1]:5.0f}")


def report_positives(rows, out):
  def block(title, sel):
    out.append(f"\n{title}")
    out.append(f"  {'group':12s} {'ACCEPTED (n, share, ms after gesture end)':48s} {'SETTLED':48s} failed")
    groups = defaultdict(list)
    for r in sel:
      groups[f"cost {r['cost']}"].append(r)
      if r["cost"] >= 2:
        groups["cost 2-4"].append(r)
      groups["ALL"].append(r)
    for key in sorted(groups):
      g = groups[key]
      fails = Counter(tuple(r["failed"]) for r in g if r["failed"])
      out.append(f"  {key:12s} {_fmt([r['accepted_ms'] for r in g], len(g)):48s} "
                 f"{_fmt([r['settled_ms'] for r in g], len(g)):48s} {dict(fails)}")
    settled = [r for r in sel if r["settled_ms"] is not None]
    out.append(f"  settled with the played slot seen EMPTY before the settle: "
               f"{sum(bool(r.get('seen_empty_before_settle')) for r in settled)}/{len(settled)}")
    cyc = sum(r["cycle_confirmed"] for r in sel)
    out.append(f"  cycle confirmed from pending-tick rows: {cyc}/{sum(r['settled_ms'] is not None for r in sel)} settled plays")
    rule = [r.get("pipelined_rule_ms") for r in sel]
    first = [min(x for x in (r.get("pipelined_rule_ms"), r["accepted_ms"]) if x is not None)
             if (r.get("pipelined_rule_ms") is not None or r["accepted_ms"] is not None) else None for r in sel]
    out.append(f"  pipelined rule (slot EMPTY + elixir < pre on one usable tick, play still SENT): {_fmt(rule, len(sel))}")
    out.append(f"  pipelined send possible (rule or ACCEPT, whichever first):                    {_fmt(first, len(sel))}")
  frame = [r for r in rows if r["mode"] == "frame_rate"]
  ticks = [r for r in rows if r["mode"].startswith("tick")]
  out.append(f"=== POSITIVES: {len(frame)} recorded plays (all single elixir), live-confirmed {sum(r['live_confirmed'] for r in frame)}")
  block("A. every recorded frame (native recording rate: 15-20 fps or 5.7 fps)", frame)
  block("B. full-rate recordings only (15-20 fps)", [r for r in frame if r["full_rate"]])
  block(f"C. simulated ticks every {TICK_PERIOD} s, first tick {TICK_OFFSETS[0]}-{TICK_OFFSETS[-1]} s after gesture end "
        f"({len(TICK_OFFSETS)} phases x {len(frame)} plays)", ticks)
  live = [r["t_live_ms"] for r in frame if r["live_confirmed"]]
  out.append(f"\n  today's blocking verification end (live log), ms after tap-2 end: med {st.median(live):.0f}, n {len(live)}")


# ------------------------------------------------------------------ negatives
def negatives(reader: Reader):
  """(i) no-play recorded frames with a synthetic play per affordable slot; (ii) between frames."""
  out = Counter()
  examples = []
  covered = set()
  for rec_dir, run_dir, note, reads in pairs():
    name = rec_dir.name
    load_recording(reader, name, reads)
    rec = Recording(rec_dir)
    rows, plays = plays_of(run_dir)
    ticks = [(iso(r["captured_at"]), r) for r in rows if r.get("event") == "decision_tick" and r.get("captured_at")]
    if not ticks:
      continue
    tick_t = [t for t, _ in ticks]
    windows = [(p["t_src"] - 0.05, max(p["t_confirm_end"], p["tap2_done"] + 2.2) + 0.3) for p in plays]
    t_end = tick_t[-1]
    by_tick = defaultdict(list)                       # same frame selection as negatives_from_recordings.py
    for r in reads:
      t = r["pts"]
      if t < tick_t[0] or t > t_end or any(a <= t <= b for a, b in windows):
        continue
      k = bisect.bisect_right(tick_t, t - 0.3) - 1
      if k < 0:
        continue
      t0, tick = ticks[k]
      if t - t0 > 4.0 or any(t0 < a <= t for a, b in windows) or isinstance(tick.get("execution"), dict):
        continue
      by_tick[k].append(r["i"])
    ratio = None
    for k, frames in sorted(by_tick.items()):
      t0, tick = ticks[k]
      covered.update((name, i) for i in frames)
      pre, cards = int(tick["elixir"]), list(tick["cards"])
      i0 = min(bisect.bisect_left(rec.pts, t0), len(rec.pts) - 1)
      decision = rec.image(i0)
      ratio = ratio or reader.shadow.supported_ratio(decision)
      for slot in range(1, 5):
        cost = COSTS.get(cards[slot])
        if cost is None or cost > pre or len(set(cards)) != 5:
          continue
        out["synthetic_plays"] += 1
        coord = new_coordinator(reader, f"neg-{name}-{k}-{slot}", ratio, cards)
        coord.register_play(action_id="n", slot=slot, card=cards[slot], cost=cost, pre_cards=cards, pre_elixir=pre,
                            decision_image=decision, decision_frame_id=i0, decision_captured=t0,
                            decision_game_time=int(tick["game_time"]), gesture_start=t0 + 0.05, gesture_end=t0 + 0.30,
                            expected_new_cost=COSTS[cards[0]])
        for i in frames:
          if i <= i0:
            continue
          _info, read, _usable, res = feed(reader, coord, (name, i), i, rec.pts[i], rec.image(i))
          out["frame_slot_reads"] += 1
          play = coord.tracker.get("n")
          slot_ok = bool(play.slot_streak) and play.slot_streak[-1]["frame_id"] == i
          out["reads_slot_part_ok"] += slot_ok
          out["reads_played_slot_p_empty>=0.90"] += (read.empty(slot) or 0) >= pp.EMPTY_MIN_PROBABILITY
          for event in res["events"]:
            out[f"event_{event['event']}"] += 1
            if event["event"] in ("play_accepted", "play_settled"):
              examples.append({"rec": name, "frame": i, "pts": rec.pts[i], "slot": slot, "event": event["event"],
                               "recording_frames": str(rec_dir / "frames.mjpeg")})
          if not coord.tracker.has_unsettled():
            break
    reader.save_cache(name)
  out["no_play_frames"] = len(covered)
  between = negatives_between(reader)
  result = {"recordings": dict(out), "false_accept_or_settle_examples": examples, "between": between}
  (STAGE2 / "replay_negatives.json").write_text(json.dumps(result, indent=1, default=str))
  return result


def negatives_between(reader: Reader):
  """'Card selected, not placed' frames: decision = before.png, read = between.png fed twice (0.4 s apart)."""
  import cv2
  rows = [json.loads(line) for line in (ANALYSIS / "between_reads_night_20261114.jsonl").open()]
  name = "between_night_20261114"
  reader.load_cache(name)
  index = {Path(r["dir"]).name: Path(r["dir"]) for r in json.loads((ANALYSIS / "runs_index.json").read_text())
           if "night_20261114" in r["dir"]}
  c = Counter()
  examples = []
  similarity = []                                    # played-slot similarity of every between read (+ validator verdict)
  for row in rows:
    meta = row.get("meta")
    if meta is None or "between" not in row or "before" not in row:
      continue
    adir = index[row["run"]] / row["action"]
    before = cv2.imread(str(adir / "before.png"), cv2.IMREAD_COLOR)
    between = cv2.imread(str(adir / "between.png"), cv2.IMREAD_COLOR)
    if before is None or between is None:
      c["missing_image"] += 1
      continue
    slot, cards, pre = int(meta["slot"]), list(meta["cards"]), int(meta["elixir"])
    cost = COSTS[cards[slot]]
    c["between_frames"] += 1
    key = (name, str(adir / "between.png"))
    reader.cache.setdefault(key, {}).setdefault("elixir", row["between"].get("elixir"))
    ratio = reader.shadow.supported_ratio(before)
    coord = new_coordinator(reader, f"between-{row['run']}-{row['action']}", ratio, cards)
    coord.register_play(action_id="b", slot=slot, card=cards[slot], cost=cost, pre_cards=cards, pre_elixir=pre,
                        decision_image=before, decision_frame_id=1, decision_captured=0.0,
                        decision_game_time=int(meta["game_time"]), gesture_start=0.05, gesture_end=0.10,
                        expected_new_cost=COSTS[cards[0]])
    for frame_id, captured in ((2, 0.50), (3, 0.90)):          # post flash: elixir veto/inside both active
      _info, read, _usable, res = feed(reader, coord, key, frame_id, captured, between)
      play = coord.tracker.get("b")
      c["reads"] += 1
      if frame_id == 2:
        similarity.append({"path": str(adir / "between.png"), "similarity": read.sim("b", slot),
                           "empty_probability": read.empty(slot),
                           "validator_accepts": bool((read.rotation.get("b") or {}).get("accepted"))})
      c["played_slot_p_empty>=0.90"] += (read.empty(slot) or 0) >= pp.EMPTY_MIN_PROBABILITY
      c["played_slot_p_empty>=0.20"] += (read.empty(slot) or 0) >= 0.20
      c["pipelined_rule_passes"] += pp.PendingPlayTracker.sent_play_rule(play, read)[0]
      c["slot_part_ok"] += bool(play.slot_streak) and play.slot_streak[-1]["frame_id"] == frame_id
      c["elixir_inside_interval"] += bool(play.slot_streak) and play.slot_streak[-1]["elixir_evidence"]["inside"]
      for event in res["events"]:
        c[f"event_{event['event']}"] += 1
        if event["event"] in ("play_accepted", "play_settled"):
          examples.append(str(adir / "between.png"))
    out = deadline_frame(coord, 0.10 + pp.SETTLE_WINDOW_SECONDS + 0.01)
    for event in out["events"]:
      c[f"then_{event['event']}_{event.get('reason')}"] += 1
  reader.save_cache(name)
  return {"counts": dict(c), "false_accept_paths": examples, "played_slot_similarity": similarity}


# ------------------------------------------------------------------ scan
def unconfirmed_tap_times(run_dir):
  """Trailing plays that exist only as action_*/result.json (the exception was raised first)."""
  out = []
  for path in sorted(Path(run_dir).glob("action_*/result.json")):
    try:
      j = json.loads(path.read_text())
    except Exception:
      continue
    source = j.get("model_source_frame") or {}
    if source.get("captured_at") and j.get("source_frame_to_place_ms") is not None:
      out.append(iso(source["captured_at"]) + j["source_frame_to_place_ms"] / 1000.0)
  return out


def scan(reader: Reader):
  """Any hand slot with p_empty >= 0.90 although no play's gesture ended in the previous 1.5 s (battle span)."""
  c = Counter()
  hits = []
  for rec_dir, run_dir, note, reads in pairs():
    name = rec_dir.name
    reader.load_cache(name)
    rows, plays = plays_of(run_dir)
    ticks = [iso(r["captured_at"]) for r in rows if r.get("event") == "decision_tick" and r.get("captured_at")]
    if not ticks:
      continue
    taps = sorted([p["tap2_done"] for p in plays] + [p["tap2_start"] for p in plays] + unconfirmed_tap_times(run_dir))
    for r in reads:
      t = r["pts"]
      if t < ticks[0] or t > ticks[-1] + 2.0:
        continue
      entry = reader.cache.get((name, r["i"]))
      if entry is None or "card" not in entry:
        c["frames_without_cache"] += 1
        continue
      empty = [float(x) for x in entry["card"][2]]
      c["frames"] += 1
      j = bisect.bisect_right(taps, t)
      recent = j > 0 and t - taps[j - 1] <= 1.5
      hit = [s for s in range(1, 5) if empty[s] >= pp.EMPTY_MIN_PROBABILITY]
      c["frames_any_slot_empty"] += bool(hit)
      if hit and not recent:
        c["frames_empty_without_play_in_previous_1.5s"] += 1
        hits.append({"rec": name, "frame_index": r["i"], "pts": t, "slots": hit,
                     "since_last_gesture_s": (t - taps[j - 1]) if j else None,
                     "path": f"{rec_dir}/frames.mjpeg#index={r['i']}"})
  result = {"counts": dict(c), "hits": hits}
  (STAGE2 / "replay_scan_empty.json").write_text(json.dumps(result, indent=1))
  return result


# ------------------------------------------------------------------ logged elixir part
def logs_elixir():
  """Elixir part of the ACCEPT rule on every logged confirmed play (slot part assumed satisfied)."""
  plays = [json.loads(line) for line in (ANALYSIS / "plays.jsonl").open()]
  sel = [p for p in plays if p["group"] == "night_20261114" and p.get("confirmed") and "pre_elixir" in p
         and all(r.get("t_ms") is not None for r in p["reads"])]
  rows = []
  for p in sel:
    tracker = pp.PendingPlayTracker()
    end = p["s2p_ms"] / 1000.0
    play = tracker.register(pp.PendingPlay(
      action_id="e", slot=p["slot"], card=p["card"], cost=p["cost"], pre_cards=tuple(p["pre_cards"]),
      pre_elixir=int(p["pre_elixir"]), decision_frame_id=int(p["frame_id"]), decision_captured=0.0,
      decision_game_time=int(p["game_time"]), gesture_start=max(0.0, end - (p["tap2_ms"] + p["tap1_ms"]) / 1000.0 - 0.1),
      gesture_end=end))
    sim = [1.0] * 4
    sim[p["slot"] - 1] = 0.0
    empty = [0.0] * 5
    empty[p["slot"]] = 1.0
    accepted, strict_ok, veto = None, None, None
    for k, r in enumerate(p["reads"]):
      events = tracker.observe(pp.EvidenceRead(
        frame_id=int(p["frame_id"]) + 1 + k, captured=end + r["t_ms"] / 1000.0, empty_probability=empty,
        similarity={"e": sim}, elixir=r["elixir"]))
      for event in events:
        if event["event"] == "play_accepted":
          accepted = event["since_gesture_ms"]
          values = [x["elixir_evidence"]["elixir"] for x in event["proof"]["reads"]]
          strict_ok = any(v is not None and v <= p["pre_elixir"] - 1 for v in values)
      if accepted is not None:
        break
    veto = play.elixir_veto is not None
    phase = "single" if p["game_time"] < 120 else "double" if p["game_time"] < 240 else "triple"
    rows.append({"run": p["run"], "frame_id": p["frame_id"], "cost": p["cost"], "phase": phase,
                 "accepted_ms": accepted, "strict_drop_in_accept_reads": strict_ok, "veto": veto,
                 "t_rotation_ms": p["reads"][-1]["t_ms"]})
  (STAGE2 / "replay_logs_elixir.json").write_text(json.dumps(rows))
  return rows


def report_logs(rows, out):
  out.append(f"\n=== ELIXIR PART on {len(rows)} logged confirmed night plays (blocking fast reads ~0.19 s apart; slot part assumed)")
  out.append(f"  {'group':14s} {'relaxed rule: ACCEPT available, ms after tap-2 end':54s} {'+strict drop':>12s} {'veto':>5s} rotation med")
  groups = defaultdict(list)
  for r in rows:
    groups[f"{r['phase'][:6]} cost {r['cost']}"].append(r)
    groups[f"{r['phase'][:6]} ALL"].append(r)
    groups[f"ALL cost {r['cost']}"].append(r)
    groups["ALL"].append(r)
  for key in sorted(groups):
    g = groups[key]
    strict = sum(1 for r in g if r["accepted_ms"] is not None and r["strict_drop_in_accept_reads"])
    out.append(f"  {key:14s} {_fmt([r['accepted_ms'] for r in g], len(g)):54s} {100 * strict / len(g):11.1f}% "
               f"{sum(r['veto'] for r in g):5d} {st.median([r['t_rotation_ms'] for r in g]):6.0f}")


# ------------------------------------------------------------------ demo overlaps
DEMO = {
  # (window start, end) in recording seconds, cycle state before, plays: (slot, first EMPTY frame time)
  "seq_064": {"window": (63.6, 69.5), "pre": ["the-log", "musketeer", "skeletons", "cannon", "ice-golem"],
              "queue_rest": ("hog-rider", "fireball", "ice-spirit"), "plays": [(3, 64.267), (2, 64.672), (4, 65.75)]},
  "seq_109": {"window": (108.4, 114.0), "pre": ["cannon", "musketeer", "ice-spirit", "hog-rider", "fireball"],
              "queue_rest": ("the-log", "skeletons", "ice-golem"), "plays": [(2, 109.44), (1, 109.953)]},
}


def demo(reader: Reader):
  rec_dir = REC_ROOT / "20261107-demo-02"
  rec = Recording(rec_dir)
  name = rec_dir.name
  reader.load_cache(name)
  t_base = rec.pts[0]
  results = {}
  for label, spec in DEMO.items():
    lo, hi = spec["window"]
    idx = list(rec.indices(t_base + lo, t_base + hi))
    ratio = reader.shadow.supported_ratio(rec.image(idx[0]))
    for i in idx:
      reader.ensure((name, i), rec.image(i), need_elixir=True)
    for variant in ("all_human_plays", "first_two_only"):
      coord = new_coordinator(reader, f"demo-{label}-{variant}", ratio, spec["pre"], spec["queue_rest"])
      hand, queue = list(spec["pre"][1:]), [spec["pre"][0], *spec["queue_rest"]]
      plays = []
      for n, (slot, t_empty) in enumerate(spec["plays"]):
        pre_cards = [queue[0], *hand]
        # gesture: ends at the first EMPTY frame (stage 1: EMPTY appears ~70 ms before the tap request returns)
        end = t_base + t_empty
        start = end - 0.30
        i0 = bisect.bisect_right(rec.pts, start - 0.15) - 1
        # decision frame values: the latest readable elixir / timer at or before the decision frame
        back = [reader.cache[(name, j)] for j in idx if j <= i0][::-1]
        entry = {"elixir": next((e["elixir"] for e in back if isinstance(e.get("elixir"), int)), None)}
        timer = next((e["timer"] for e in back if isinstance(e.get("timer"), int)), None)
        plays.append({"id": f"d{n + 1}", "slot": slot, "card": hand[slot - 1], "pre_cards": pre_cards, "start": start,
                      "end": end, "i0": i0, "pre_elixir": entry.get("elixir"), "game_time": timer})
        played = hand[slot - 1]
        hand[slot - 1] = queue[0]
        queue = [*queue[1:], played]
      if variant == "first_two_only":
        plays = plays[:2]
      log = []
      pending = list(plays)
      for i in idx:
        while pending and rec.pts[i] > pending[0]["start"]:
          p = pending.pop(0)
          may = coord.tracker.may_send(p["start"], early_proof=True, pipelined=False)
          try:
            coord.register_play(action_id=p["id"], slot=p["slot"], card=p["card"], cost=COSTS[p["card"]],
                                pre_cards=p["pre_cards"], pre_elixir=int(p["pre_elixir"]), decision_image=rec.image(p["i0"]),
                                decision_frame_id=p["i0"], decision_captured=rec.pts[p["i0"]],
                                decision_game_time=int(p["game_time"] if p["game_time"] is not None else 60),
                                gesture_start=p["start"], gesture_end=p["end"],
                                expected_new_cost=COSTS[p["pre_cards"][0]])
            log.append([round(p["end"] - t_base, 2), "register", p["id"], p["slot"], p["card"], "may_send(early)", may])
          except Exception as exc:
            log.append([round(p["end"] - t_base, 2), "register_refused", p["id"], str(exc)[:80], "may_send(early)", may])
        if not coord.tracker.plays:
          continue
        if not coord.tracker.has_unsettled() and not pending:
          break
        if coord.fatal is not None:
          break
        _info, read, usable, out = feed(reader, coord, (name, i), i, rec.pts[i], rec.image(i))
        for event in out["events"]:
          log.append([round(rec.pts[i] - t_base, 2), event["event"], event["action_id"], event.get("reason"),
                      event.get("detail"), round(event.get("since_gesture_ms") or 0)])
        for item in out["cycle"]:
          log.append([round(rec.pts[i] - t_base, 2), "cycle_confirm", item["action_ids"], item["proof"]["reason"],
                      item["proof"].get("hand")])
      if coord.tracker.has_unsettled() and coord.fatal is None:
        last = max(p.full_deadline for p in coord.tracker.unsettled)
        out = deadline_frame(coord, last + 0.01)
        for event in out["events"]:
          log.append(["deadline", event["event"], event["action_id"], event.get("reason"), event.get("detail")])
      results[f"{label}/{variant}"] = {"log": log, "fatal": coord.fatal,
                                        "states": {p.action_id: p.state for p in coord.tracker.plays},
                                        "slot_rotated": {p.action_id: p.slot_rotated is not None for p in coord.tracker.plays}}
  reader.save_cache(name)
  (STAGE2 / "replay_demo_overlaps.json").write_text(json.dumps(results, indent=1, default=str))
  return results


# ------------------------------------------------------------------ historical unconfirmed executions
def _row_times(result, rows, end):
  """Capture time of each logged verification row (estimated: the logs keep no capture clock)."""
  fast = [r for r in rows if r.get("verification_source") == "fast_hand_rotation"]
  times, t = [], end
  for r in rows:
    if r.get("verification_source") == "fast_hand_rotation":
      age = (r.get("fast_hand_evidence") or {}).get("frame_age_ms") or 0.0
      times.append(t + 0.02)
      t += age / 1000.0 + 0.02
    else:
      times.append(None)
  rest = [k for k, v in enumerate(times) if v is None]
  if rest:
    total = (result.get("verification_ms") or 0) / 1000.0
    spent = t - end
    step = max(0.3, (total - spent) / max(1, len(rest)))
    for n, k in enumerate(rest):
      times[k] = t + (n + 1) * step - 0.3
  return times


def end_time(result):
  return (result.get("source_frame_to_place_ms") or 1500.0) / 1000.0


def _replay_unconfirmed(reader, name, adir, result, ratio, pre, slot, info0, rows, times, between, after, *,
                        trust_logged_identity):
  """validator_only: only evidence the new mode's proof can use (fast rows' validate_fast_rotation checks,
  saved images through the real corrector).  logged_identity: additionally the old verifiers' logged
  exact_hand_rotation on full-perception rows (identity only; costs/margins were not logged).  Rows of the
  retired visual_deck_rotation path are never proof (the new mode does not use that path)."""
  cost = COSTS[pre[slot]]
  pre_elixir = info0["elixir"] if isinstance(info0["elixir"], int) else 10
  coord = new_coordinator(reader, f"unconfirmed-{adir}-{trust_logged_identity}", ratio, pre)
  end = end_time(result)
  start = max(0.01, end - ((result.get("tap1_ms") or 300) + (result.get("tap2_ms") or 300)) / 1000.0 - 0.2)
  coord.register_play(action_id="u", slot=slot, card=pre[slot], cost=cost, pre_cards=pre, pre_elixir=pre_elixir,
                      decision_image=info0["image"], decision_frame_id=0, decision_captured=0.0,
                      decision_game_time=int(info0["time"] if isinstance(info0["time"], int) else 60),
                      gesture_start=start, gesture_end=end, expected_new_cost=COSTS[pre[0]])
  log = []
  feed_list = []
  if between is not None:
    feed_list.append(("between.png", 1, start + 0.15, between))
  for k, (row, t) in enumerate(zip(rows, times)):
    feed_list.append((row, 2 + k, t, None))
  if after is not None:
    feed_list.append(("after.png", 2 + len(rows), (times[-1] + 0.05) if times else end + 1.0, after))
  for item, frame_id, captured, image in feed_list:
    if image is not None:                      # real corrector on the saved image
      _info, read, _usable, res = feed(reader, coord, (name, str(adir / item)), frame_id, captured, image)
      source = item
    else:                                      # logged row: no image
      row = item
      cards = row.get("cards")
      fast = row.get("fast_hand_evidence") or {}
      checks = row.get("checks") or {}
      if row.get("verification_source") == "fast_hand_rotation":
        accepted = bool(fast.get("checks")) and all(fast["checks"].values())
      elif row.get("verification_source") == "visual_deck_rotation":
        accepted = False
      else:
        accepted = trust_logged_identity and checks.get("exact_hand_rotation") is True
      accepted = bool(accepted and isinstance(cards, list) and len(cards) == 5)
      empties = fast.get("raw_empty_probability")
      read = pp.EvidenceRead(frame_id=frame_id, captured=captured,
                             empty_probability=empties if isinstance(empties, list) and len(empties) == 5 else None,
                             elixir=row.get("elixir"),
                             rotation={"u": {"accepted": accepted, "cards": cards, "checks": {"exact_hand_rotation": accepted}}})
      res = coord.observe(read)
      source = f"row {row.get('frame_id')} {row.get('verification_source')}"
    for event in res["events"]:
      log.append([source, round((captured - end) * 1000), event["event"], event.get("reason"), event.get("detail")])
    if not coord.tracker.has_unsettled():
      break
  if coord.tracker.has_unsettled():
    res = deadline_frame(coord, end + pp.SETTLE_WINDOW_SECONDS + 0.01)
    for event in res["events"]:
      log.append(["next tick after the window", round(pp.SETTLE_WINDOW_SECONDS * 1000 + 10), event["event"],
                  event.get("reason"), event.get("detail")])
  play = coord.tracker.get("u")
  return {"outcome": play.state, "failed": play.failed and {k: play.failed[k] for k in ("reason", "detail")},
          "accepted_early": play.accepted is not None, "seen_empty": play.seen_empty, "log": log}


def unconfirmed(reader: Reader):
  import cv2
  from training_camp_fast_confirm import validate_fast_rotation
  index = json.loads((ANALYSIS / "runs_index.json").read_text())
  name = "unconfirmed_actions"
  reader.load_cache(name)
  out = {}
  for run in index:
    for path in run["unconfirmed_results"]:
      path = Path(path)
      adir = path.parent
      result = json.loads(path.read_text())
      before = cv2.imread(str(adir / "before.png"), cv2.IMREAD_COLOR)
      after = cv2.imread(str(adir / "after.png"), cv2.IMREAD_COLOR) if (adir / "after.png").exists() else None
      between = cv2.imread(str(adir / "between.png"), cv2.IMREAD_COLOR) if (adir / "between.png").exists() else None
      ratio = reader.shadow.supported_ratio(before)
      reader.corrector.set_expected_hand(None)
      reader.corrector.cycle_frame_context = None
      info0 = reader.perceive((name, str(adir / "before.png")), before)
      info0["image"] = before
      pre = info0["card_correction"].get("cards")
      slot = int(result["action"][0])
      label = str(adir.relative_to(IOS / "test_out"))
      if not (isinstance(pre, list) and len(pre) == 5 and len(set(pre)) == 5):
        out[label] = {"outcome": "not_replayable", "why": "decision frame hand not readable", "solver": info0["card_correction"].get("reason")}
        continue
      rows = result.get("verification") or []
      times = _row_times(result, rows, end_time(result))
      final = None
      if after is not None:                       # what the last saved frame shows, by the new mode's validator
        reader.corrector.set_expected_hand(None)
        reader.corrector.cycle_frame_context = None
        info_after = reader.perceive((name, str(adir / "after.png")), after)
        accepted, evidence = validate_fast_rotation(info_after, pre_cards=pre, selected_slot=slot)
        final = {"validator_accepts_rotation": accepted is not None, "reason": evidence.get("reason"),
                 "cards": evidence.get("cards") or info_after["card_correction"].get("cards"),
                 "solver": info_after["card_correction"].get("reason")}
      entry = {"pre_cards_from_before_png": pre, "slot": slot, "rows": len(rows), "after_png": final}
      for mode in ("validator_only", "logged_identity"):
        entry[mode] = _replay_unconfirmed(reader, name, adir, result, ratio, pre, slot, info0, rows, times,
                                          between, after, trust_logged_identity=mode == "logged_identity")
      out[label] = entry
  reader.save_cache(name)
  (STAGE2 / "replay_unconfirmed.json").write_text(json.dumps(out, indent=1, default=str))
  return out


def unconfirmed_force9_recording(reader: Reader):
  """force9 action_002 also exists in the 17 fps recording: replay it on every recorded frame and on ticks."""
  rec_dir, run_dir = PAIRS[9][0], PAIRS[9][1]
  name = rec_dir.name
  load_recording(reader, name)
  rec = Recording(rec_dir)
  result = json.loads((Path(run_dir) / "action_002/result.json").read_text())
  t_src = iso(result["model_source_frame"]["captured_at"])
  end = t_src + result["source_frame_to_place_ms"] / 1000.0
  i0 = min(bisect.bisect_left(rec.pts, t_src), len(rec.pts) - 1)
  info0 = reader.perceive((name, i0), rec.image(i0))
  play = {"t_src": t_src, "tap2_done": end, "tap2_start": end - result["tap2_ms"] / 1000.0,
          "tap1_start_est": end - (result["tap2_ms"] + result["tap1_ms"]) / 1000.0 - 0.3,
          "pre_cards": info0["card_correction"]["cards"], "slot": int(result["action"][0]), "frame_id": "force9-action_002",
          "game_time": result["game_time"]}
  play["card"] = play["pre_cards"][play["slot"]]
  play["cost"] = COSTS[play["card"]]
  live_tick = next((r for r in live_rows(run_dir) if r.get("frame_id") == result["model_source_frame"]["frame_id"]), None)
  play["pre_elixir"] = (live_tick or {}).get("elixir") or 9
  ratio = reader.shadow.supported_ratio(rec.image(i0))
  every = list(rec.indices(play["tap1_start_est"], end + 4.4))
  for i in every:
    reader.ensure((name, i), rec.image(i), need_elixir=True)
  res = {"frame_rate": replay_play(reader, rec, name, ratio, play, every, label="all"), "decision_read": info0["card_correction"]["reason"],
         "pre_cards": play["pre_cards"]}
  for offset in TICK_OFFSETS:
    res[f"tick{offset:.1f}"] = replay_play(reader, rec, name, ratio, play, tick_indices(rec, end, offset), label=f"t{offset}")
  reader.save_cache(name)
  return res


# ------------------------------------------------------------------ main
def main(argv):
  what = set(argv or ["all"])
  every = "all" in what
  report: List[str] = []
  needs_models = every or what & {"precompute", "positives", "negatives", "scan", "demo", "unconfirmed"}
  reader = Reader() if needs_models else None
  if every or "precompute" in what:
    precompute(reader)
  if every or "positives" in what:
    report_positives(positives(reader), report)
  if every or "logs_elixir" in what:
    report_logs(logs_elixir(), report)
  if every or "negatives" in what:
    neg = negatives(reader)
    report.append("\n=== NEGATIVES")
    report.append("  (i) no-play recorded frames, synthetic play per affordable slot on the preceding tick:")
    for key, value in sorted(neg["recordings"].items()):
      report.append(f"      {key:40s} {value}")
    report.append(f"      false ACCEPT/SETTLE examples: {neg['false_accept_or_settle_examples']}")
    report.append("  (ii) between frames (card selected, not placed), fed twice as two reads:")
    for key, value in sorted(neg["between"]["counts"].items()):
      report.append(f"      {key:40s} {value}")
    report.append(f"      false ACCEPT paths: {neg['between']['false_accept_paths']}")
  if every or "scan" in what:
    sc = scan(reader)
    report.append("\n=== SCAN: any slot p_empty >= 0.90 with no gesture in the previous 1.5 s (battle span of each recording)")
    for key, value in sorted(sc["counts"].items()):
      report.append(f"      {key:45s} {value}")
    for hit in sc["hits"][:40]:
      report.append(f"      {hit}")
  if every or "demo" in what:
    report.append("\n=== DEMO OVERLAPS (20261107-demo-02, human plays)")
    for key, value in demo(reader).items():
      report.append(f"  {key}: states {value['states']} slot_rotated {value['slot_rotated']} fatal {value['fatal']}")
      for line in value["log"]:
        report.append(f"      {line}")
  if every or "unconfirmed" in what:
    report.append("\n=== HISTORICAL UNCONFIRMED EXECUTIONS (logged rows + saved images)")
    for key, value in unconfirmed(reader).items():
      report.append(f"  {key}: rows={value.get('rows')} pre(before.png)={value.get('pre_cards_from_before_png')} "
                    f"slot={value.get('slot')} after.png={value.get('after_png')} {value.get('why', '')}")
      for mode in ("validator_only", "logged_identity"):
        r = value.get(mode)
        if r:
          report.append(f"      {mode:16s} {r['outcome']:8s} {r['failed']} accepted_early={r['accepted_early']} "
                        f"seen_empty={r['seen_empty']} {r['log']}")
    f9 = unconfirmed_force9_recording(reader)
    report.append(f"  force9 action_002 on its 17 fps recording: decision read {f9['decision_read']} pre {f9['pre_cards']}")
    for key in ["frame_rate", *[f"tick{o:.1f}" for o in TICK_OFFSETS]]:
      r = f9[key]
      report.append(f"      {key:10s} accepted_ms={r['accepted_ms']} settled_ms={r['settled_ms']} failed={r['failed']} "
                    f"cycle_confirmed={r['cycle_confirmed']} events={r['events']}")
  text = "\n".join(report)
  tag = "_".join(sorted(what))
  (STAGE2 / f"out_replay_{tag}.txt").write_text(text + "\n")
  print(text)


if __name__ == "__main__":
  main(sys.argv[1:])
