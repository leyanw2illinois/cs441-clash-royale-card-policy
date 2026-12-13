"""End-to-end harness for ``ResidentBattleLoop`` (default blocking path and the opt-in play pipeline).

Real parts: ``ResidentBattleLoop`` (whole ``run``), ``RestrictedWDAClient`` (HTTP to the in-process
``FakeWDA`` on 127.0.0.1; only the URL attribute is pointed at the fake after construction),
``BattleContinuityGuard`` (real crops / timer / result-overlay checks on synthetic frames),
``EventPolicyBackend`` (with a scripted inner policy), ``VerifiedDeckCycle``, ``validate_fast_rotation``,
``FastHandStreak``, the corrector's pending branch (``KnownDeckCardCorrector._pending_partial_hand`` /
``set_pending_frame_context`` bound to a small corrector), ``PendingPlayTracker`` / coordinator.

Simulated parts: the game (``World``: hand, Next, queue, elixir, timer, reaction to taps / gestures),
perception (the raw five-card read a correct classifier would give for that screen), card-art
similarity, the clock (``Clock``: deterministic; advances only on frame reads, perception, fast reads
and WDA input requests).  No models, no phone, no network beyond loopback.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
import types
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IOS = ROOT / "ios"
for _path in (str(IOS), str(ROOT / "tests")):
  if _path not in sys.path:
    sys.path.insert(0, _path)

import pending_play as pp  # noqa: E402
import training_camp_fast_confirm  # noqa: E402
import training_camp_shadow as shadow  # noqa: E402
from fake_wda import FakeWDA, H_PT, W_PT  # noqa: E402
from pending_play_coordinator import PendingPlayCoordinator  # noqa: E402
from verified_deck_cycle import DEFAULT_COSTS, VerifiedDeckCycle  # noqa: E402

BACKUPS = ROOT / "_backups"
H, W = 1278, 590                      # ratio 2.166 -> "2.16" (iPhone 15 MJPEG at 50 %)
RATIO = "2.16"
COSTS = dict(DEFAULT_COSTS)
DECK = tuple(shadow.normalize_policy_card_name(card) for card in shadow.HOG_26_DECK)
EXIT_BOX = (0.000, 0.185, 0.835, 0.950)
RESULT_BOX = (0.25, 0.75, 0.69, 0.87)
TAP_SECONDS = 0.05                    # simulated WDA tap request latency
FRAME_GAP = 0.03                      # wait for the next MJPEG frame
ARRIVAL = 0.01                        # capture -> host arrival
PERCEPTION = 0.25                     # full perception of one frame
FAST_READ = 0.12                      # verifier-only hand read


def load_module(name: str, path: Path, as_file: Optional[Path] = None) -> types.ModuleType:
  """Load ``path`` as module ``name``; ``as_file`` executes a backed-up source as if it lived at that path
  (its file-relative constants, e.g. the card profile or the proof images, then resolve as for the original)."""
  if name in sys.modules:
    return sys.modules[name]
  saved = list(sys.path)
  try:
    if as_file is None:
      spec = importlib.util.spec_from_file_location(name, path)
      module = importlib.util.module_from_spec(spec)
      sys.modules[name] = module
      spec.loader.exec_module(module)
    else:
      module = types.ModuleType(name)
      module.__file__ = str(as_file)
      sys.modules[name] = module
      exec(compile(Path(path).read_text(), str(path), "exec"), module.__dict__)
  finally:
    sys.path[:] = saved
  return module


def live_module(which: str = "new") -> types.ModuleType:
  if which == "new":
    return load_module("training_camp_live", IOS / "training_camp_live.py")
  return load_module("training_camp_live_before_pipeline", BACKUPS / "training_camp_live.before_play_pipeline_20261115.py",
                     as_file=IOS / "training_camp_live.py")


def shadow_module(which: str = "new") -> types.ModuleType:
  """Old side: the corrector module before the pending branch (``_backups/training_camp_shadow.before_...``)."""
  if which == "new":
    return shadow
  return load_module("training_camp_shadow_before_pipeline", BACKUPS / "training_camp_shadow.before_play_pipeline_20261115.py",
                     as_file=IOS / "training_camp_shadow.py")


def cycle_module(which: str = "new") -> types.ModuleType:
  """Old side: the cycle after the approved ``fresh`` fix and before the pipelined additions."""
  if which == "new":
    return sys.modules["verified_deck_cycle"]
  return load_module("verified_deck_cycle_after_slow_read_fix",
                     IOS / "analysis_play_lock_20261115/stage2/verified_deck_cycle.after_slow_read_fix.py",
                     as_file=IOS / "verified_deck_cycle.py")


def backend_module(which: str = "new") -> types.ModuleType:
  if which == "new":
    return load_module("event_policy_backend", IOS / "event_policy_backend.py")
  return load_module("event_policy_backend_before_pipeline",
                     BACKUPS / "event_policy_backend.before_play_pipeline_20261115.py")


# ------------------------------------------------------------------ clock
class Clock:
  def __init__(self, start: float = 1000.0):
    self.t = float(start)

  def monotonic(self) -> float:
    return self.t

  def time(self) -> float:
    return 1_763_200_000.0 + self.t

  def advance(self, seconds: float) -> None:
    self.t += float(seconds)

  def module(self) -> SimpleNamespace:
    return SimpleNamespace(monotonic=self.monotonic, perf_counter=self.monotonic, time=self.time,
                           sleep=self.advance)

  def datetime_class(self):
    clock = self

    class FakeDatetime(datetime):
      @classmethod
      def now(cls, tz=None):
        return datetime.fromtimestamp(clock.time(), tz)
    return FakeDatetime


# ------------------------------------------------------------------ the simulated game
class Frame:
  def __init__(self, frame_id: int, image: Any, captured_monotonic: float):
    self.frame_id = frame_id
    self.image = image
    self.captured_monotonic = captured_monotonic
    self.capture_ms = 0.0


class World:
  """Training Camp hand / elixir / timer that reacts to the WDA requests the runner sends.

  ``behaviours[k]`` decides what the game does with the k-th placement:
    normal (slot EMPTY from +empty_delay s, default at once, refilled with the queue head at +refill s), never_placed (the card
    stays selected), stuck_rotation (stays selected but reads exactly like the rotated hand), stale_empty_stuck (a drag
    whose drop is rejected: the slot reads EMPTY for 0.2 s (lagging mid-drag content), then like stuck_rotation),
    never_rotated (EMPTY forever), revert (EMPTY, then the old card back at +1.0 s, elixir refunded).
  """

  def __init__(self, clock: Clock, live: Any, *, hand=("cannon", "hog-rider", "ice-golem", "fireball"),
               queue=("the-log", "skeletons", "musketeer", "ice-spirit"), elixir=7.0, game_time=20.0,
               behaviours: Sequence[Dict[str, Any]] = (), refill: float = 1.2, end_after: float = 40.0,
               overlay_after_play: Optional[Dict[str, float]] = None, anchor_lost_after_play: Optional[Dict[str, float]] = None,
               elixir_display: Optional[Callable[[float, int], Any]] = None, slow_frames: Optional[Dict[int, float]] = None):
    self.clock, self.live = clock, live
    self.hand0, self.queue0 = tuple(hand), tuple(queue)
    self.elixir0, self.start = float(elixir), clock.t - float(game_time)
    self.behaviours = list(behaviours)
    self.refill = refill
    self.end = clock.t + end_after
    self.overlay_after_play = overlay_after_play
    self.anchor_lost_after_play = anchor_lost_after_play
    self.elixir_display = elixir_display
    self.slow_frames = dict(slow_frames or {})
    self.selected: Optional[Dict[str, Any]] = None
    self.plays: List[Dict[str, Any]] = []
    self.frame_id = 0
    self.renders: Dict[int, Dict[str, Any]] = {}
    self.images: List[Any] = []
    rng = np.random.default_rng(7)
    self.base = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    self.result_proof = np.random.default_rng(8).integers(0, 256, (H, W, 3), dtype=np.uint8)
    self.slot_x = {}
    for slot in (1, 2, 3, 4):
      card_rel, _arena = live.ResidentBattleLoop._centered_action_points(live.one_action.SafeAction(slot, 9, 24, 0), RATIO)
      self.slot_x[slot] = card_rel[0] * (W_PT - 1)

  # -------------------------------------------------- WDA hook (runs while the client waits)
  def hook(self, method: str, path: str, body: Any) -> None:
    if method != "POST":
      return
    if path.endswith("/wda/tap"):
      x, y = float(body["x"]), float(body["y"])
      self.clock.advance(TAP_SECONDS)
      self._touch(x, y)
    elif path.endswith("/actions"):
      sources = body["actions"]
      presses, release = [], None
      for source in sources:
        position = None
        for item in source["actions"]:
          if item["type"] == "pointerMove":
            position = (item["x"], item["y"])
          elif item["type"] == "pointerDown":
            presses.append(position)
          elif item["type"] == "pointerUp":
            release = position
      total = sum(item.get("duration", 0) for item in sources[0]["actions"])
      self.clock.advance(total / 1000.0)
      if len(presses) == 2:                     # two touches: select, then place
        self._touch(*presses[0])
        self._touch(*presses[1])
      elif len(presses) == 1 and release is not None and release != presses[0]:   # drag
        self._touch(*presses[0])
        self._touch(*release)

  def _slot_at(self, x: float, y: float) -> Optional[int]:
    if y < 0.80 * (H_PT - 1):
      return None
    for slot, sx in self.slot_x.items():
      if abs(x - sx) < 1.0:
        return slot
    return None

  def _touch(self, x: float, y: float) -> None:
    slot = self._slot_at(x, y)
    if slot is not None:
      self.selected = {"slot": slot, "t": self.clock.t}
      return
    if self.selected is None:
      return
    behaviour = dict(self.behaviours[len(self.plays)]) if len(self.plays) < len(self.behaviours) else {}
    kind = behaviour.get("kind", "normal")
    self.plays.append({"slot": self.selected["slot"], "t": self.clock.t, "kind": kind,
                       "refill": behaviour.get("refill", self.refill), "empty_delay": behaviour.get("empty_delay", 0.0)})
    if kind not in ("never_placed", "stuck_rotation", "stale_empty_stuck"):
      self.selected = None

  # -------------------------------------------------- ground truth at capture time t
  def state(self, t: float) -> Dict[str, Any]:
    hand, queue = list(self.hand0), list(self.queue0)
    slots: Dict[int, Any] = {k: ("card", hand[k - 1]) for k in (1, 2, 3, 4)}
    visible_next = queue[0]
    elixir, last = self.elixir0, self.start
    flash = False
    for play in self.plays:
      tp, slot, kind = play["t"], play["slot"], play["kind"]
      if tp > t:
        break
      cost = COSTS[hand[slot - 1]]
      if kind in ("never_placed", "stuck_rotation", "stale_empty_stuck"):
        rotated = list(hand)
        rotated[slot - 1] = queue[0]
        if kind == "stale_empty_stuck" and t < tp + 0.2:
          slots[slot] = ("empty", hand[slot - 1])
          continue
        slots[slot] = ("selected", hand[slot - 1], [queue[1], *rotated] if kind != "never_placed" else None)
        continue
      elixir = min(10.0, elixir + pp.elixir_gain(last - self.start, tp - self.start)) - cost
      last = tp
      if t <= tp + 0.30:
        flash = True
      played, assigned = hand[slot - 1], queue[0]
      if kind == "revert":
        if t < tp + 1.0:
          slots[slot] = ("empty", played)
        else:
          slots[slot] = ("card", played)
          elixir += cost
        continue
      hand[slot - 1] = assigned
      queue = queue[1:] + [played]
      if t < tp + play["empty_delay"]:
        slots[slot] = ("selected", played, None)       # card still flying out of the hand: not EMPTY yet
      elif kind == "never_rotated" or t < tp + play["refill"]:
        slots[slot] = ("empty", played)
      else:
        slots[slot] = ("card", assigned)
        visible_next = queue[0]
    if self.selected is not None and self.selected["t"] <= t and slots[self.selected["slot"]][0] == "card":
      slots[self.selected["slot"]] = ("selected", slots[self.selected["slot"]][1], None)
    elixir = min(10.0, elixir + pp.elixir_gain(last - self.start, t - self.start))
    shown = None if flash else int(math.floor(elixir + 1e-9))
    if self.elixir_display is not None:
      shown = self.elixir_display(t, shown)
    return {"t": t, "time": int(math.floor(t - self.start)), "next": visible_next, "slots": slots,
            "elixir": shown, "true_hand": list(hand), "true_queue": list(queue)}

  # -------------------------------------------------- MJPEG source
  def read_fresh(self) -> Frame:
    self.clock.advance(FRAME_GAP)
    if self.clock.t > self.end:
      raise TimeoutError("simulated MJPEG stream ended")
    captured = self.clock.t
    self.frame_id += 1
    render = self.state(captured)
    image = self.base.copy()
    image[0:24, 200:400] = self.frame_id % 256
    image[24:48, 200:400] = (self.frame_id // 256) % 256
    if self._after_play(self.overlay_after_play, captured):
      y0, y1, x0, x1 = int(RESULT_BOX[2] * H), int(RESULT_BOX[3] * H), int(RESULT_BOX[0] * W), int(RESULT_BOX[1] * W)
      image[y0:y1, x0:x1] = self.result_proof[y0:y1, x0:x1]
    if self._after_play(self.anchor_lost_after_play, captured):
      y0, y1, x0, x1 = int(EXIT_BOX[2] * H), int(EXIT_BOX[3] * H), int(EXIT_BOX[0] * W), int(EXIT_BOX[1] * W)
      image[y0:y1, x0:x1] = 255 - image[y0:y1, x0:x1]
    self.renders[id(image)] = render
    self.images.append(image)
    self.clock.advance(ARRIVAL)
    return Frame(self.frame_id, image, captured)

  def _after_play(self, spec: Optional[Dict[str, float]], captured: float) -> bool:
    if not spec or len(self.plays) < spec["play"]:
      return False
    return captured >= self.plays[spec["play"] - 1]["t"] + spec["after"]

  # -------------------------------------------------- perception of a frame
  def render_of(self, image: Any) -> Dict[str, Any]:
    return self.renders[id(image)]

  @staticmethod
  def raw_correction(render: Dict[str, Any], schema: str = shadow.CARD_CORRECTION_SCHEMA) -> Dict[str, Any]:
    cards = [render["next"]]
    empty = [0.001] * 5
    override = None
    for slot in (1, 2, 3, 4):
      entry = render["slots"][slot]
      cards.append(entry[1])
      if entry[0] == "empty":
        empty[slot] = 0.99
      if entry[0] == "selected" and entry[2] is not None:
        override = entry[2]
    if override is not None:
      cards = list(override)
    raw = {"schema": schema, "accepted": True, "reason": "accepted", "cards": list(cards),
           "hand_costs": [COSTS[card] for card in cards[1:]], "hand_cost_confidence": [0.99] * 4,
           "raw_empty_probability": empty, "hand_score_margin": 5.0, "score_margin": 5.0,
           "min_margin": 2.0, "min_cost_confidence": 0.5}
    if max(empty) >= 0.5:
      raw.update(accepted=False, reason="raw_empty_card")
    return raw

  def similarity(self, before: Any, after: Any, ratio: str) -> List[float]:
    old, new = self.render_of(before)["slots"], self.render_of(after)["slots"]
    scores = []
    for slot in (1, 2, 3, 4):
      reference = old[slot][1] if old[slot][0] == "card" else None
      kind, card = new[slot][0], new[slot][1]
      if kind == "empty":
        scores.append(0.0)
      elif kind == "selected":
        scores.append(0.22 if card == reference else 0.05)
      else:
        scores.append(0.99 if card == reference else 0.05)
    return scores


# ------------------------------------------------------------------ perception / runtime stand-ins
class Corrector:
  set_pending_frame_context = shadow.KnownDeckCardCorrector.set_pending_frame_context
  clear_pending_frame_context = shadow.KnownDeckCardCorrector.clear_pending_frame_context
  _pending_partial_hand = shadow.KnownDeckCardCorrector._pending_partial_hand

  def __init__(self, cycle_class: Any = VerifiedDeckCycle):
    self.deck = DECK
    self.verified_cycle = cycle_class()
    self.cycle_frame_context = None
    self.pending_frame_context = None
    self.expected_hand = None
    self.last_diagnostics = None
    self.process_calls = 0

  def set_expected_hand(self, cards):
    self.expected_hand = None if cards is None else list(cards)

  def reset_verified_cycle(self, episode_id):
    return self.verified_cycle.reset(episode_id)

  def set_cycle_frame_context(self, episode_id, frame_id):
    self.cycle_frame_context = {"episode_id": episode_id, "frame_id": frame_id}

  def process_part3(self, raw: Dict[str, Any]) -> List[str]:
    """The corrector's decision structure for one frame (pending branch real, strict path reduced)."""
    self.process_calls += 1
    result = json.loads(json.dumps(raw))
    if self.pending_frame_context is not None:
      return self._pending_partial_hand(result)
    if result["reason"] == "accepted" and self.cycle_frame_context is not None:
      proof = self.verified_cycle.observe_strict(result, **self.cycle_frame_context)
      result["verified_deck_cycle"] = proof
      if proof.get("valid") is False:
        result.update(accepted=False, reason="verified_deck_cycle_invalid")
      elif proof.get("contradiction_pending"):
        result.update(accepted=False, reason="verified_deck_cycle_contradiction_pending")
    self.last_diagnostics = result
    return list(result["cards"]) if result["accepted"] else [self.deck[0]] * 5


class Aligner:
  def __init__(self):
    self.executed = []

  def record_executed_action(self, event):
    self.executed.append(event)
    return len(self.executed) - 1


class ScriptedPolicy:
  """Inner policy for the real ``EventPolicyBackend``: prefers cards in ``prefs`` order, honours ``blocked``
  exactly like ``live_policy.decide`` (unless ``ignore_blocked``), plays when ``p_play(t) >= tau``."""

  def __init__(self, prefs: Sequence[str], cells: Optional[Dict[str, Sequence[int]]] = None,
               p_play: Callable[[float], float] = lambda t: 0.9, tau: float = 0.5, ignore_blocked: bool = False):
    self.prefs, self.cells, self.p_play, self.tau = list(prefs), dict(cells or {}), p_play, tau
    self.ignore_blocked = ignore_blocked
    self.calls: List[Dict[str, Any]] = []
    self.own = []

  def reset(self):
    self.own = []

  def own_play(self, t, card, x, y):
    self.own.append((round(t, 6), card, x, y))

  def opp_play(self, *args):
    pass

  def decide(self, t, hand, next_card, elixir=None, legal=None, affordable_only=True, blocked=None):
    blocked_set = frozenset(int(k) for k in blocked) if blocked else frozenset()
    order = sorted(range(4), key=lambda k: self.prefs.index(hand[k]) if hand[k] in self.prefs else 99)
    pick = None
    for k in order:
      if k in blocked_set and not self.ignore_blocked:
        continue
      if elixir is None or float(elixir) >= COSTS[hand[k]]:
        pick = k
        break
    p = float(self.p_play(t))
    probs = {hand[k]: (0.7 if k == order[0] else 0.1) for k in range(4)}
    out = {"t": float(t), "p_play": p, "tau": self.tau, "play": False, "card": None, "slot_index": None,
           "x": None, "y": None, "card_probs": probs, "top_card": hand[order[0]], "e_own": elixir, "e_opp": 5.0,
           "history": len(self.own)}
    if blocked_set:
      out["blocked"] = sorted(blocked_set)
    self.calls.append({"t": round(float(t), 6), "hand": list(hand), "elixir": elixir,
                       "blocked": sorted(blocked_set) if blocked is not None else None, "pick": pick})
    if pick is None:
      out["reason"] = "no_affordable_unblocked_card" if blocked_set else "no_affordable_card"
      return out
    x, y = self.cells.get(hand[pick], (9, 24))
    out.update(card=hand[pick], slot_index=pick, x=x, y=y,
               x_probabilities=[1.0 if i == x else 0.0 for i in range(18)],
               y_probabilities=[1.0 if i == y else 0.0 for i in range(32)])
    out["play"] = p >= self.tau
    out["reason"] = "play" if out["play"] else "timing_below_threshold"
    self.calls[-1]["play"] = out["play"]
    self.calls[-1]["card"] = out["card"]
    return out


class Runtime:
  """The slice of ``LiveModelRuntime`` the loop uses; cycle / history methods are the real ones."""

  def __init__(self, live: Any, world: World, clock: Clock, policy: Any, episode_id: str = "e2e-episode",
               shadow_mod: Any = shadow, cycle_class: Any = VerifiedDeckCycle):
    self.live, self.world, self.clock = live, world, clock
    self.shadow = shadow_mod
    self.fast_hand_confirmation = True
    self.policy = policy
    self.corrector = Corrector(cycle_class)
    self.sar = SimpleNamespace(known_deck_card_corrector=self.corrector)
    self.cycle_episode_id = episode_id
    self.corrector.reset_verified_cycle(episode_id)
    self.aligner = Aligner()
    self.unit_pp = None
    self.last_perception_info = None
    self.last_perception_diagnostics = {}
    self.last_timer_source = "ocr"
    self.process_frames: List[int] = []
    self.fast_frames: List[int] = []
    for name in ("begin_verified_play", "confirm_verified_play", "fail_verified_play", "set_expected_hand",
                 "note_own_play", "suggest"):
      setattr(self, name, types.MethodType(getattr(live.LiveModelRuntime, name), self))

  def process(self, captured: Any) -> Any:
    live = self.live
    self.process_frames.append(int(captured.frame_id))
    # slow_frames: {n: extra seconds} for the n-th perception call (1-based) of the run
    self.clock.advance(PERCEPTION + self.world.slow_frames.get(len(self.process_frames), 0.0))
    self.last_perception_info = None
    self.last_perception_diagnostics = {"readiness_reason": "perception_missing_tracker_ids", "card_correction": None}
    self.corrector.set_cycle_frame_context(self.cycle_episode_id, int(captured.frame_id))
    render = self.world.render_of(captured.image)
    cards = self.corrector.process_part3(World.raw_correction(render, self.shadow.CARD_CORRECTION_SCHEMA))
    correction = self.corrector.last_diagnostics
    info = {"time": render["time"], "elixir": render["elixir"], "cards": cards, "card_correction": correction,
            "card2idx": {card: index for index, card in enumerate(DECK)}}
    self.last_perception_info = info
    ready, reason = self.shadow._frame_readiness(info, 1)
    self.last_perception_diagnostics = {"readiness_reason": reason, "card_correction": correction}
    if isinstance(correction, dict) and correction.get("reason") == "verified_deck_cycle_invalid":
      raise live.LiveGateRejected("verified deck cycle contradicted fresh card evidence; stopping")
    if not ready:
      return None
    state = {"time": info["time"], "unit_infos": []}
    self.policy.observe_tick(info, state, float(captured.captured_monotonic))
    return live.PerceptionTick(captured=captured, info=info, state=state, observed_action={}, reward=0.0,
                               detection_count=1, perception_ms=PERCEPTION * 1000.0, sar_ms=0.0,
                               raw_detections=[], policy_units=[], policy_unit_filter=None, timer_source="ocr")

  def read_fast_hand(self, image: Any):
    self.clock.advance(FAST_READ)
    render = self.world.render_of(image)
    raw = World.raw_correction(render, self.shadow.CARD_CORRECTION_SCHEMA)
    prior = self.corrector.cycle_frame_context
    self.corrector.cycle_frame_context = None
    try:
      cards = self.corrector.process_part3(raw)
    finally:
      self.corrector.cycle_frame_context = prior
    return ({"time": render["time"], "cards": cards, "elixir": render["elixir"],
             "card_correction": dict(self.corrector.last_diagnostics)},
            {"schema": training_camp_fast_confirm.FAST_HAND_SCHEMA, "total_ms": FAST_READ * 1000.0,
             "arena_updated": False, "policy_observation_added": False})

  def append_observation(self, tick: Any):
    self.policy.add_observation(tick.state, None, 0.0)
    return SimpleNamespace(previous_action={"card_id": 0, "xy": None}, patches=())


# ------------------------------------------------------------------ one run
class Harness:
  def __init__(self, *, which: str = "new", backend: Optional[str] = None, prefs=("hog-rider", "ice-golem", "the-log",
               "skeletons", "cannon", "musketeer", "ice-spirit", "fireball"), cells=None, p_play=lambda t: 0.9,
               ignore_blocked=False, seed_full_queue: bool = False, world_kwargs: Optional[Dict[str, Any]] = None,
               deps: Optional[str] = None):
    """``which="old"``: backed-up runner, event backend, corrector module and verified cycle (``deps`` overrides
    the corrector / cycle side alone)."""
    self.live = live_module(which)
    self.backend_mod = backend_module(backend or which)
    self.shadow = shadow_module(deps or which)
    self.cycle_mod = cycle_module(deps or which)
    self.clock = Clock()
    self.world = World(self.clock, self.live, **(world_kwargs or {}))
    self.fake = FakeWDA(n_frames=0, hook=self.world.hook)
    self.inner = ScriptedPolicy(prefs, cells, p_play, ignore_blocked=ignore_blocked)
    self.backend = self.backend_mod.EventPolicyBackend(self.inner, min_own_y=17, enemy_half_cards=("fireball",))
    self.runtime = Runtime(self.live, self.world, self.clock, self.backend, shadow_mod=self.shadow,
                           cycle_class=self.cycle_mod.VerifiedDeckCycle)
    self.seed_full_queue = seed_full_queue

  def coordinator_factory(self, loop):
    return PendingPlayCoordinator(self.runtime.corrector, episode_id=self.runtime.cycle_episode_id,
                                  similarity_fn=self.world.similarity, ratio=RATIO)

  def run(self, out_dir: Path, *, max_actions: int = 3, max_seconds: float = 30.0, **loop_kwargs) -> Dict[str, Any]:
    """Returns {"result": run() dict or None, "error": (type, message) or None, ...}."""
    from unittest import mock
    live = self.live
    out_dir.mkdir(parents=True, exist_ok=True)
    patches = [mock.patch.object(live, "time", self.clock.module()),
               mock.patch.object(live, "datetime", self.clock.datetime_class()),
               mock.patch.object(training_camp_fast_confirm, "time", self.clock.module()),
               mock.patch.object(live.os, "getloadavg", return_value=(0.5, 0.5, 0.5)),
               # the runner and the fast verifier see this side's corrector module
               mock.patch.object(live, "shadow", self.shadow),
               mock.patch.object(training_camp_fast_confirm, "shadow", self.shadow)]
    for patch in patches:
      patch.start()
    error = result = None
    client = None
    try:
      client = live.RestrictedWDAClient()
      client.url = self.fake.api_url
      client.session()
      initial = self.runtime.process(self.world.read_fresh())
      if initial is None:
        raise RuntimeError("harness: first frame not ready")
      if self.seed_full_queue:   # harness only (as the offline replay): the verified memory after a few plays
        cycle = self.runtime.corrector.verified_cycle
        cycle.queue = tuple(self.world.queue0)
      guard = live.BattleContinuityGuard(self.world.base, RATIO, self.world.result_proof)
      if loop_kwargs.get("nonblocking_confirmation"):
        loop_kwargs.setdefault("pending_coordinator_factory", self.coordinator_factory)
      self.loop = live.ResidentBattleLoop(
        client=client, source=self.world, runtime=self.runtime,
        feedback=live.ActualActionFeedback(self.runtime.aligner), guard=guard,
        modal_receipt_sha256="a" * 64, episode_receipt_sha256="b" * 64, output_dir=out_dir,
        max_actions=max_actions, max_seconds=max_seconds, decision_stride=1, allow_full_arena=False,
        **loop_kwargs)
      try:
        result = self.loop.run(initial)
      except BaseException as exc:   # the runner's own fail-closed stop
        error = (type(exc).__name__, str(exc))
    finally:
      for patch in reversed(patches):
        patch.stop()
      if client is not None:
        client.http.close()
      self.fake.stop()
      self.fake.api.server_close()
      self.fake.mjpeg.server_close()
    return {"result": result, "error": error}

  # -------------------------------------------------- inspection helpers
  def events(self, out_dir: Path) -> List[Dict[str, Any]]:
    path = out_dir / "events.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

  def input_calls(self) -> List[Any]:
    return [call for call in self.fake.calls if call[0] == "POST" and (call[1].endswith("/wda/tap") or
                                                                         call[1].endswith("/actions"))]


def snapshot_dir(out_dir: Path) -> Dict[str, Any]:
  """Every file under ``out_dir``: text files verbatim (output path normalised), others by sha256."""
  out = {}
  prefix = str(out_dir)
  for path in sorted(out_dir.rglob("*")):
    if not path.is_file():
      continue
    key = str(path.relative_to(out_dir))
    if path.suffix in (".json", ".jsonl"):
      out[key] = path.read_text().replace(prefix, "<OUT>")
    else:
      out[key] = hashlib.sha256(path.read_bytes()).hexdigest()
  return out
