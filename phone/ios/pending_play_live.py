"""Runner side of the opt-in non-blocking play confirmation (``training_camp_live.py`` flags
``--nonblocking-confirmation``, ``--early-play-proof``, ``--pipelined-plays``, ``--pending-min-interval``,
``--merged-play-gesture``).  Never imported when every one of those flags is off: the default
``ResidentBattleLoop.run`` / ``_execute`` path is untouched.

Play states (``pending_play.py``)::

    SENT -> ACCEPTED (early, optional) -> SETTLED (mandatory)   or   FAILED (the run stops)

What changes against the default blocking path (exact list: HANDOFF_STAGE2.md section (c)):

* no blocking verification loop after the gesture; every later perceived frame that passed the
  Training Camp guard (``validate`` for decision frames, ``validate_evidence`` for every other frame
  while a play is unsettled) feeds the tracker through ``PendingPlayCoordinator``;
* the play enters policy history / the event backend / ``actions`` at the end of the gesture;
* the next play waits for SETTLED (``--nonblocking-confirmation`` alone), for ACCEPTED
  (``--early-play-proof``) or may be sent while SENT (``--pipelined-plays``), always at least
  ``--pending-min-interval`` after the end of the previous gesture; at most two unsettled plays;
* a tick decided while a play is unsettled must have the unaffected slots verified, the projected
  Next known and a readable, plausible elixir reading; otherwise it is observation-only;
* unsettled slots are blocked in the event backend and refused again here before any input.

Every failure (deadline, slot shows the old card again, slot not refilled in its own window, guard
stop, battle end, time budget) stops the run exactly like an unconfirmed play does today.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

IOS_DIR = Path(__file__).resolve().parent
if str(IOS_DIR) not in sys.path:
  sys.path.insert(0, str(IOS_DIR))

import pending_play as pp  # noqa: E402
from pending_play_coordinator import CoordinatorRefused, PendingPlayCoordinator  # noqa: E402

SCHEMA = "katacr.pending_play_live/v1"

# ---------------------------------------------------------------- merged gesture (--merged-play-gesture)
MERGED_GESTURE_CHOICES = ("two_touch", "drag")
# The three gesture timings, in one place.  Unverified on the phone (see HANDOFF_STAGE2.md (i)).
TOUCH_HOLD_MS = 50          # press duration of each touch (two_touch) / before the drag starts (drag)
TWO_TOUCH_GAP_MS = 150      # lift of the card touch -> press of the arena touch (two_touch)
DRAG_MOVE_MS = 200          # card -> arena cell move duration (drag)
# Images kept for proof files while a play is unsettled.
MAX_CACHED_IMAGES = 48


def merged_gesture_actions(kind: str, card_points: Sequence[float], arena_points: Sequence[float]
                           ) -> List[Dict[str, Any]]:
  """W3C pointer actions for one ``POST /session/{sid}/actions`` request.

  ``two_touch``: two touch sources so no pointer ever moves while pressed between the two places
  (a single source moving between the taps could drag the selected card).  Tick-synchronised:
  finger 1 presses the card for ``TOUCH_HOLD_MS`` and lifts, both wait ``TWO_TOUCH_GAP_MS``, then
  finger 2 presses the arena cell for ``TOUCH_HOLD_MS`` and lifts.
  ``drag``: one touch source pressed on the card, moved to the cell in ``DRAG_MOVE_MS``, released.
  """
  def point(values: Sequence[float]) -> Tuple[float, float]:
    x, y = float(values[0]), float(values[1])
    if not (math.isfinite(x) and math.isfinite(y)):
      raise ValueError("gesture point is not finite")
    return x, y

  card, arena = point(card_points), point(arena_points)

  def move(xy: Tuple[float, float], duration: int = 0) -> Dict[str, Any]:
    return {"type": "pointerMove", "duration": int(duration), "origin": "viewport", "x": xy[0], "y": xy[1]}

  def pause(ms: int) -> Dict[str, Any]:
    return {"type": "pause", "duration": int(ms)}

  down = {"type": "pointerDown", "button": 0}
  up = {"type": "pointerUp", "button": 0}
  if kind == "two_touch":
    first = [move(card), dict(down), pause(TOUCH_HOLD_MS), dict(up), pause(TWO_TOUCH_GAP_MS),
             pause(0), pause(0), pause(TOUCH_HOLD_MS), pause(0)]
    second = [pause(0), pause(0), pause(TOUCH_HOLD_MS), pause(0), pause(TWO_TOUCH_GAP_MS),
              move(arena), dict(down), pause(TOUCH_HOLD_MS), dict(up)]
    return [
      {"type": "pointer", "id": "finger1", "parameters": {"pointerType": "touch"}, "actions": first},
      {"type": "pointer", "id": "finger2", "parameters": {"pointerType": "touch"}, "actions": second},
    ]
  if kind == "drag":
    return [{"type": "pointer", "id": "finger1", "parameters": {"pointerType": "touch"},
             "actions": [move(card), dict(down), pause(TOUCH_HOLD_MS), move(arena, DRAG_MOVE_MS), dict(up)]}]
  raise ValueError(f"unknown merged gesture {kind!r}")


def gesture_limits(one_action: Any, slot: int, ratio: str, min_y: int, width: float, height: float,
                   min_gap_ms: int = TWO_TOUCH_GAP_MS) -> Dict[str, Any]:
  """Allowed touch boxes in WDA points: the hand-slot box of ``slot`` (``CARD_BOXES`` inside ``PART3``) and the
  arena box of grid rows ``min_y..31`` (the limits the two-tap path enforces: own half ``y >= MIN_LIVE_OWN_Y``
  unless the full arena is allowed for this card).  Pure geometry from ``training_camp_one_action``."""
  if slot not in (1, 2, 3, 4) or ratio not in one_action.PART3 or ratio not in one_action.PART2 or not 0 <= min_y <= 31:
    raise ValueError("gesture limits need a hand slot 1..4, a supported ratio and a grid row 0..31")
  px, py, pw, ph = one_action.PART3[ratio]
  bx, by, bw, bh = one_action.CARD_BOXES[slot]
  card = (px + pw * bx, py + ph * by, px + pw * (bx + bw), py + ph * (by + bh))
  ox, oy = one_action.GRID_PIXEL_ORIGIN
  ex, ey = one_action.GRID_PIXEL_END
  cell_h = (ey - oy) / one_action.GRID_SIZE[1]
  gw, gh = one_action.GRID_IMAGE_SIZE
  ax, ay, aw, ah = one_action.PART2[ratio]
  arena = (ax + aw * ox / gw, ay + ah * (oy + min_y * cell_h) / gh, ax + aw * ex / gw, ay + ah * ey / gh)

  def points(box):
    return (box[0] * (width - 1), box[1] * (height - 1), box[2] * (width - 1), box[3] * (height - 1))
  return {"card_box": points(card), "arena_box": points(arena), "min_gap_ms": int(min_gap_ms),
          "slot": slot, "min_y": int(min_y)}


def builtin_gesture_limits(one_action: Any, width: float, height: float, min_own_y: int) -> Dict[str, Any]:
  """The client's own limits, from module constants only: the four hand-slot boxes and the own-half arena box
  (rows ``min_own_y``..31), the ratio taken from the screen size in points."""
  ratio = None
  value = max(width, height) / min(width, height)
  for name, (low, high) in one_action.SUPPORTED_RATIOS.items():
    if low <= value <= high:
      ratio = name
  if ratio is None:
    raise ValueError("unsupported screen ratio for a gesture")
  per_slot = {slot: gesture_limits(one_action, slot, ratio, min_own_y, width, height) for slot in (1, 2, 3, 4)}
  return {"slot_boxes": {slot: limits["card_box"] for slot, limits in per_slot.items()},
          "arena_box": per_slot[1]["arena_box"], "min_gap_ms": TWO_TOUCH_GAP_MS, "min_y": int(min_own_y)}


def limits_within(limits: Any, builtin: Dict[str, Any]) -> None:
  """Caller limits may only narrow the built-in ones (raises ``ValueError`` on any widening)."""
  def inside(box, outer):
    return (isinstance(box, (list, tuple)) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box) and
            outer[0] <= box[0] <= box[2] <= outer[2] and outer[1] <= box[1] <= box[3] <= outer[3])
  if not isinstance(limits, dict):
    raise ValueError("gesture limits are required")
  if not any(inside(limits.get("card_box"), box) for box in builtin["slot_boxes"].values()):
    raise ValueError("card box is not inside one hand slot")
  if not inside(limits.get("arena_box"), builtin["arena_box"]):
    raise ValueError("arena box is not inside the own-half arena")
  gap = limits.get("min_gap_ms")
  if isinstance(gap, bool) or not isinstance(gap, int) or gap < builtin["min_gap_ms"]:
    raise ValueError("minimum gap below the built-in minimum")


def _inside(point: Optional[Tuple[float, float]], box: Sequence[float]) -> bool:
  return point is not None and box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def validate_gesture_actions(actions: Any, width: float, height: float, limits: Dict[str, Any]) -> Dict[str, Any]:
  """Last check before ``/actions`` is sent (raises ``ValueError``).

  Shape: one or two touch pointer sources, only move / down / up / pause, integer durations in [0, 1000] ms,
  viewport points inside the screen, equal-length sources (tick synchronised), <= 2 s in total.
  Content (``limits`` from ``gesture_limits``): every press is preceded by a pointerMove of the same source since
  its last release; either two presses in two different sources without any move while pressed (card press inside
  the chosen slot's box, then the placement press inside the allowed arena box, not overlapping and at least
  ``min_gap_ms`` after the card release), or one drag (press inside the slot box, exactly one move while pressed,
  released inside the arena box).  Anything else is refused."""
  if not isinstance(limits, dict) or not {"card_box", "arena_box", "min_gap_ms"} <= set(limits):
    raise ValueError("gesture limits are required")
  if not isinstance(actions, list) or not 1 <= len(actions) <= 2:
    raise ValueError("gesture needs one or two pointer sources")
  lengths = set()
  for source in actions:
    if (not isinstance(source, dict) or source.get("type") != "pointer" or
        (source.get("parameters") or {}).get("pointerType") != "touch" or not isinstance(source.get("actions"), list)):
      raise ValueError("only touch pointer sources are allowed")
    lengths.add(len(source["actions"]))
  if len(lengths) != 1:
    raise ValueError("pointer sources must have equal length (tick synchronised)")
  ticks = lengths.pop()
  durations = []
  for index in range(ticks):
    longest = 0
    for source in actions:
      item = source["actions"][index]
      kind = item.get("type") if isinstance(item, dict) else None
      if kind not in ("pointerMove", "pointerDown", "pointerUp", "pause"):
        raise ValueError(f"gesture action {kind!r} is not allowed")
      duration = item.get("duration", 0) if kind in ("pause", "pointerMove") else 0
      if isinstance(duration, bool) or not isinstance(duration, int) or not 0 <= duration <= 1000:
        raise ValueError("gesture durations must be integers in [0, 1000] ms")
      longest = max(longest, duration)
    durations.append(longest)
  starts = [sum(durations[:index]) for index in range(ticks)]
  total = sum(durations)
  if total > 2000:
    raise ValueError("gesture must last at most 2 s")
  presses = []
  for number, source in enumerate(actions):
    position, moved, pressed = None, False, None
    for index, item in enumerate(source["actions"]):
      kind = item["type"]
      if kind == "pointerMove":
        x, y = item.get("x"), item.get("y")
        if (item.get("origin") != "viewport" or isinstance(x, bool) or isinstance(y, bool) or
            not isinstance(x, (int, float)) or not isinstance(y, (int, float)) or
            not (math.isfinite(x) and math.isfinite(y)) or not 0 <= x <= width - 1 or not 0 <= y <= height - 1):
          raise ValueError("gesture point outside the screen")
        position, moved = (float(x), float(y)), True
        if pressed is not None:
          pressed["moves"] += 1
      elif kind == "pointerDown":
        if pressed is not None:
          raise ValueError("pointer pressed twice")
        if not moved or position is None:
          raise ValueError("press without a preceding pointerMove in the same source")
        pressed = {"source": number, "down": starts[index], "down_at": position, "moves": 0}
      elif kind == "pointerUp":
        if pressed is None:
          raise ValueError("pointer released without a press")
        pressed.update(up=starts[index], up_at=position)
        presses.append(pressed)
        pressed, moved = None, False
    if pressed is not None:
      raise ValueError("gesture leaves a pointer pressed")
  presses.sort(key=lambda press: press["down"])
  if len(presses) == 2:
    first, second = presses
    if first["source"] == second["source"]:
      raise ValueError("two presses must use two touch sources (no move between taps on one source)")
    if first["moves"] or second["moves"]:
      raise ValueError("a tap must not move while pressed")
    if not _inside(first["down_at"], limits["card_box"]):
      raise ValueError("card press outside the chosen hand slot")
    if not _inside(second["down_at"], limits["arena_box"]):
      raise ValueError("placement press outside the allowed arena box")
    if second["down"] < first["up"]:
      raise ValueError("the two presses overlap")
    if second["down"] - first["up"] < int(limits["min_gap_ms"]):
      raise ValueError("gap between the two presses below the configured minimum")
    return {"presses": 2, "total_ms": total, "gap_ms": second["down"] - first["up"]}
  if len(presses) == 1:
    press = presses[0]
    if press["moves"] != 1:
      raise ValueError("a single press must be a drag with exactly one move")
    if not _inside(press["down_at"], limits["card_box"]):
      raise ValueError("drag starts outside the chosen hand slot")
    if not _inside(press["up_at"], limits["arena_box"]):
      raise ValueError("drag ends outside the allowed arena box")
    return {"presses": 1, "total_ms": total}
  raise ValueError("gesture must contain one drag or two taps")


# ---------------------------------------------------------------- configuration
@dataclass(frozen=True)
class PipelineConfig:
  early_play_proof: bool = False
  pipelined_plays: bool = False
  min_interval: float = pp.PENDING_MIN_INTERVAL_SECONDS
  merged_gesture: Optional[str] = None

  def describe(self) -> Dict[str, Any]:
    return {"schema": SCHEMA, "nonblocking_confirmation": True, "early_play_proof": self.early_play_proof,
            "pipelined_plays": self.pipelined_plays, "pending_min_interval": self.min_interval,
            "merged_play_gesture": self.merged_gesture,
            "gesture_timings_ms": ({"touch_hold": TOUCH_HOLD_MS, "two_touch_gap": TWO_TOUCH_GAP_MS,
                                    "drag_move": DRAG_MOVE_MS} if self.merged_gesture else None)}


def default_coordinator(loop: Any, live: Any) -> PendingPlayCoordinator:
  corrector = loop.runtime.sar.known_deck_card_corrector
  return PendingPlayCoordinator(
    corrector, episode_id=loop.runtime.cycle_episode_id,
    similarity_fn=live.ResidentBattleLoop._hand_art_similarity, ratio=loop.guard.ratio)


class LivePendingPlays:
  """Per-battle glue between ``ResidentBattleLoop`` and ``PendingPlayCoordinator``."""

  def __init__(self, loop: Any, live: Any, config: PipelineConfig, log: Any, coordinator: PendingPlayCoordinator):
    self.loop, self.live, self.config, self.log = loop, live, config, log
    self.coordinator = coordinator
    self.tracker = coordinator.tracker
    self.records: Dict[str, Dict[str, Any]] = {}
    self.images: Dict[int, Any] = {}
    self.reported_failures: set = set()
    self.counts = {"plays_sent": 0, "accepted": 0, "settled": 0, "failed": 0, "evidence_frames": 0,
                   "observation_only_ticks": 0}
    self.play_to_play_ms: List[float] = []
    self.last_gesture_end: Optional[float] = None
    self.last_read: Any = None
    self.authorised_frame: Optional[int] = None

  # ------------------------------------------------------------- queries
  def has_unsettled(self) -> bool:
    return self.tracker.has_unsettled()

  def unsettled_slots(self) -> Tuple[int, ...]:
    return self.tracker.unsettled_slots()

  def snapshot(self) -> List[Dict[str, Any]]:
    return self.tracker.snapshot(self.live.time.monotonic())

  def summary(self) -> Dict[str, Any]:
    return {**self.config.describe(), **self.counts, "play_to_play_ms": list(self.play_to_play_ms)}

  def _write(self, row: Dict[str, Any]) -> None:
    self.log.write(json.dumps(self.live._jsonable(row), separators=(",", ":")) + "\n")

  # ------------------------------------------------------------- frames
  def prepare(self, captured: Any) -> None:
    """Before perception of a resident frame (inert / context cleared when nothing is unsettled)."""
    self.coordinator.prepare_frame(captured.image, int(captured.frame_id))
    if self.coordinator.fatal is not None:
      self.coordinator.finish_frame()
      self.raise_if_fatal()

  def finish(self) -> None:
    self.coordinator.finish_frame()

  def observe(self, captured: Any, info: Any, gate: Dict[str, Any]) -> Tuple[Tuple[bool, str], Any, Optional[Dict[str, Any]]]:
    """Feed one guarded frame captured while a play was unsettled.  Never raises for a failed play:
    the caller writes its row first and then calls ``raise_if_fatal``."""
    frame_id = int(captured.frame_id)
    read = self.coordinator.evidence(frame_id, float(captured.captured_monotonic), info if isinstance(info, dict) else None)
    usable = self.coordinator.tick_usable(read, info if isinstance(info, dict) else None)
    self.images[frame_id] = captured.image
    while len(self.images) > MAX_CACHED_IMAGES:
      self.images.pop(next(iter(self.images)))
    self.counts["evidence_frames"] += 1
    self.last_read = read
    out = self.coordinator.observe(read)
    for event in out["events"]:
      self._on_event(event, frame_id, gate)
    for item in out["cycle"]:
      self._on_cycle(item)
    self._report_new_failures()
    return usable, read, out["fatal"]

  @staticmethod
  def evidence_summary(read: Any, usable: Tuple[bool, str]) -> Dict[str, Any]:
    return {"frame_id": read.frame_id, "empty_probability": read.empty_probability, "elixir": read.elixir,
            "similarity": read.similarity, "hand_costs": read.hand_costs,
            "rotation": {key: {"accepted": value.get("accepted"), "cards": value.get("cards"), "reason": value.get("reason")}
                         for key, value in read.rotation.items()},
            "tick_usable": bool(usable[0]), "tick_usable_reason": usable[1]}

  def raise_if_fatal(self) -> None:
    fatal = self.coordinator.fatal
    if fatal is None:
      return
    self._report_new_failures()
    raise self.live.LiveGateRejected(
      "Clash Royale did not confirm the model placement (non-blocking confirmation: "
      f"{fatal.get('kind')}:{fatal.get('reason')}); stopping")

  # ------------------------------------------------------------- decisions
  def decision_gate(self, pending_at_frame: bool, usable: Optional[Tuple[bool, str]], read: Any = None,
                    frame_id: Optional[int] = None) -> Tuple[bool, Dict[str, Any]]:
    """May this tick ask the policy at all?  Never stops the run."""
    loop = self.loop
    now = self.live.time.monotonic()
    self.authorised_frame = None
    proof: Dict[str, Any] = {"pending_at_frame": pending_at_frame, "unsettled_slots": list(self.unsettled_slots())}
    if loop.actions >= loop.max_actions:
      return False, {**proof, "allowed": False, "reason": "max_actions_reached_waiting_for_settle"}
    if pending_at_frame and (usable is None or usable[0] is not True):
      self.counts["observation_only_ticks"] += 1
      return False, {**proof, "allowed": False, "reason": usable[1] if usable else "pending_evidence_missing"}
    ok, reason = self.tracker.may_send(now, early_proof=self.config.early_play_proof,
                                       pipelined=self.config.pipelined_plays, min_interval=self.config.min_interval)
    if not ok:
      return False, {**proof, "allowed": False, "reason": reason}
    if self.config.pipelined_plays:
      spent, spent_proof = self._sent_plays_spent(read)
      proof["sent_play_evidence"] = spent_proof
      if not spent:
        return False, {**proof, "allowed": False, "reason": spent_proof["reason"]}
    self.authorised_frame = frame_id
    policy = getattr(loop.runtime, "policy", None)
    if getattr(policy, "event_backend", False):
      policy.blocked_slots = tuple(self.unsettled_slots())
    return True, {**proof, "allowed": True, "reason": "pending_tick_usable" if pending_at_frame else "no_pending_play"}

  def _sent_plays_spent(self, read: Any) -> Tuple[bool, Dict[str, Any]]:
    """--pipelined-plays: a play while an earlier one is only SENT needs, on this tick, its slot EMPTY and the elixir
    below every unplayed value (``pp.PendingPlayTracker.sent_play_rule``)."""
    if not any(play.state == pp.STATE_SENT for play in self.tracker.unsettled):
      return True, {"reason": "no_sent_play"}
    if read is None:
      return False, {"reason": "pending_evidence_missing"}
    return self.tracker.sent_plays_evidence(read)

  # ------------------------------------------------------------- execution
  def execute(self, pending: Any, tick: Any, before_gate: Dict[str, Any]) -> Dict[str, Any]:
    """Gates, cycle binding, one gesture, bookkeeping at gesture end, tracker registration."""
    live, loop = self.live, self.loop
    time = live.time
    action = live.one_action.SafeAction(pending.action["slot"], pending.action["x"], pending.action["y"], 0)
    full_arena = loop.allow_full_arena or pending.card in live.ENEMY_HALF_TARGET_CARDS
    try:
      action.validate(allow_full_arena=full_arena)
    except Exception as exc:  # argparse.ArgumentTypeError, as in _execute_impl
      raise live.LiveGateRejected(str(exc)) from exc
    if not full_arena and action.y < live.MIN_LIVE_OWN_Y:
      raise live.LiveGateRejected(f"live own-half placement must use y >= {live.MIN_LIVE_OWN_Y} to clear the river")
    cards = list(tick.info["cards"])
    elixir = int(tick.info["elixir"])
    if cards[action.slot] != pending.card:
      raise live.LiveGateRejected("selected slot changed before the scheduled action")
    if elixir < pending.cost:
      raise live.LiveGateRejected("insufficient elixir before the scheduled action")
    if action.slot in self.unsettled_slots():
      # The backend never offers a blocked slot; this is the runner's own second check.  No input.
      return {"event": "candidate_refused_before_input", "reason": "slot_unsettled", "taps_sent": 0,
              "suggestion_id": pending.suggestion_id}
    if time.monotonic() - loop.last_action_monotonic < loop.minimum_action_interval:
      raise live.LiveGateRejected("action cooldown was not satisfied")
    ok, reason = self.tracker.may_send(time.monotonic(), early_proof=self.config.early_play_proof,
                                       pipelined=self.config.pipelined_plays, min_interval=self.config.min_interval)
    if not ok:
      raise live.LiveGateRejected(f"pending-play send gate refused after the decision gate: {reason}")
    if self.config.pipelined_plays and any(play.state == pp.STATE_SENT for play in self.tracker.unsettled):
      # a play while an earlier one is only SENT: only on the tick the decision gate authorised with a spent reading
      read = self.last_read if self.last_read is not None and self.last_read.frame_id == int(tick.captured.frame_id) else None
      spent, spent_proof = self._sent_plays_spent(read)
      if not spent or self.authorised_frame != int(tick.captured.frame_id):
        raise live.LiveGateRejected(f"pipelined send refused after the decision gate: {spent_proof.get('reason')}")
    action_id = pending.suggestion_id
    pre_cards = list(tick.info["cards"])
    taps_or_gesture_sent = False
    try:
      try:
        cycle_proof = self.coordinator.begin_cycle(action_id, action.slot, pre_cards)
      except CoordinatorRefused as exc:
        raise live.LiveGateRejected(f"verified deck cycle cannot bind this action; no taps sent ({exc})") from exc
      live._assert_clash_foreground(loop.client, "before_model_action")
      card_relative, arena_relative = loop._centered_action_points(action, before_gate["ratio"])
      width, height = loop.client.size_points()
      card_points = (card_relative[0] * (width - 1), card_relative[1] * (height - 1))
      arena_points = (arena_relative[0] * (width - 1), arena_relative[1] * (height - 1))
      action_dir = loop.output_dir / f"action_{loop.actions + 1:03d}"
      action_dir.mkdir(parents=True, exist_ok=False)
      live._save_image(action_dir / "before.png", tick.captured.image)
      source_frame = {
        "frame_id": int(tick.captured.frame_id), "game_time": int(tick.info["time"]),
        "captured_at": live._frame_captured_at(tick.captured), "evidence_file": "before.png",
        "evidence_sha256": live._sha256_file(action_dir / "before.png"),
      }
      timing: Dict[str, Any] = {}
      between_gate = None
      # The merged gesture is used only for own-half cells (the client's built-in limits allow nothing else); an
      # enemy-half target (Fireball / --allow-full-arena) keeps the unchanged two-tap path with its between gate.
      merged = self.config.merged_gesture if action.y >= live.MIN_LIVE_OWN_Y else None
      # only a drag can show the slot EMPTY mid-gesture: stream-lag margin for drag plays only
      lag_margin = pp.STREAM_LAG_MARGIN_SECONDS if merged == "drag" else 0.0
      if merged is None:
        # Unchanged two-tap gesture with its between-tap frame gate.
        gesture_start = time.monotonic()
        tap1_started = time.perf_counter()
        taps_or_gesture_sent = True
        loop.client.tap_points(*card_points)
        timing["tap1_ms"] = (time.perf_counter() - tap1_started) * 1000.0
        between = loop.source.read_fresh()
        live._assert_clash_foreground(loop.client, "between_model_taps")
        between_gate = loop.guard.validate(between, None)
        live._save_image(action_dir / "between.png", between.image)
        live._assert_clash_foreground(loop.client, "before_model_place")
        tap2_started = time.perf_counter()
        loop.client.tap_points(*arena_points)
        timing["tap2_ms"] = (time.perf_counter() - tap2_started) * 1000.0
        gesture_end = time.monotonic()
        gesture = {"kind": "two_taps", "requests": 2}
      else:
        payload = merged_gesture_actions(merged, card_points, arena_points)
        limits = gesture_limits(live.one_action, action.slot, before_gate["ratio"], live.MIN_LIVE_OWN_Y, width, height)
        validate_gesture_actions(payload, width, height, limits)            # also re-checked by the client
        live._assert_clash_foreground(loop.client, "before_merged_gesture")   # immediately before the gesture
        gesture_start = time.monotonic()
        started = time.perf_counter()
        taps_or_gesture_sent = True
        loop.client.perform_actions(payload, limits)
        timing["gesture_ms"] = (time.perf_counter() - started) * 1000.0
        gesture_end = time.monotonic()
        gesture = {"kind": merged, "requests": 1, "timings_ms": self.config.describe()["gesture_timings_ms"],
                   "limits": limits}
      timing["source_frame_to_place_ms"] = max(0.0, gesture_end - float(tick.captured.captured_monotonic)) * 1000.0
      # Bookkeeping at the END of the gesture (decision 5): before any proof.
      history_index = loop.feedback.record_executed_action(card_id=action.slot, xy=[action.x, action.y], offset=0)
      note_own_play = getattr(loop.runtime, "note_own_play", None)
      if callable(note_own_play):
        note_own_play(pending.card, (action.x, action.y), gesture_end)
      loop.last_action_monotonic = gesture_end
      loop.actions += 1
      try:
        sent = self.coordinator.register_tracker(
          decision_image=tick.captured.image, cycle_proof=cycle_proof,
          action_id=action_id, slot=action.slot, card=pending.card, cost=int(pending.cost),
          pre_cards=tuple(pre_cards), pre_elixir=elixir, decision_frame_id=int(tick.captured.frame_id),
          decision_captured=float(tick.captured.captured_monotonic), decision_game_time=int(tick.info["time"]),
          gesture_start=float(gesture_start), gesture_end=float(gesture_end),
          expected_new_cost=live.shadow.HOG_26_COSTS.get(pre_cards[0]),
          lag_margin=lag_margin)
      except CoordinatorRefused as exc:
        raise live.LiveGateRejected(f"gesture sent but the play could not be tracked; stopping ({exc})") from exc
    except BaseException as exc:
      if self.coordinator.cycle.invalid_reason is None:
        self.coordinator.cycle.fail_play(action_id, f"{type(exc).__name__}:{exc}")
      raise
    if self.last_gesture_end is not None:
      self.play_to_play_ms.append((gesture_end - self.last_gesture_end) * 1000.0)
    self.last_gesture_end = gesture_end
    self.counts["plays_sent"] += 1
    result = {
      "event": "play_sent",
      "schema": SCHEMA,
      "verification_mode": "nonblocking",
      "suggestion_id": action_id,
      "action": list(action.values()),
      "recognized_card": pending.card,
      "recognized_elixir_cost": pending.cost,
      "game_time": int(tick.info["time"]),
      "model_source_frame": source_frame,
      **timing,
      "gesture": gesture,
      "card_points": list(card_points),
      "arena_points": list(arena_points),
      "before_gate": before_gate,
      "between_gate": between_gate,
      "actual_action_raw_history_index": history_index,
      "pre_cards": pre_cards,
      "pre_elixir": elixir,
      "card_consumed_confirmed": False,
      "placement_confirmed": False,
      "pending": {"state": pp.STATE_SENT, "exempt_slots": sent.get("exempt_slots"),
                  "lag_margin_s": self.tracker.get(action_id).lag_margin,        # the value the tracker actually holds
                  "unsettled_at_send": [item["action_id"] for item in self.tracker.snapshot() if item["action_id"] != action_id]},
      "verified_deck_cycle": {"begin": cycle_proof, "confirmation": None},
      "evidence_dir": str(action_dir),
    }
    self.records[action_id] = {"dir": action_dir, "result": result, "gesture_end": gesture_end}
    live._atomic_json(action_dir / "result.json", result)
    self._write({"event": "play_sent", "action_id": action_id, "action_dir": action_dir.name, "slot": action.slot,
                 "card": pending.card, "cost": pending.cost, "gesture": gesture["kind"],
                 "exempt_slots": sent.get("exempt_slots"), "pending_plays": self.snapshot()})
    return result

  # ------------------------------------------------------------- events
  def _save_proof(self, record: Dict[str, Any], frame_ids: Sequence[int], stem: str) -> List[Optional[str]]:
    names = []
    for index, frame_id in enumerate(frame_ids, start=1):
      image = self.images.get(int(frame_id))
      if image is None:
        names.append(None)
        continue
      name = f"{stem}_{index}.png"
      self.live._save_image(record["dir"] / name, image)
      names.append(name)
    return names

  def _on_event(self, event: Dict[str, Any], frame_id: int, gate: Dict[str, Any]) -> None:
    action_id = event["action_id"]
    record = self.records.get(action_id)
    name = event["event"]
    row = {**event, "frame_id": frame_id, "gate": gate,
           "action_dir": record["dir"].name if record else None}
    if record is not None:
      result = record["result"]
      pending = result.setdefault("pending", {})
      pending["state"] = event.get("state")
      if name == "play_accepted":
        self.counts["accepted"] += 1
        reads = [item["frame_id"] for item in event["proof"]["reads"]]
        pending["accepted"] = event["proof"]
        pending["accepted_ms"] = event.get("since_gesture_ms")
        pending["accept_files"] = self._save_proof(record, reads, "accept")
      elif name == "play_settled":
        self.counts["settled"] += 1
        reads = [item["frame_id"] for item in event["proof"]["reads"]]
        pending["settled"] = event["proof"]
        pending["settled_ms"] = event.get("since_gesture_ms")
        pending["settle_files"] = self._save_proof(record, reads, "settle")
        if reads and reads[-1] in self.images:
          self.live._save_image(record["dir"] / "after.png", self.images[reads[-1]])
        result.update(event="action_executed", card_consumed_confirmed=True, placement_confirmed=True)
      elif name == "play_failed":
        self.counts["failed"] += 1
        self.reported_failures.add(action_id)
        pending["failed"] = {key: event.get(key) for key in ("reason", "detail", "accepted_early", "seen_empty",
                                                            "seen_empty_after_gesture", "settle_blocked_reads")}
        if frame_id in self.images:
          self.live._save_image(record["dir"] / "after.png", self.images[frame_id])
        result.update(event="action_rejected_by_game", card_consumed_confirmed=False, placement_confirmed=False)
      self.live._atomic_json(record["dir"] / "result.json", result)
    elif name == "play_failed":
      self.reported_failures.add(action_id)
    self._write(row)

  def _on_cycle(self, item: Dict[str, Any]) -> None:
    for action_id in item.get("action_ids") or ():
      record = self.records.get(action_id)
      if record is not None:
        record["result"].setdefault("verified_deck_cycle", {})["confirmation"] = item.get("proof")
        self.live._atomic_json(record["dir"] / "result.json", record["result"])
    self._write({"event": "pending_cycle_confirm", "action_ids": item.get("action_ids"), "proof": item.get("proof")})

  def _report_new_failures(self) -> None:
    """Plays failed by the coordinator's own fail-closed path (their events are not returned)."""
    for play in self.tracker.plays:
      if play.state == pp.STATE_FAILED and play.action_id not in self.reported_failures:
        event = {"event": "play_failed", "schema": pp.SCHEMA, "action_id": play.action_id, "slot": play.slot,
                 "card": play.card, "cost": play.cost, "state": play.state, **(play.failed or {})}
        self._on_event(event, -1, {"reason": "failed_with_another_play"})

  def end_battle(self, reason: str, **extra: Any) -> None:
    """Battle end / guard stop / budget end with an unsettled play: fail every one (never raises)."""
    out = self.coordinator.end_battle(reason)
    for event in out["events"]:
      self._on_event({**event, **extra}, -1, {"reason": reason})
    self._report_new_failures()


def run_pipelined(loop: Any, initial_tick: Any) -> Dict[str, Any]:
  """``ResidentBattleLoop.run`` for ``--nonblocking-confirmation`` (and the flags that require it).

  Same order of gates as the default loop for every frame and every candidate; the differences
  are listed in the module docstring and in HANDOFF_STAGE2.md (c)."""
  live = sys.modules[type(loop).__module__]
  time = live.time
  config: PipelineConfig = loop.pipeline
  started = time.monotonic()
  current = initial_tick
  stop_reason = None
  with loop.events_path.open("w", encoding="utf-8", buffering=1) as log:
    factory = getattr(loop, "pending_coordinator_factory", None)
    coordinator = factory(loop) if callable(factory) else default_coordinator(loop, live)
    pipe = LivePendingPlays(loop, live, config, log, coordinator)
    loop.pending_plays = pipe
    log.write(json.dumps(live._jsonable({"event": "play_pipeline_config", **config.describe()}),
                         separators=(",", ":")) + "\n")
    try:
      while ((loop.actions < loop.max_actions or pipe.has_unsettled()) and
             time.monotonic() - started < loop.max_seconds):
        pending_at_frame = False
        usable: Optional[Tuple[bool, str]] = None
        fatal = None
        if current is None:
          captured = loop.source.read_fresh()
          live._assert_clash_foreground(loop.client, "resident_frame")
          result_score = loop.guard.result_overlay_score(captured.image)
          if result_score is not None and result_score >= .92:
            live._save_image(loop.output_dir / "result_overlay.png", captured.image)
            if pipe.has_unsettled():
              pipe.end_battle("battle_ended_with_unsettled_play", result_overlay_score=result_score,
                              overlay_frame_id=int(captured.frame_id))
              raise live.LiveGateRejected("Training Camp result overlay with an unsettled play; stopping")
            log.write(json.dumps({
              "event": "battle_finished", "reason": "result_overlay",
              "frame_id": int(captured.frame_id), "result_overlay_score": result_score,
            }) + "\n")
            stop_reason = "result_overlay"
            break
          pending_at_frame = pipe.has_unsettled()
          pipe.prepare(captured)
          try:
            current = loop._process_with_rejection_evidence(captured)
          finally:
            pipe.finish()
          if current is None:
            skipped = {"event": "frame_skipped", "reason": "perception_not_ready",
                       **loop.runtime.last_perception_diagnostics}
            if pending_at_frame:
              info = getattr(loop.runtime, "last_perception_info", None)
              timer_source = getattr(loop.runtime, "last_timer_source", "ocr")
              gate = loop.guard.validate_evidence(captured, live._guard_timer(info, timer_source))
              usable, read, fatal = pipe.observe(captured, info, gate)
              skipped.update(frame_id=int(captured.frame_id), evidence_gate=gate,
                             pending_evidence=pipe.evidence_summary(read, usable))
            skipped["pending_plays"] = pipe.snapshot()
            log.write(json.dumps(live._jsonable(skipped), separators=(",", ":")) + "\n")
            pipe.raise_if_fatal()
            continue
        loop.frames += 1
        live._assert_clash_foreground(loop.client, "resident_decision")
        decision_age = max(0.0, time.monotonic() - float(current.captured.captured_monotonic))
        if decision_age > loop.max_frame_age_seconds:
          skipped = {
            "event": "frame_skipped",
            "reason": "decision_frame_stale_after_perception",
            "frame_id": int(current.captured.frame_id),
            "captured_at": live._frame_captured_at(current.captured),
            "game_time": live._finite_timer(current.info.get("time")),
            "timer_source": current.timer_source,
            "frame_age_ms": decision_age * 1000.0,
            "perception_ms": current.perception_ms,
            **live._perception_telemetry(loop.runtime),
          }
          gate = None
          if loop.history_include_stale_frames:
            gate = skipped["observation_gate"] = loop.guard.validate_evidence(
              current.captured, live._guard_timer(current.info, current.timer_source))
            alignment = loop.runtime.append_observation(current)
            loop.observations_only += 1
            skipped["event"] = "observation_only"
            skipped["appended_to_history"] = True
            skipped["aligned_previous_action"] = alignment.previous_action
          if pending_at_frame:
            if gate is None:
              gate = loop.guard.validate_evidence(
                current.captured, live._guard_timer(current.info, current.timer_source))
              skipped["evidence_gate"] = gate
            usable, read, fatal = pipe.observe(current.captured, current.info, gate)
            skipped["pending_evidence"] = pipe.evidence_summary(read, usable)
          skipped["pending_plays"] = pipe.snapshot()
          log.write(json.dumps(live._jsonable(skipped), separators=(",", ":")) + "\n")
          pipe.raise_if_fatal()
          current = None
          continue
        gate = loop.guard.validate(current.captured, live._guard_timer(current.info, current.timer_source))
        read = None
        if pending_at_frame:
          usable, read, fatal = pipe.observe(current.captured, current.info, gate)
        opponent_units = [
          unit for unit in current.policy_units
          if unit.get("side") == "opponent" and not unit.get("is_tower")
        ]
        row: Dict[str, Any] = {
          "event": "decision_tick",
          "frame_id": int(current.captured.frame_id),
          "captured_at": live._frame_captured_at(current.captured),
          "decision_at": live.datetime.now(live.timezone.utc).isoformat(),
          "game_time": int(current.info["time"]),
          "timer_source": current.timer_source,
          "cards": list(current.info["cards"]),
          "card_correction": current.info.get("card_correction"),
          "elixir": int(current.info["elixir"]),
          "detections": current.detection_count,
          "opponent_perception": {
            "raw_detections": [
              detection for detection in current.raw_detections
              if detection.get("side") == "opponent" and not detection.get("is_tower")
            ],
            "policy_units": opponent_units,
            **loop._opponent_unit_changes(opponent_units),
          },
          "perception_ms": current.perception_ms,
          **live._perception_telemetry(loop.runtime),
          "sar_ms": current.sar_ms,
          "policy_unit_filter": current.policy_unit_filter,
          "gate": gate,
        }
        if read is not None:
          row["pending_evidence"] = pipe.evidence_summary(read, usable)
        row["pending_plays"] = pipe.snapshot()
        if fatal is not None:
          log.write(json.dumps(live._jsonable(row), separators=(",", ":")) + "\n")
          pipe.raise_if_fatal()
        unit_pp = getattr(loop.runtime, "unit_pp", None)
        if unit_pp is not None:
          row["unit_postprocess_stats"] = dict(unit_pp.pp.stats)
        if loop.frames % loop.decision_stride == 0:
          alignment = loop.runtime.append_observation(current)
          loop.decisions += 1
          row["aligned_previous_action"] = alignment.previous_action
          allowed, gate_proof = pipe.decision_gate(pending_at_frame, usable, read, int(current.captured.frame_id))
          row["pending_gate"] = gate_proof
          candidate = None
          if allowed:
            policy_started = time.perf_counter()
            candidate = loop.runtime.suggest()
            row["policy_ms"] = (time.perf_counter() - policy_started) * 1000.0
            event_decision = getattr(getattr(loop.runtime, "policy", None), "last_decision", None)
            if event_decision is not None:
              row["event_policy_decision"] = event_decision
          row["decision_age_after_policy_ms"] = max(
            0.0, time.monotonic() - float(current.captured.captured_monotonic)) * 1000.0
          if candidate is not None:
            row["raw_candidate"] = candidate
            if loop.author_full_elixir_release:
              from policy_execution_rules import author_full_elixir_release
              candidate, rule_proof = author_full_elixir_release(
                candidate, int(current.info["elixir"]), enabled=True,
                live_delay_bound=loop.max_predicted_delay, minimum_elixir=loop.elixir_release_threshold)
              row["execution_rule"] = rule_proof
              row["effective_candidate"] = candidate
            slot = int(candidate["slot"])
            cards = list(current.info["cards"])
            card = cards[slot]
            if loop.position_decode != "argmax":
              from policy_execution_rules import policy_position_decode
              candidate, decode_proof = policy_position_decode(
                candidate, loop.position_decode,
                own_half_only=not loop.allow_full_arena and card not in live.ENEMY_HALF_TARGET_CARDS,
                min_own_y=live.MIN_LIVE_OWN_Y, card=card, placement_prior=loop.placement_prior,
                prior_beta=loop.placement_prior_beta)
              row["position_decode"] = decode_proof
              row["effective_candidate"] = candidate
            cost = live.shadow.HOG_26_COSTS.get(card)
            candidate = loop._threat_release(row, current, card, candidate, cost)
            if slot in pipe.unsettled_slots():
              row["candidate_rejected"] = "slot_unsettled"
            elif not isinstance(cost, int) or cost <= 0:
              row["candidate_rejected"] = "unknown_card_cost"
            elif int(current.info["elixir"]) < cost:
              row["candidate_rejected"] = "insufficient_elixir"
            elif (not loop.allow_full_arena and card not in live.ENEMY_HALF_TARGET_CARDS and
                  int(candidate["y"]) < live.MIN_LIVE_OWN_Y):
              row["candidate_rejected"] = "outside_configured_own_half"
            elif int(candidate["delay"]) > loop.max_predicted_delay:
              row["candidate_rejected"] = "delay_above_live_bound"
            elif loop._spell_targeting_refuses(row, card, candidate):
              row["candidate_rejected"] = "spell_value_below_threshold"
            else:
              candidate = row.pop("spell_candidate", candidate)
              event = loop._suggestion_event(current, candidate, card, cost)
              immediate = live.PendingAction(action=dict(candidate), card=card, cost=cost,
                                             suggestion_id=event["suggestion_id"])
              row["suggestion"] = event
              if time.monotonic() - loop.last_action_monotonic < loop.minimum_action_interval:
                row["candidate_rejected"] = "minimum_action_interval"
              elif time.monotonic() - float(current.captured.captured_monotonic) > loop.max_frame_age_seconds:
                row["candidate_rejected"] = "decision_frame_stale_after_policy"
              else:
                row["execution"] = pipe.execute(immediate, current, gate)
        log.write(json.dumps(live._jsonable(row), separators=(",", ":")) + "\n")
        current = None
      if pipe.has_unsettled():
        raise live.LiveGateRejected("run time budget ended with an unsettled play; stopping")
    except BaseException as exc:
      try:
        if pipe.has_unsettled():
          pipe.end_battle("run_stopped_with_unsettled_play", stop_error=f"{type(exc).__name__}: {exc}")
        else:
          pipe._report_new_failures()
        log.write(json.dumps(live._jsonable({"event": "play_pipeline_stopped", "error_type": type(exc).__name__,
                                             "error": str(exc), **pipe.summary()}), separators=(",", ":")) + "\n")
      except Exception:   # never mask the original stop
        pass
      raise
    log.write(json.dumps(live._jsonable({"event": "play_pipeline_summary", **pipe.summary()}),
                         separators=(",", ":")) + "\n")
  if stop_reason is None:
    stop_reason = "max_actions" if loop.actions >= loop.max_actions else "max_seconds"
  return {
    "actions": loop.actions,
    "decisions": loop.decisions,
    "observations_only": loop.observations_only,
    "frames": loop.frames,
    "elapsed_seconds": time.monotonic() - started,
    "stop_reason": stop_reason,
    "events_jsonl": str(loop.events_path),
    "play_pipeline": pipe.summary(),
  }
