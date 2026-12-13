"""Pure bookkeeping for plays whose confirmation is still outstanding.

No I/O, no models, no phone access.  The live caller keeps every existing
safety gate (foreground app, Training Camp continuity guard, timer guard) and
feeds this tracker one ``EvidenceRead`` per perceived frame that passed
``BattleContinuityGuard.validate`` / ``validate_evidence``.

Each play moves through::

    SENT -> ACCEPTED (early, optional) -> SETTLED (mandatory)   or   FAILED

* ACCEPTED: the played hand slot reads EMPTY (classifier probability
  >= ``EMPTY_MIN_PROBABILITY``) while the unaffected slots still look as on the
  decision frame, on two consecutive evidence reads; the elixir reading is a
  consistency check (see ``elixir_interval``).  Acceptance only lets the bot
  continue; it never makes the played slot selectable.
* SETTLED: the caller's unchanged rotation proof (the same checks the blocking
  verifier uses) on two consecutive reads with the same hand, captured inside
  the settle window, and only after the played slot read EMPTY on a frame
  captured after the end of the gesture.  Only then is the slot usable again.
* FAILED: no settle inside the window, or the slot shows the old card again
  after it had been seen empty.  The caller stops the run exactly as it does
  for an unconfirmed play today; there is no recovery logic here.

Measured basis for the thresholds (analysis_play_lock_20261115): the emptied
slot read EMPTY with p >= 0.955 on 1,263 recorded frames and never (p < 0.2)
on 1,461 "card selected but not placed" frames; the unaffected slots kept an
art similarity >= 0.72 to the decision frame (a different card: <= 0.34); the
elixir digit is hidden by a flash for ~0.3 s after the play.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


SCHEMA = "katacr.pending_play/v1"

# Played slot counts as empty at or above this classifier probability.
EMPTY_MIN_PROBABILITY = 0.90
# An unaffected slot must keep this art similarity to the decision frame and
# must not read empty.
OTHER_SLOT_MIN_SIMILARITY = 0.60
OTHER_SLOT_MAX_EMPTY_PROBABILITY = 0.20
# The elixir digit is unreadable / garbage while the spend animation flashes.
ELIXIR_FLASH_SECONDS = 0.35
# Rotation proof must be captured within this time after the end of the gesture
# (same value as training_camp_live.FAST_CONFIRMATION_WINDOW_SECONDS).
SETTLE_WINDOW_SECONDS = 4.0
# "Slot shows the old card again": similarity to the decision frame, not empty.
REVERT_MIN_SIMILARITY = 0.90
# A refilled slot differs from the decision frame at most this much.
ROTATED_MAX_SIMILARITY = 0.70
# Two proof reads must be distinct frames at least this far apart.
MIN_READ_SPACING_SECONDS = 0.05
# SETTLED only after the played slot read EMPTY (p >= EMPTY_MIN_PROBABILITY) on a frame captured after the
# end of the gesture (coordinator decision 2026-11-16; the rotation validator alone accepted 69 of 1,461
# "card selected, not placed" frames).
SETTLE_REQUIRES_EMPTY_AFTER_GESTURE = True
# ``captured`` is the Mac's MJPEG decode time, not when the phone showed the picture: a frame decoded just after
# the gesture request returned can still show the screen from DURING the gesture.  Only a drag can show the played
# slot EMPTY mid-gesture (with two taps / two_touch the card is merely selected between the touches, and selected
# frames never read EMPTY: 0 of 1,461 at p >= 0.2).  So for plays sent with ``--merged-play-gesture drag`` (and only
# those: ``PendingPlay.lag_margin``) EMPTY sightings, ACCEPT reads and rotation-proof reads count only when captured
# at least this long after the gesture end (coordinator decision 2026-11-16; the real lag is a phone-only unknown).
STREAM_LAG_MARGIN_SECONDS = 0.25
# At each rotation-proof read the played slot must be non-empty and must NOT look like the played card: its art
# similarity to the decision frame's card in that slot must be at most this (None = condition off; measured
# on the recordings, see HANDOFF_STAGE2.md (h4)).
SETTLE_MAX_PLAYED_SLOT_SIMILARITY = None
# Minimum time between the end of one gesture and the start of the next.
PENDING_MIN_INTERVAL_SECONDS = 0.5
# Never more than this many plays without a rotation proof.
MAX_UNSETTLED = 2
# No further play is issued while a play has waited this long for its proof.
NEW_PLAY_MAX_PENDING_AGE_SECONDS = 3.0
ELIXIR_PERIOD_SECONDS = 2.8

STATE_SENT = "sent"
STATE_ACCEPTED = "accepted"
STATE_SETTLED = "settled"
STATE_FAILED = "failed"


def elixir_gain(start: float, end: float) -> float:
  """Elixir generated between match times ``start`` and ``end`` (seconds).

  Identical to ``event_policy/tdata.gain`` (x1 until 120 s, x2 until 240 s,
  x3 afterwards, 2.8 s per elixir at x1); a unit test compares the two.
  """
  total = 0.0
  for low, high, rate in ((0.0, 120.0, 1.0), (120.0, 240.0, 2.0), (240.0, 1e9, 3.0)):
    total += max(0.0, min(end, high) - max(start, low)) * rate
  return total / ELIXIR_PERIOD_SECONDS


def _finite(value: Any) -> Optional[float]:
  if isinstance(value, bool):
    return None
  try:
    number = float(value)
  except (TypeError, ValueError, OverflowError):
    return None
  return number if math.isfinite(number) else None


def _exact_int(value: Any) -> Optional[int]:
  number = _finite(value)
  if number is None or number != int(number):
    return None
  return int(number)


@dataclass
class EvidenceRead:
  """What one guarded frame showed.  Slots are 1..4; index 0 of
  ``empty_probability`` is the Next thumbnail (unused here)."""

  frame_id: int
  captured: float
  # None when the hand could not be read at all on this frame.
  empty_probability: Optional[Sequence[float]] = None
  # action_id -> art similarity of hand slots 1..4 to that play's decision frame.
  similarity: Dict[str, Sequence[float]] = field(default_factory=dict)
  # Cost badge read of hand slots 1..4 (argmax 1..4) and its confidence.
  hand_costs: Optional[Sequence[Any]] = None
  hand_cost_confidence: Optional[Sequence[Any]] = None
  elixir: Any = None
  # action_id -> {"accepted": bool, "cards": [next, h1..h4]} from the caller's
  # unchanged rotation validator, evaluated against that play's pre-play hand.
  rotation: Dict[str, Dict[str, Any]] = field(default_factory=dict)

  def empty(self, slot: int) -> Optional[float]:
    values = self.empty_probability
    if not isinstance(values, (list, tuple)) or len(values) != 5:
      return None
    return _finite(values[slot])

  def sim(self, action_id: str, slot: int) -> Optional[float]:
    values = self.similarity.get(action_id)
    if not isinstance(values, (list, tuple)) or len(values) != 4:
      return None
    return _finite(values[slot - 1])


@dataclass
class PendingPlay:
  action_id: str
  slot: int
  card: str
  cost: int
  pre_cards: Tuple[str, ...]
  pre_elixir: int
  decision_frame_id: int
  decision_captured: float
  decision_game_time: int
  gesture_start: float
  gesture_end: float
  expected_new_cost: Optional[int] = None
  # Slots whose content on this play's decision frame was already in transition.
  exempt_slots: Tuple[int, ...] = ()
  # Stream-lag margin for this play's evidence: STREAM_LAG_MARGIN_SECONDS for a drag gesture, 0 otherwise.
  lag_margin: float = 0.0
  state: str = STATE_SENT
  order: int = 0
  # --- evidence bookkeeping
  last_frame_id: Optional[int] = None
  seen_empty: bool = False
  first_empty: Optional[Dict[str, Any]] = None
  # Settle guard (coordinator decision 2026-11-16): the played slot must have read EMPTY at least once on a
  # frame captured after the END of this play's gesture before any rotation proof may count.
  seen_empty_after_gesture: bool = False
  settle_blocked_reads: int = 0
  settle_blocked_slot_content: int = 0
  slot_streak: List[Dict[str, Any]] = field(default_factory=list)
  elixir_veto: Optional[Dict[str, Any]] = None
  accepted: Optional[Dict[str, Any]] = None
  revert_streak: List[Dict[str, Any]] = field(default_factory=list)
  rotated_streak: List[Dict[str, Any]] = field(default_factory=list)
  slot_rotated: Optional[Dict[str, Any]] = None
  settle_streak: List[Dict[str, Any]] = field(default_factory=list)
  settled: Optional[Dict[str, Any]] = None
  failed: Optional[Dict[str, Any]] = None
  # End of the latest later gesture sent while this play was unsettled.
  overlap_gesture_end: Optional[float] = None
  overlap_gesture_start: Optional[float] = None
  reads: int = 0

  @property
  def unsettled(self) -> bool:
    return self.state in (STATE_SENT, STATE_ACCEPTED)

  @property
  def own_deadline(self) -> float:
    return self.gesture_end + SETTLE_WINDOW_SECONDS

  @property
  def full_deadline(self) -> float:
    """Capture deadline of the rotation proof.

    While a later play's slot is empty the hand cannot show this play's
    rotation proof, so the proof window follows the later gesture; the slot
    itself must still have been refilled inside this play's own window.
    """
    latest = self.gesture_end if self.overlap_gesture_end is None else max(self.gesture_end, self.overlap_gesture_end)
    return latest + SETTLE_WINDOW_SECONDS

  def summary(self, now: Optional[float] = None) -> Dict[str, Any]:
    out = {
      "action_id": self.action_id, "slot": self.slot, "card": self.card, "cost": self.cost, "state": self.state,
      "reads": self.reads, "seen_empty": self.seen_empty, "seen_empty_after_gesture": self.seen_empty_after_gesture,
      "accepted": self.accepted is not None,
      "slot_rotated": self.slot_rotated is not None, "elixir_veto": self.elixir_veto is not None,
      "overlapped": self.overlap_gesture_end is not None,
    }
    if now is not None:
      out["age_ms"] = (now - self.gesture_end) * 1000.0
    return out


def elixir_interval(play: PendingPlay, captured: float) -> Tuple[int, int]:
  """Displayed elixir values consistent with "this play happened".

  ``[pre - cost, min(10, floor(pre + 1 - cost + regen))]`` where ``regen`` is
  the elixir generated between the decision frame's capture and this read.
  The decision frame's integer timer may lag the match clock by up to one
  second, so the later clock (more regeneration near the x2 / x3 switches) is
  used for the upper bound.
  """
  elapsed = max(0.0, float(captured) - play.decision_captured)
  start = float(play.decision_game_time) + 1.0
  regen = elixir_gain(start, start + elapsed)
  low = play.pre_elixir - play.cost
  high = min(10, int(math.floor(play.pre_elixir + 1 - play.cost + regen + 1e-9)))
  return low, max(low, high)


class PendingPlayTracker:
  """State machine for at most ``MAX_UNSETTLED`` plays awaiting their proof."""

  def __init__(self):
    self.plays: List[PendingPlay] = []
    self._order = 0
    self.last_gesture_end: float = -math.inf

  # ---- queries
  @property
  def unsettled(self) -> List[PendingPlay]:
    return [play for play in self.plays if play.unsettled]

  def has_unsettled(self) -> bool:
    return any(play.unsettled for play in self.plays)

  def unsettled_slots(self) -> Tuple[int, ...]:
    return tuple(play.slot for play in self.plays if play.unsettled)

  def get(self, action_id: str) -> Optional[PendingPlay]:
    for play in self.plays:
      if play.action_id == action_id:
        return play
    return None

  def snapshot(self, now: Optional[float] = None) -> List[Dict[str, Any]]:
    return [play.summary(now) for play in self.plays if play.unsettled]

  def may_send(self, now: float, *, early_proof: bool, pipelined: bool,
               min_interval: float = PENDING_MIN_INTERVAL_SECONDS) -> Tuple[bool, Optional[str]]:
    """May another play be issued now?  ``(False, reason)`` never stops the run."""
    if now - self.last_gesture_end < min_interval:
      return False, "minimum_action_interval"
    pending = self.unsettled
    if not pending:
      return True, None
    if len(pending) >= MAX_UNSETTLED:
      return False, "two_plays_unsettled"
    if any(now - play.gesture_end > NEW_PLAY_MAX_PENDING_AGE_SECONDS for play in pending):
      return False, "pending_settle_overdue"
    for play in pending:
      if play.state == STATE_ACCEPTED and early_proof:
        continue
      if pipelined:
        continue
      return False, ("play_not_accepted" if early_proof else "play_unsettled")
    return True, None

  def tick_elixir_plausible(self, read: EvidenceRead) -> Tuple[bool, Dict[str, Any]]:
    """Is this frame's elixir reading usable to authorise another play?

    Readable, after the flash of the most recent unsettled play, and inside
    that play's "happened" interval.  (The reading that play was decided on
    already had to be plausible for the plays before it.)
    """
    pending = self.unsettled
    if not pending:
      return True, {"reason": "no_pending_play"}
    last = max(pending, key=lambda play: play.order)
    value = _exact_int(read.elixir)
    low, high = elixir_interval(last, read.captured)
    proof = {"elixir": value, "interval": [low, high], "action_id": last.action_id,
             "since_gesture_ms": (read.captured - last.gesture_end) * 1000.0}
    if value is None:
      return False, {**proof, "reason": "elixir_unreadable"}
    if read.captured <= last.gesture_end + ELIXIR_FLASH_SECONDS:
      return False, {**proof, "reason": "elixir_flash_period"}
    if not low <= value <= high:
      return False, {**proof, "reason": "elixir_outside_expected_interval"}
    return True, {**proof, "reason": "plausible"}

  @staticmethod
  def sent_play_rule(play: PendingPlay, read: EvidenceRead) -> Tuple[bool, Dict[str, Any]]:
    """Evidence on ONE read that ``play`` (still SENT) happened, strong enough to send another play before its
    ACCEPT (``--pipelined-plays``).  Both are required on the same read:
      * the played slot reads EMPTY (p >= EMPTY_MIN_PROBABILITY), on a read captured after the gesture end and,
        for a drag play, after its stream-lag margin (the same counting rules as ACCEPT / the settle guard);
      * the elixir reading is readable, after the flash, and strictly below the play's pre-play reading, i.e.
        below every value the bar could show had the play NOT happened (it never drops without a play).
    One misread digit alone, or an EMPTY slot without the drop, is not enough (review 2026-11-16)."""
    value = _exact_int(read.elixir)
    captured = _finite(read.captured)
    empty = read.empty(play.slot)
    proof: Dict[str, Any] = {"action_id": play.action_id, "elixir": value, "played_slot_empty_probability": empty,
                             "unplayed_minimum": play.pre_elixir}
    if captured is None or captured <= play.gesture_end or (
        play.lag_margin > 0 and captured < play.gesture_end + play.lag_margin):
      return False, {**proof, "reason": "read_not_after_gesture"}
    if empty is None or empty < EMPTY_MIN_PROBABILITY:
      return False, {**proof, "reason": "played_slot_not_empty"}
    if value is None:
      return False, {**proof, "reason": "elixir_unreadable"}
    if captured <= play.gesture_end + ELIXIR_FLASH_SECONDS:
      return False, {**proof, "reason": "elixir_flash_period"}
    if not value < play.pre_elixir:
      return False, {**proof, "reason": "elixir_not_below_unplayed_values"}
    return True, {**proof, "reason": "slot_empty_and_elixir_spent"}

  def sent_plays_evidence(self, read: EvidenceRead) -> Tuple[bool, Dict[str, Any]]:
    """``--pipelined-plays`` only: may a play be issued now while earlier plays are still SENT?  Only if
    ``sent_play_rule`` holds for every SENT play on this read; otherwise the caller waits for ACCEPTED.
    Never stops the run."""
    sent = [play for play in self.unsettled if play.state == STATE_SENT]
    if not sent:
      return True, {"reason": "no_sent_play"}
    proofs = []
    for play in sent:
      ok, proof = self.sent_play_rule(play, read)
      proofs.append(proof)
      if not ok:
        return False, {"reason": proof["reason"], "sent": proofs}
    return True, {"reason": "slot_empty_and_elixir_spent", "sent": proofs}

  # ---- transitions
  def register(self, play: PendingPlay) -> PendingPlay:
    """Record a play whose gesture has just been sent.  Raises ``ValueError``
    on a caller bug (the caller turns that into its fail-closed exit)."""
    if play.slot not in (1, 2, 3, 4) or len(play.pre_cards) != 5:
      raise ValueError("pending play needs a hand slot 1..4 and five pre-play cards")
    if not isinstance(play.cost, int) or isinstance(play.cost, bool) or play.cost < 1:
      raise ValueError("pending play needs a positive integer cost")
    margin = _finite(play.lag_margin)
    if margin is None or not 0.0 <= margin <= 2.0:
      raise ValueError("pending play lag margin must be finite and in [0, 2] s")
    if _exact_int(play.pre_elixir) is None or not math.isfinite(play.gesture_end):
      raise ValueError("pending play needs an integer pre-play elixir and a finite gesture time")
    if play.gesture_end < play.gesture_start or play.gesture_start < play.decision_captured:
      raise ValueError("pending play times are out of order")
    pending = self.unsettled
    if len(pending) >= MAX_UNSETTLED:
      raise ValueError("too many unsettled plays")
    if self.get(play.action_id) is not None:
      raise ValueError("action id reused")
    if play.slot in [other.slot for other in pending]:
      raise ValueError("played slot is still unsettled")
    play.exempt_slots = tuple(sorted({other.slot for other in pending}))
    for other in pending:
      other.overlap_gesture_end = play.gesture_end
      if other.overlap_gesture_start is None:
        other.overlap_gesture_start = play.gesture_start
    self._order += 1
    play.order = self._order
    play.state = STATE_SENT
    self.plays.append(play)
    self.last_gesture_end = play.gesture_end
    return play

  def observe(self, read: EvidenceRead) -> List[Dict[str, Any]]:
    """Feed one guarded frame; returns the transitions it caused, in order."""
    events: List[Dict[str, Any]] = []
    for play in sorted(self.unsettled, key=lambda item: item.order):
      self._observe_play(play, read, events)
      if events and events[-1]["event"] == "play_failed":
        break
    return events

  def fail_all(self, reason: str, **extra: Any) -> List[Dict[str, Any]]:
    """Mark every unsettled play failed (battle ended, guard stop, ...)."""
    events = []
    for play in self.unsettled:
      play.state = STATE_FAILED
      play.failed = {"reason": reason, **extra}
      events.append(self._event("play_failed", play, reason=reason, **extra))
    return events

  # ---- internals
  @staticmethod
  def _event(name: str, play: PendingPlay, **extra: Any) -> Dict[str, Any]:
    return {"event": name, "schema": SCHEMA, "action_id": play.action_id, "slot": play.slot, "card": play.card,
            "cost": play.cost, "state": play.state, **extra}

  def _slot_evidence(self, play: PendingPlay, read: EvidenceRead) -> Dict[str, Any]:
    empty = read.empty(play.slot)
    skip = set(play.exempt_slots) | {other.slot for other in self.plays if other.unsettled} | {play.slot}
    others = []
    others_ok = empty is not None
    for slot in (1, 2, 3, 4):
      if slot in skip:
        continue
      similarity, slot_empty = read.sim(play.action_id, slot), read.empty(slot)
      ok = (similarity is not None and slot_empty is not None and
            similarity >= OTHER_SLOT_MIN_SIMILARITY and slot_empty < OTHER_SLOT_MAX_EMPTY_PROBABILITY)
      others.append({"slot": slot, "similarity": similarity, "empty_probability": slot_empty, "ok": ok})
      others_ok = others_ok and ok
    slot_empty_ok = empty is not None and empty >= EMPTY_MIN_PROBABILITY
    return {"hand_read": empty is not None, "played_slot_empty_probability": empty, "played_slot_empty": slot_empty_ok,
            "other_slots": others, "other_slots_unchanged": others_ok, "ok": bool(slot_empty_ok and others_ok)}

  def _elixir_evidence(self, play: PendingPlay, read: EvidenceRead) -> Dict[str, Any]:
    low, high = elixir_interval(play, read.captured)
    value = _exact_int(read.elixir)
    post_flash = read.captured > play.gesture_end + ELIXIR_FLASH_SECONDS
    # After a later gesture started, a reading can no longer be attributed to this play alone.
    attributable = play.overlap_gesture_start is None or read.captured < play.overlap_gesture_start
    readable = value is not None and 0 <= value <= 10
    inside = bool(readable and attributable and low <= value <= high)
    above = bool(readable and attributable and post_flash and value > high)
    return {"elixir": value if readable else None, "interval": [low, high], "post_flash": post_flash,
            "attributable": attributable, "inside": inside, "above_after_flash": above}

  def _observe_play(self, play: PendingPlay, read: EvidenceRead, events: List[Dict[str, Any]]) -> None:
    frame_id = _exact_int(read.frame_id)
    captured = _finite(read.captured)
    if frame_id is None or captured is None:
      return
    if frame_id <= play.decision_frame_id or captured <= play.gesture_start:
      return                                     # not a post-gesture frame of this play
    if play.last_frame_id is not None and frame_id <= play.last_frame_id:
      return                                     # replayed frame: never evidence
    # --- deadlines are judged on capture time, never on processing time
    if captured > play.full_deadline:
      self._fail(play, events, "settle_deadline", frame_id=frame_id, captured=captured)
      return
    if (play.overlap_gesture_end is not None and captured > play.own_deadline and
        play.slot_rotated is None):
      self._fail(play, events, "slot_not_refilled_in_own_window", frame_id=frame_id, captured=captured)
      return
    play.last_frame_id = frame_id
    play.reads += 1
    row = {"frame_id": frame_id, "captured": captured, "since_gesture_ms": (captured - play.gesture_end) * 1000.0}
    slot = self._slot_evidence(play, read)
    elixir = self._elixir_evidence(play, read)

    # --- early proof (never needed for the settle)
    if elixir["above_after_flash"] and play.accepted is None and play.elixir_veto is None:
      play.elixir_veto = {**row, **elixir}
    # reads decoded inside the stream-lag margin may show the screen from during the gesture: they never count
    # as EMPTY sightings for the settle guard / refill, ACCEPT reads or proof reads (they still count for the
    # fail-only checks: revert, deadlines)
    margin = play.lag_margin
    after_lag = margin <= 0 or captured >= play.gesture_end + margin
    if slot["played_slot_empty"]:
      if not play.seen_empty:
        play.first_empty = dict(row)
      play.seen_empty = True
      if captured > play.gesture_end and after_lag:
        play.seen_empty_after_gesture = True
    if not after_lag:
      pass
    elif slot["ok"]:
      entry = {**row, "slot_evidence": slot, "elixir_evidence": elixir}
      if play.slot_streak and captured - play.slot_streak[-1]["captured"] < MIN_READ_SPACING_SECONDS:
        play.slot_streak[-1] = entry             # same instant: not an independent second read
      else:
        play.slot_streak.append(entry)
      play.slot_streak = play.slot_streak[-2:]
    else:
      play.slot_streak = []
    if (play.accepted is None and play.state == STATE_SENT and len(play.slot_streak) == 2 and
        play.elixir_veto is None and
        any(item["elixir_evidence"]["inside"] for item in play.slot_streak)):
      play.accepted = {"rule": "empty_slot_x2_elixir_consistent/v1", "reads": [dict(item) for item in play.slot_streak]}
      play.state = STATE_ACCEPTED
      events.append(self._event("play_accepted", play, proof=play.accepted,
                                since_gesture_ms=row["since_gesture_ms"]))

    # --- the slot shows the old card again after it had been empty
    own_similarity, own_empty = read.sim(play.action_id, play.slot), read.empty(play.slot)
    old_card_back = (play.seen_empty and own_similarity is not None and own_empty is not None and
                     own_similarity >= REVERT_MIN_SIMILARITY and own_empty < OTHER_SLOT_MAX_EMPTY_PROBABILITY)
    play.revert_streak = (play.revert_streak + [dict(row, similarity=own_similarity)])[-2:] if old_card_back else []
    if len(play.revert_streak) == 2:
      self._fail(play, events, "slot_shows_old_card_again", reads=list(play.revert_streak))
      return

    # --- slot-level refill (only decisive when a later play overlaps)
    refilled = ((play.seen_empty if margin <= 0 else play.seen_empty_after_gesture) and own_similarity is not None and own_empty is not None and
                own_empty < OTHER_SLOT_MAX_EMPTY_PROBABILITY and own_similarity <= ROTATED_MAX_SIMILARITY)
    if refilled and play.expected_new_cost is not None:
      costs, confidence = read.hand_costs, read.hand_cost_confidence
      badge = _exact_int(costs[play.slot - 1]) if isinstance(costs, (list, tuple)) and len(costs) == 4 else None
      sure = _finite(confidence[play.slot - 1]) if isinstance(confidence, (list, tuple)) and len(confidence) == 4 else None
      refilled = badge == play.expected_new_cost and sure is not None and sure >= 0.5
    play.rotated_streak = (play.rotated_streak + [dict(row, similarity=own_similarity)])[-2:] if refilled else []
    if play.slot_rotated is None and len(play.rotated_streak) == 2:
      play.slot_rotated = {"reads": list(play.rotated_streak)}

    # --- settle: the caller's rotation proof for this play, or for a later play
    # (whose pre-play hand already contains this play's rotation).  Proof reads
    # must be captured after the end of the gesture they prove, as in the
    # blocking verifier: between the touches the selected (raised) card can
    # read as the exact rotation (replay 2026-11-16: 69 of 1,461 between.png
    # frames pass the unchanged validator; 3 of 104 recorded plays "settled"
    # ~300 ms before their gesture ended when this was not enforced).
    verdict, kind = None, None
    for other in sorted(self.plays, key=lambda item: item.order):
      if other.order < play.order or not (other is play or other.unsettled):
        continue
      if captured <= other.gesture_end or (other.lag_margin > 0 and captured < other.gesture_end + other.lag_margin):
        continue                                 # proof read before (or inside the lag margin after) that gesture
      candidate = read.rotation.get(other.action_id)
      if isinstance(candidate, dict) and candidate.get("accepted") is True:
        cards = candidate.get("cards")
        if isinstance(cards, (list, tuple)) and len(cards) == 5:
          verdict, kind = candidate, other.action_id
          break
    if verdict is None:
      play.settle_streak = []
      return
    if SETTLE_REQUIRES_EMPTY_AFTER_GESTURE and not play.seen_empty_after_gesture:
      # A stuck selected (raised) card can pass the unchanged rotation validator (replay 2026-11-16:
      # 69 of 1,461 between frames); a real placement empties the slot first (728/728 replayed plays).
      play.settle_streak = []
      play.settle_blocked_reads += 1
      return
    slot_content_ok = own_empty is not None and own_empty < OTHER_SLOT_MAX_EMPTY_PROBABILITY
    if SETTLE_MAX_PLAYED_SLOT_SIMILARITY is not None:
      slot_content_ok = (slot_content_ok and own_similarity is not None and
                         own_similarity <= SETTLE_MAX_PLAYED_SLOT_SIMILARITY)
    if not slot_content_ok:
      # the played slot is empty, unreadable, or still shows the played (raised) card: not a rotation
      play.settle_streak = []
      play.settle_blocked_slot_content += 1
      return
    signature = (kind, tuple(verdict["cards"][1:5]))
    entry = {**row, "proof_of": kind, "cards": list(verdict["cards"]), "signature": [kind, list(signature[1])],
             "checks": verdict.get("checks"), "elixir": elixir["elixir"],
             "played_slot_similarity": own_similarity, "played_slot_empty_probability": own_empty}
    if play.settle_streak and play.settle_streak[-1]["signature"] == entry["signature"]:
      if captured - play.settle_streak[-1]["captured"] < MIN_READ_SPACING_SECONDS:
        play.settle_streak[-1] = entry
      else:
        play.settle_streak = (play.settle_streak + [entry])[-2:]
    else:
      play.settle_streak = [entry]
    if len(play.settle_streak) == 2:
      play.settled = {"rule": "rotation_proof_x2/v1", "reads": [dict(item) for item in play.settle_streak],
                      "accepted_early": play.accepted is not None}
      play.state = STATE_SETTLED
      events.append(self._event("play_settled", play, proof=play.settled,
                                since_gesture_ms=row["since_gesture_ms"]))

  def _fail(self, play: PendingPlay, events: List[Dict[str, Any]], reason: str, **extra: Any) -> None:
    detail = "accepted_but_never_rotated" if play.accepted is not None else "never_accepted"
    if reason == "slot_shows_old_card_again":
      detail = "reverted_after_empty"
    play.state = STATE_FAILED
    play.failed = {"reason": reason, "detail": detail, **extra}
    events.append(self._event("play_failed", play, reason=reason, detail=detail,
                              accepted_early=play.accepted is not None, seen_empty=play.seen_empty,
                              seen_empty_after_gesture=play.seen_empty_after_gesture,
                              settle_blocked_reads=play.settle_blocked_reads,
                              settle_blocked_slot_content=play.settle_blocked_slot_content, **extra))
