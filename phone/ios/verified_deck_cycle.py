"""Conservative, episode-local memory of an ordinary eight-card deck cycle.

This module performs no inference and no phone I/O.  Unknown queue positions
stay ``None``: neither the classifier's best guess nor a complement-of-deck
guess may fill them.  A queue position is learned only when it becomes Next
and passes the original strict five-card recognition gate.

The live caller must reset on every new Training Camp episode, bind reads to
fresh frame IDs after its existing foreground/continuity checks, call
``begin_play`` before sending the two taps, then ``confirm_play`` only with
the live verifier's two independent rotation proofs.  A failed/uncertain play
must call ``fail_play``.  While a play is pending, ordinary reads cannot change
or use this memory.  Contradictions latch it invalid until an explicit reset.
"""

from __future__ import annotations

import json
import math
import copy
from collections import Counter
from typing import Any, Dict, Optional, Sequence, Tuple


SCHEMA = "katacr.verified_deck_cycle/v1"
CORRECTION_SCHEMA = "katacr.known_deck_card_correction/v1"
DEFAULT_DECK = (
  "cannon", "musketeer", "ice-golem", "the-log", "hog-rider",
  "skeletons", "ice-spirit", "fireball",
)
DEFAULT_COSTS = dict(zip(DEFAULT_DECK, (3, 4, 2, 2, 4, 1, 1, 4)))


def _finite(value: Any) -> Optional[float]:
  if isinstance(value, bool):
    return None
  try:
    number = float(value)
  except (TypeError, ValueError, OverflowError):
    return None
  return number if math.isfinite(number) else None


def _frame_id(value: Any) -> Optional[int]:
  number = _finite(value)
  return int(number) if number is not None and number >= 0 and number == int(number) else None


class VerifiedDeckCycle:
  """A four-slot hand plus ordered four-slot draw queue, never guessed."""

  def __init__(
    self, *, deck: Sequence[str] = DEFAULT_DECK,
    costs: Optional[Dict[str, int]] = None, min_margin: float = 2.0,
    min_cost_confidence: float = .50, max_empty_probability: float = .20,
  ):
    self.deck = tuple(deck)
    self.costs = dict(DEFAULT_COSTS if costs is None else costs)
    if (len(self.deck) != 8 or len(set(self.deck)) != 8 or
        not all(isinstance(card, str) and card for card in self.deck) or
        set(self.costs) != set(self.deck)):
      raise ValueError("deck cycle requires eight unique ordinary cards and matching costs")
    if any(isinstance(cost, bool) or not isinstance(cost, int) or cost not in range(1, 5)
           for cost in self.costs.values()):
      raise ValueError("deck costs must be exact integers in [1, 4]")
    self.min_margin = float(min_margin)
    self.min_cost_confidence = float(min_cost_confidence)
    self.max_empty_probability = float(max_empty_probability)
    if (not math.isfinite(self.min_margin) or self.min_margin < 2.0 or
        not math.isfinite(self.min_cost_confidence) or not .50 <= self.min_cost_confidence <= 1 or
        not math.isfinite(self.max_empty_probability) or not 0 < self.max_empty_probability <= .20):
      raise ValueError("cycle evidence thresholds cannot weaken existing recognition gates")
    self.reset("uninitialized")

  def reset(self, episode_id: str) -> Dict[str, Any]:
    if not isinstance(episode_id, str) or not episode_id:
      raise ValueError("episode_id must be a non-empty string")
    self.episode_id = episode_id
    self.hand: Optional[Tuple[str, ...]] = None
    self.queue: Tuple[Optional[str], ...] = (None,) * 4
    self.invalid_reason: Optional[str] = None
    self.pending: Optional[Dict[str, Any]] = None
    self.confirmed_actions: Dict[str, Tuple[Any, ...]] = {}
    self.last_frame_id: Optional[int] = None
    self.confirmed_plays = 0
    # First strict contradiction of the verified hand/Next, held until the
    # next strict fresh frame decides it (see _contradiction).
    self.suspect: Optional[Dict[str, Any]] = None
    self.transient_contradictions: list = []
    # Opt-in pipelined modes only (--nonblocking-confirmation): a second play
    # begun against the projected state while ``pending`` is unconfirmed.
    # Never set by the default path; ``snapshot()`` does not report it.
    self.pending_overlap: Optional[Dict[str, Any]] = None
    return self.snapshot()

  def snapshot(self) -> Dict[str, Any]:
    return {
      "schema": SCHEMA, "episode_id": self.episode_id,
      "valid": self.invalid_reason is None,
      "seeded": self.hand is not None, "invalid_reason": self.invalid_reason,
      "hand": list(self.hand) if self.hand is not None else None,
      "queue": list(self.queue), "known_next": self.queue[0],
      "queue_fully_known": all(card is not None for card in self.queue),
      "confirmed_plays": self.confirmed_plays,
      "pending_action_id": self.pending["action_id"] if self.pending else None,
      "last_frame_id": self.last_frame_id,
      "contradiction_pending": getattr(self, "suspect", None) is not None,
      "pending_contradiction": dict(self.suspect) if getattr(self, "suspect", None) else None,
      "transient_contradictions_cleared": len(getattr(self, "transient_contradictions", ())),
    }

  def invalidate(self, reason: str) -> Dict[str, Any]:
    self.invalid_reason = str(reason) or "invalidated"
    # Do not retain an actionable prior after loss of continuity.
    self.hand, self.queue, self.pending = None, (None,) * 4, None
    self.suspect = None
    self.pending_overlap = None
    return self.snapshot()

  def _contradiction(self, reason: str, frame: int, cards: Tuple[str, ...]) -> Dict[str, Any]:
    """Hold the first strict contradiction; the next strict frame decides.

    Live 2026-11-07 (r3c frame 1011): elixir reached 4, the Fireball and
    Musketeer badges were mid "now affordable" animation, Musketeer's 4 read
    as 1 (0.857) and the cost constraint forced Skeletons.  The previous and
    the true hand were identical.  A held contradiction never makes a frame
    usable: the corrector rejects every frame while it is pending and
    ``begin_play`` refuses, so no action is taken on contested memory.  A
    second consecutive strict contradiction (any reason) invalidates with
    the original reason, exactly as a single one did before.
    """
    if self.suspect is None:
      self.suspect = {"frame_id": frame, "reason": reason, "cards": list(cards)}
      self.last_frame_id = frame
      return self._proof(False, "cycle_contradiction_unconfirmed")
    first = dict(self.suspect)
    self.invalidate(reason)
    return self._proof(False, "cycle_contradiction", first_contradiction=first)

  def _proof(self, accepted: bool, reason: str, **extra: Any) -> Dict[str, Any]:
    return {"accepted": accepted, "reason": reason, **self.snapshot(), **extra}

  def _episode_ok(self, episode_id: str) -> bool:
    if episode_id != self.episode_id:
      self.invalidate("episode_changed_without_reset")
      return False
    return self.invalid_reason is None

  def _cards(self, cards: Any, count: int) -> Optional[Tuple[str, ...]]:
    if (not isinstance(cards, (list, tuple)) or len(cards) != count or
        len(set(str(card) for card in cards)) != count or
        any(not isinstance(card, str) or card not in self.deck for card in cards)):
      return None
    return tuple(cards)

  def _read_evidence(self, correction: Any) -> Tuple[Optional[Tuple[str, ...]], str]:
    if not isinstance(correction, dict) or correction.get("schema") != CORRECTION_SCHEMA:
      return None, "correction_schema_missing"
    cards = self._cards(correction.get("cards"), 5)
    if cards is None:
      return None, "five_unique_known_cards_missing"
    configured_margin = _finite(correction.get("min_margin"))
    configured_cost = _finite(correction.get("min_cost_confidence"))
    hand_margin = _finite(correction.get("hand_score_margin"))
    if (configured_margin is None or configured_margin < self.min_margin or
        configured_cost is None or configured_cost < self.min_cost_confidence or
        configured_cost > 1 or hand_margin is None or hand_margin < configured_margin):
      return None, "four_hand_margin_or_threshold_invalid"
    fees = correction.get("hand_costs")
    confidence = correction.get("hand_cost_confidence")
    empty = correction.get("raw_empty_probability")
    if (not isinstance(fees, (list, tuple)) or len(fees) != 4 or
        not isinstance(confidence, (list, tuple)) or len(confidence) != 4 or
        not isinstance(empty, (list, tuple)) or len(empty) != 5):
      return None, "hand_cost_or_nonempty_evidence_missing"
    fee_values = [_finite(value) for value in fees]
    confidences = [_finite(value) for value in confidence]
    empties = [_finite(value) for value in empty]
    if (any(value is None for value in fee_values + confidences + empties) or
        fee_values != [self.costs[card] for card in cards[1:]] or
        any(not configured_cost <= value <= 1 for value in confidences) or
        any(not 0 <= value < self.max_empty_probability for value in empties)):
      return None, "hand_cost_or_nonempty_evidence_rejected"
    return cards, "four_hand_evidence_verified"

  def observe_strict(
    self, correction: Any, *, episode_id: str, frame_id: int,
  ) -> Dict[str, Any]:
    """Learn only a fresh, original strict five-card result; never guess."""
    if not self._episode_ok(episode_id):
      return self._proof(False, "cycle_invalid")
    if self.pending is not None:
      return self._proof(False, "play_pending_observation_ignored")
    numeric_frame = _frame_id(frame_id)
    if numeric_frame is None or (self.last_frame_id is not None and numeric_frame <= self.last_frame_id):
      return self._proof(False, "observation_frame_replayed_or_invalid")
    cards, reason = self._read_evidence(correction)
    margin = _finite(correction.get("score_margin")) if isinstance(correction, dict) else None
    if (cards is None or correction.get("accepted") is not True or
        correction.get("reason") != "accepted" or margin is None or
        margin < float(correction["min_margin"])):
      return self._proof(False, reason if cards is None else "not_original_strict_five_card_result")
    if self.hand is None:
      self.hand, self.queue = cards[1:], (cards[0], None, None, None)
      self.last_frame_id = numeric_frame
      return self._proof(True, "strict_initial_seed")
    if cards[1:] != self.hand:
      return self._contradiction("hand_changed_without_confirmed_play", numeric_frame, cards)
    if self.queue[0] is not None and self.queue[0] != cards[0]:
      return self._contradiction("strict_next_contradicts_verified_queue", numeric_frame, cards)
    if cards[0] in self.queue[1:]:
      return self._contradiction("strict_next_duplicates_known_queue_card", numeric_frame, cards)
    if self.suspect is not None:
      self.transient_contradictions.append({**self.suspect, "cleared_by_frame_id": numeric_frame})
      self.suspect = None
    self.queue = (cards[0], *self.queue[1:])
    self.last_frame_id = numeric_frame
    return self._proof(True, "strict_next_observed")

  def begin_play(
    self, action_id: str, selected_slot: int, pre_cards: Sequence[str], *, episode_id: str,
  ) -> Dict[str, Any]:
    """Suspend memory use from before the first tap until exact confirmation."""
    if not self._episode_ok(episode_id):
      return self._proof(False, "cycle_invalid")
    if (not isinstance(action_id, str) or not action_id or
        isinstance(selected_slot, bool) or not isinstance(selected_slot, int) or
        selected_slot not in range(1, 5)):
      self.invalidate("invalid_play_request")
      return self._proof(False, "invalid_play_request")
    if self.pending is not None or action_id in self.confirmed_actions:
      return self._proof(False, "play_pending_or_action_id_reused")
    if self.suspect is not None:
      # Memory is contested until a strict frame decides; no taps on it.
      return self._proof(False, "contradiction_pending")
    normalized = self._cards(pre_cards, 5)
    if (self.hand is None or self.queue[0] is None or normalized is None or
        normalized != (self.queue[0], *self.hand)):
      self.invalidate("pre_action_hand_or_next_not_verified")
      return self._proof(False, "pre_action_hand_or_next_not_verified")
    self.pending = {
      "action_id": action_id, "slot": selected_slot, "pre_cards": normalized,
    }
    return self._proof(True, "play_pending")

  def fail_play(self, action_id: str, reason: str = "placement_unconfirmed") -> Dict[str, Any]:
    """An HTTP tap or uncertain rotation never advances the draw queue."""
    self.invalidate(f"unconfirmed_play:{action_id}:{reason}")
    return self._proof(False, "cycle_invalidated_after_unconfirmed_play")

  @staticmethod
  def _fast_row_timely(fast: Dict[str, Any]) -> bool:
    """Same timeliness rule the live verifier applied to this proof row.

    The resident loop builds its ``FastHandStreak`` with ``require_fresh=False``
    (a hand rotation captured after the second tap is proof however long the
    classifier took to read it) and records that in the row as
    ``freshness_required: False``.  Such a row was accepted by the runner with a
    finite, non-negative frame age; demanding ``fresh`` (processing <= 1 s) here
    as well stopped 4 of 90 games on 2026-11-14 with "lost continuity" after a
    correctly confirmed play.  Rows that do not carry the explicit
    ``freshness_required: False`` marker keep the original ``fresh`` requirement.
    """
    if fast.get("freshness_required") is False:
      age = _finite(fast.get("frame_age_ms"))
      return age is not None and age >= 0
    return fast.get("fresh") is True

  def confirm_play(
    self, action_id: str, selected_slot: int, pre_cards: Sequence[str],
    verification_frames: Sequence[Dict[str, Any]], *, episode_id: str,
    taps_sent: int, placement_confirmed: bool, card_consumed_confirmed: bool,
  ) -> Dict[str, Any]:
    """Advance exactly once from two independent exact-rotation proofs.

    These are the existing live verifier's rows, not arbitrary classifier
    candidates.  The caller must not invent ``verification_usable`` or gate
    success.  Their best-guess Next field is intentionally discarded.
    """
    if not self._episode_ok(episode_id):
      return self._proof(False, "cycle_invalid")
    normalized = self._cards(pre_cards, 5)
    try:
      serialized_proof = json.dumps(
        {"verification": verification_frames, "taps_sent": taps_sent,
         "placement_confirmed": placement_confirmed,
         "card_consumed_confirmed": card_consumed_confirmed},
        sort_keys=True, allow_nan=False, separators=(",", ":"),
      )
    except (TypeError, ValueError):
      return self.fail_play(action_id, "non_serializable_confirmation_proof")
    fingerprint = (selected_slot, normalized, serialized_proof)
    if action_id in self.confirmed_actions:
      if self.confirmed_actions[action_id][:3] == fingerprint:
        return self._proof(True, "duplicate_confirmation_ignored")
      self.invalidate("conflicting_duplicate_confirmation")
      return self._proof(False, "cycle_contradiction")
    if (isinstance(selected_slot, bool) or not isinstance(selected_slot, int) or
        selected_slot not in range(1, 5) or
        self.pending is None or self.pending["action_id"] != action_id or
        self.pending["slot"] != selected_slot or self.pending["pre_cards"] != normalized or
        isinstance(taps_sent, bool) or taps_sent != 2 or
        placement_confirmed is not True or card_consumed_confirmed is not True or
        not isinstance(verification_frames, (list, tuple))):
      return self.fail_play(action_id, "confirmation_not_bound_to_pending_two_tap_action")
    expected_hand = list(normalized[1:])
    expected_hand[selected_slot - 1] = normalized[0]
    expected_hand = tuple(expected_hand)
    streak = 0
    last_frame: Optional[int] = None
    for row in verification_frames:
      if not isinstance(row, dict):
        streak = 0
        continue
      frame = _frame_id(row.get("frame_id"))
      cards = row.get("cards")
      hand = self._cards(cards[1:] if isinstance(cards, (list, tuple)) and len(cards) == 5 else None, 4)
      checks = row.get("checks")
      good = (
        row.get("verification_usable") is True and hand == expected_hand and
        isinstance(checks, dict) and checks.get("exact_hand_rotation") is True and
        frame is not None and (last_frame is None or frame > last_frame) and
        (self.last_frame_id is None or frame > self.last_frame_id)
      )
      if row.get("verification_source") == "fast_hand_rotation":
        fast = row.get("fast_hand_evidence")
        good = bool(good and isinstance(fast, dict) and
                    fast.get("accepted") is True and fast.get("independent") is True and
                    self._fast_row_timely(fast) and checks and
                    all(value is True for value in checks.values()))
      if not good:
        streak = 0
      else:
        streak += 1
      if frame is not None:
        last_frame = frame
      if streak >= 2:
        break
    if streak < 2:
      return self.fail_play(action_id, "two_independent_exact_rotation_proofs_missing")
    played_card = normalized[selected_slot]
    self.hand = expected_hand
    self.queue = (*self.queue[1:], played_card)
    known = [card for card in (*self.hand, *self.queue) if card is not None]
    if len(set(known)) != len(known):
      self.invalidate("confirmed_rotation_duplicates_known_card")
      return self._proof(False, "cycle_contradiction")
    self.confirmed_actions[action_id] = (*fingerprint, expected_hand)
    self.confirmed_plays += 1
    self.pending = None
    self.last_frame_id = last_frame
    return self._proof(True, "confirmed_cycle_advanced", played_card=played_card)

  # ------------------------------------------------------------------
  # Opt-in pipelined modes only (--nonblocking-confirmation and the flags
  # that require it).  Nothing below is called by the default path, and the
  # methods above are unchanged.  Plays are confirmed strictly FIFO from the
  # caller's unchanged rotation-validator rows recorded on ordinary ticks
  # (``verification_source == "pending_tick_rotation"``).
  # ------------------------------------------------------------------
  PENDING_TICK_SOURCE = "pending_tick_rotation"

  def _pending_fifo(self) -> Tuple[Dict[str, Any], ...]:
    first = self.pending
    second = getattr(self, "pending_overlap", None)
    if first is None:
      return ()
    return (first,) if second is None else (first, second)

  @staticmethod
  def _apply_play(hand: Tuple[str, ...], queue: Tuple[Optional[str], ...], slot: int
                  ) -> Tuple[Tuple[str, ...], Tuple[Optional[str], ...], str]:
    """Deterministic rotation: Next enters the played slot, the played card
    goes to the back of the queue.  ``queue[0]`` must be known."""
    played = hand[slot - 1]
    new_hand = list(hand)
    new_hand[slot - 1] = queue[0]
    return tuple(new_hand), (*queue[1:], played), played

  def projected_state(self) -> Optional[Dict[str, Any]]:
    """Hand / queue after every unconfirmed play, or ``None``.

    ``None`` when the cycle is invalid, unseeded, contested, or a pending
    play's Next was never known.  ``next`` may be ``None`` (queue position
    not yet learnt, e.g. the first four plays of a game): the caller must
    then treat the tick as observation-only.
    """
    if self.invalid_reason is not None or self.hand is None or self.suspect is not None:
      return None
    hand, queue = self.hand, self.queue
    applied = []
    for entry in self._pending_fifo():
      if queue[0] is None or entry["pre_cards"] != (queue[0], *hand):
        return None
      hand, queue, played = self._apply_play(hand, queue, entry["slot"])
      applied.append({"action_id": entry["action_id"], "slot": entry["slot"], "played_card": played})
    return {"hand": list(hand), "next": queue[0], "queue": list(queue),
            "pending": applied, "blocked_slots": [entry["slot"] for entry in self._pending_fifo()]}

  def pipeline_snapshot(self) -> Dict[str, Any]:
    """Default ``snapshot()`` plus the pipelined-mode fields (logged only in those modes)."""
    return {**self.snapshot(),
            "pending_fifo": [entry["action_id"] for entry in self._pending_fifo()],
            "projected": self.projected_state()}

  def begin_overlapping_play(
    self, action_id: str, selected_slot: int, pre_cards: Sequence[str], *, episode_id: str,
  ) -> Dict[str, Any]:
    """Bind a second play while exactly one play is still unconfirmed.

    The pre-play hand must equal the projected hand after the first play,
    with the projected Next equal to the verified ``queue[1]`` (so the Next
    must be known), and the slot must differ from the unconfirmed slot.
    Anything else invalidates the memory exactly as ``begin_play`` does.
    """
    if not self._episode_ok(episode_id):
      return self._proof(False, "cycle_invalid")
    if (not isinstance(action_id, str) or not action_id or
        isinstance(selected_slot, bool) or not isinstance(selected_slot, int) or
        selected_slot not in range(1, 5)):
      self.invalidate("invalid_play_request")
      return self._proof(False, "invalid_play_request")
    if self.pending is None:
      return self._proof(False, "no_unconfirmed_play_to_overlap")
    if getattr(self, "pending_overlap", None) is not None:
      return self._proof(False, "two_plays_already_unconfirmed")
    if action_id in self.confirmed_actions or action_id == self.pending["action_id"]:
      return self._proof(False, "play_pending_or_action_id_reused")
    if self.suspect is not None:
      return self._proof(False, "contradiction_pending")
    if selected_slot == self.pending["slot"]:
      return self._proof(False, "slot_still_unconfirmed")
    if self.hand is None or self.queue[0] is None or self.pending["pre_cards"] != (self.queue[0], *self.hand):
      self.invalidate("pre_action_hand_or_next_not_verified")
      return self._proof(False, "pre_action_hand_or_next_not_verified")
    if self.queue[1] is None:
      # Not an error: the projected Next is unknown, so no play may be bound.
      return self._proof(False, "projected_next_unknown")
    projected_hand, projected_queue, _played = self._apply_play(self.hand, self.queue, self.pending["slot"])
    normalized = self._cards(pre_cards, 5)
    if normalized is None or normalized != (projected_queue[0], *projected_hand):
      self.invalidate("pre_action_hand_not_projected_state")
      return self._proof(False, "pre_action_hand_not_projected_state")
    self.pending_overlap = {"action_id": action_id, "slot": selected_slot, "pre_cards": normalized}
    return self._proof(True, "overlapping_play_pending", pending_fifo=[self.pending["action_id"], action_id])

  def confirm_pending_plays(
    self, action_ids: Sequence[str], proof_rows: Sequence[Dict[str, Any]], *, episode_id: str,
  ) -> Dict[str, Any]:
    """Advance the FIFO head (or both plays) from two pending-tick proof rows.

    ``action_ids`` is the FIFO prefix being confirmed (one or both ids, in
    play order).  Each row carries ``proof_of``: the play whose pre-play hand
    the caller's unchanged rotation validator used.  A row proving a later
    play (its pre-hand is the projection, which already contains the earlier
    rotation) also proves every earlier play, so it may confirm the head
    alone.  Two consecutive good rows with the same ``proof_of`` and hand are
    required, in increasing frame order after every frame this memory used.
    No ``fresh`` requirement (proof rows never authorise input).  Any failure
    invalidates the memory, as ``fail_play`` does.
    """
    if not self._episode_ok(episode_id):
      return self._proof(False, "cycle_invalid")
    fifo = self._pending_fifo()
    ids = list(action_ids) if isinstance(action_ids, (list, tuple)) else None
    if (not fifo or ids is None or not 1 <= len(ids) <= len(fifo) or
        ids != [entry["action_id"] for entry in fifo[:len(ids)]]):
      label = ids[0] if ids else "unknown"
      return self.fail_play(str(label), "confirmation_not_fifo_head_of_pending_plays")
    if not isinstance(proof_rows, (list, tuple)):
      return self.fail_play(ids[0], "pending_tick_proof_rows_missing")
    try:
      json.dumps(proof_rows, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
      return self.fail_play(ids[0], "non_serializable_confirmation_proof")
    # expected hand after each pending play, in order
    states = []
    hand, queue = self.hand, self.queue
    for entry in fifo:
      if hand is None or queue[0] is None or entry["pre_cards"] != (queue[0], *hand):
        return self.fail_play(ids[0], "pending_play_not_bound_to_verified_state")
      hand, queue, played = self._apply_play(hand, queue, entry["slot"])
      states.append((entry["action_id"], hand, queue, played))
    allowed = {state[0]: state for state in states[len(ids) - 1:]}
    streak, last_frame, signature = 0, None, None
    for row in proof_rows:
      good = False
      key = None
      if isinstance(row, dict):
        frame = _frame_id(row.get("frame_id"))
        cards = row.get("cards")
        checks = row.get("checks")
        proof_of = row.get("proof_of")
        found = self._cards(cards[1:] if isinstance(cards, (list, tuple)) and len(cards) == 5 else None, 4)
        good = (
          row.get("verification_source") == self.PENDING_TICK_SOURCE and
          row.get("verification_usable") is True and proof_of in allowed and
          found is not None and found == allowed[proof_of][1] and
          isinstance(checks, dict) and bool(checks) and checks.get("exact_hand_rotation") is True and
          all(value is True for value in checks.values()) and
          frame is not None and (last_frame is None or frame > last_frame) and
          (self.last_frame_id is None or frame > self.last_frame_id)
        )
        key = (proof_of, found)
        if frame is not None:
          last_frame = frame
      if not good:
        streak, signature = 0, None
        continue
      streak = streak + 1 if key == signature else 1
      signature = key
      if streak >= 2:
        break
    if streak < 2:
      return self.fail_play(ids[0], "two_pending_tick_rotation_proofs_missing")
    played_cards = []
    for action_id in ids:
      entry = fifo[len(played_cards)]
      new_hand, new_queue, played = self._apply_play(self.hand, self.queue, entry["slot"])
      self.hand, self.queue = new_hand, new_queue
      played_cards.append(played)
      self.confirmed_actions[action_id] = (entry["slot"], entry["pre_cards"], self.PENDING_TICK_SOURCE, new_hand)
      self.confirmed_plays += 1
    known = [card for card in (*self.hand, *self.queue) if card is not None]
    if len(set(known)) != len(known):
      self.invalidate("confirmed_rotation_duplicates_known_card")
      return self._proof(False, "cycle_contradiction")
    remaining = list(fifo[len(ids):])
    self.pending = remaining[0] if remaining else None
    self.pending_overlap = None
    self.last_frame_id = last_frame
    return self._proof(True, "confirmed_cycle_advanced", played_cards=played_cards, confirmed_action_ids=ids,
                       proof_of=signature[0])

  def recover_next(
    self, correction: Any, *, episode_id: str, frame_id: int,
  ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Restore only an already known Next, with independently strong hand art.

    This does not seed or update the queue from the small thumbnail, and does
    not lower any classifier margin.  The returned correction records the raw
    best guess separately and supplies auditable queue provenance.
    """
    if not self._episode_ok(episode_id):
      return None, self._proof(False, "cycle_invalid")
    if self.pending is not None:
      return None, self._proof(False, "play_pending")
    if self.hand is None or self.queue[0] is None:
      return None, self._proof(False, "current_next_unknown")
    numeric_frame = _frame_id(frame_id)
    if numeric_frame is None or (self.last_frame_id is not None and numeric_frame <= self.last_frame_id):
      return None, self._proof(False, "observation_frame_replayed_or_invalid")
    cards, reason = self._read_evidence(correction)
    if cards is None:
      return None, self._proof(False, reason)
    if (correction.get("accepted") is not False or
        correction.get("reason") != "assignment_margin_below_threshold"):
      return None, self._proof(False, "not_next_only_margin_rejection")
    if cards[1:] != self.hand:
      return None, self._contradiction(
        "strong_hand_read_contradicts_verified_cycle", numeric_frame, cards)
    if self.suspect is not None:
      # Only a strict five-card frame may clear a held contradiction.
      return None, self._proof(False, "contradiction_pending_needs_strict_frame")
    self.last_frame_id = numeric_frame
    proof = self._proof(True, "known_next_and_strong_matching_hand", raw_candidate_cards=list(cards))
    restored = dict(correction)
    restored.update(
      accepted=True, reason="accepted_verified_deck_cycle_next",
      cards=[self.queue[0], *self.hand], raw_candidate_cards=list(cards),
      verified_deck_cycle=proof,
    )
    return restored, proof

  def next_candidates(self) -> Optional[Tuple[str, ...]]:
    """Cards that can occupy the unknown Next position, by the cycle invariant.

    Eight unique cards are always split into the four-card hand and the
    four-slot queue, so the unknown queue positions hold exactly the deck
    cards absent from the hand and from the known queue positions.
    """
    if self.hand is None or self.queue[0] is not None or self.invalid_reason is not None:
      return None
    known = set(self.hand) | {card for card in self.queue if card is not None}
    candidates = tuple(card for card in self.deck if card not in known)
    unknown = sum(card is None for card in self.queue)
    if len(known) != 4 + 4 - unknown or len(candidates) != unknown or not candidates:
      return None
    return candidates

  # Art log-margin above which the classifier "prefers" a card enough to veto
  # a template choice of a different card.
  ART_VETO_MARGIN = 1.0

  def deduce_next(
    self, correction: Any, next_probabilities: Optional[Dict[str, float]], *,
    episode_id: str, frame_id: int,
    next_template: Optional[Dict[str, float]] = None,
    template_min_gap: Optional[float] = None,
  ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Opt-in (``--next-card-deduction``): fill an unknown Next from memory.

    Same preconditions as :meth:`recover_next` (fresh frame, no pending play,
    no held contradiction, only the five-card margin failed, four hand cards
    independently strong and equal to the verified hand).  Then:

    * one candidate left by the cycle invariant -> that card (elimination);
    * several candidates -> either the Next-thumbnail art separates the best
      candidate from every other candidate by at least ``min_margin`` (the
      same log-margin as the five-card gate, on a smaller, memory-proven
      hypothesis set), or the Next-thumbnail exemplar matcher
      (``next_thumbnail.py``, optional) separates it by ``template_min_gap``.
      If both are confident and disagree, or the art prefers a different
      card by ``ART_VETO_MARGIN`` when the matcher decides, nothing is used.

    Before the first strict frame of a battle (cycle not seeded) the four
    strongly read hand cards stand in for the verified hand, so every card
    outside the hand is a candidate; the hand and the deduced Next are
    stored only when a card is actually decided.

    The deduced card is written to queue position 0, so a later strict read
    that disagrees is a contradiction exactly as for a strictly learnt Next.
    """
    if not self._episode_ok(episode_id):
      return None, self._proof(False, "cycle_invalid")
    if self.pending is not None:
      return None, self._proof(False, "play_pending")
    if self.suspect is not None:
      return None, self._proof(False, "contradiction_pending_needs_strict_frame")
    if self.queue[0] is not None:
      return None, self._proof(False, "next_already_known")
    numeric_frame = _frame_id(frame_id)
    if numeric_frame is None or (self.last_frame_id is not None and numeric_frame <= self.last_frame_id):
      return None, self._proof(False, "observation_frame_replayed_or_invalid")
    cards, reason = self._read_evidence(correction)
    if cards is None:
      return None, self._proof(False, reason)
    if (correction.get("accepted") is not False or
        correction.get("reason") != "assignment_margin_below_threshold"):
      return None, self._proof(False, "not_next_only_margin_rejection")
    seeding = self.hand is None
    if seeding:
      if any(card is not None for card in self.queue):
        return None, self._proof(False, "cycle_candidates_inconsistent")
      candidates = tuple(card for card in self.deck if card not in cards[1:])
    else:
      if cards[1:] != self.hand:
        return None, self._proof(False, "hand_does_not_match_verified_cycle")
      candidates = self.next_candidates()
      if candidates is None:
        return None, self._proof(False, "cycle_candidates_inconsistent")
    extra: Dict[str, Any] = {"next_candidates": list(candidates), "seeded_from_hand_read": seeding}
    margin = math.inf
    if len(candidates) == 1:
      deduced, method = candidates[0], "elimination"
    else:
      art_best = None
      if isinstance(next_probabilities, dict):
        tiny = 1e-300
        scored = []
        for card in candidates:
          value = _finite(next_probabilities.get(card))
          if value is None or value < 0:
            return None, self._proof(False, "next_art_probabilities_invalid", **extra)
          scored.append((math.log(max(value, tiny)), card))
        scored.sort(reverse=True)
        art_best, margin = scored[0][1], scored[0][0] - scored[1][0]
        overall = [(_finite(next_probabilities.get(card)) or 0.0, card) for card in self.deck]
        art_overall = max(overall)[1]
        extra.update(next_best=art_best, next_margin=float(margin), next_art_overall_best=art_overall)
      template_best = template_gap = None
      if next_template is not None:
        gap_limit = _finite(template_min_gap)
        if gap_limit is None or gap_limit <= 0:
          return None, self._proof(False, "template_gap_threshold_invalid", **extra)
        scored_t = []
        for card in self.deck:  # every deck card: a stale thumbnail of a hand card must win here
          value = _finite(next_template.get(card)) if isinstance(next_template, dict) else None
          if value is None:
            return None, self._proof(False, "next_template_scores_invalid", **extra)
          scored_t.append((value, card))
        scored_t.sort(reverse=True)
        template_best, template_gap = scored_t[0][1], scored_t[0][0] - scored_t[1][0]
        extra.update(template_best=template_best, template_gap=float(template_gap),
                     template_min_gap=gap_limit)
        # The overall best match must itself be a candidate, by the gap, over
        # all eight cards (just after a play the thumbnail can still show the
        # card that moved into the hand).
        template_confident = template_best in candidates and template_gap >= gap_limit
      else:
        template_confident = False
      # Same stale-thumbnail guard for the art: its overall best must be a candidate.
      art_confident = (art_best is not None and margin >= self.min_margin and
                       extra.get("next_art_overall_best") in candidates)
      if art_confident and template_confident and art_best != template_best:
        return None, self._proof(False, "next_art_and_template_disagree", **extra)
      if art_confident:
        deduced, method = art_best, "art_within_cycle_candidates"
      elif template_confident:
        if art_best is not None and art_best != template_best and margin >= self.ART_VETO_MARGIN:
          return None, self._proof(False, "next_art_vetoes_template", **extra)
        deduced, method = template_best, "template_within_cycle_candidates"
      elif art_best is None and next_template is None:
        return None, self._proof(False, "next_art_probabilities_missing", **extra)
      else:
        return None, self._proof(False, "next_art_margin_below_threshold", **extra)
    if seeding:
      self.hand = cards[1:]
    self.queue = (deduced, *self.queue[1:])
    self.last_frame_id = numeric_frame
    extra["next_margin"] = None if math.isinf(margin) else float(margin)
    proof = self._proof(True, "next_deduced_from_cycle", method=method,
                        raw_candidate_cards=list(cards), **extra)
    restored = dict(correction)
    restored.update(
      accepted=True, reason="accepted_deduced_next",
      cards=[deduced, *self.hand], raw_candidate_cards=list(cards),
      verified_deck_cycle=proof,
    )
    return restored, proof


def diagnose_saved_events(
  rows: Sequence[Dict[str, Any]], *, episode_id: str,
) -> Dict[str, Any]:
  """Offline card-evidence diagnostic, NOT a live admissibility replay.

  Historical ``frame_skipped`` rows omit capture time/frame ID/app proof.
  Probe a copy using a synthetic fresh ID only to evaluate card evidence;
  never advance actual tracked state from those rows or imply a live action.
  """
  cycle = VerifiedDeckCycle()
  cycle.reset(episode_id)
  recoverable = []
  rejected: Counter = Counter()
  confirmations = []
  learned = []
  for line, row in enumerate(rows, start=1):
    if not isinstance(row, dict):
      continue
    correction = row.get("card_correction")
    if row.get("event") == "decision_tick" and isinstance(correction, dict):
      prior_next = cycle.queue[0]
      proof = cycle.observe_strict(
        correction, episode_id=episode_id, frame_id=row.get("frame_id"),
      )
      if proof["accepted"] and prior_next is None:
        learned.append({"event_line": line, "frame_id": row.get("frame_id"), "queue": proof["queue"]})
      execution = row.get("execution")
      if isinstance(execution, dict):
        action = execution.get("action")
        if not isinstance(action, (list, tuple)) or len(action) != 4:
          cycle.invalidate("malformed_saved_action")
          continue
        started = cycle.begin_play(
          execution.get("suggestion_id"), action[0], row.get("cards"),
          episode_id=episode_id,
        )
        confirmed = cycle.confirm_play(
          execution.get("suggestion_id"), action[0], row.get("cards"),
          execution.get("verification"), episode_id=episode_id,
          taps_sent=execution.get("taps_sent"),
          placement_confirmed=execution.get("placement_confirmed"),
          card_consumed_confirmed=execution.get("card_consumed_confirmed"),
        )
        confirmations.append({
          "event_line": line, "game_time": execution.get("game_time"),
          "started": started["accepted"], "confirmed": confirmed["accepted"],
          "reason": confirmed["reason"], "queue_after": confirmed["queue"],
        })
    elif row.get("event") == "frame_skipped" and isinstance(correction, dict):
      probe = copy.deepcopy(cycle)
      restored, proof = probe.recover_next(
        correction, episode_id=episode_id, frame_id=(cycle.last_frame_id or 0) + 1,
      )
      if restored is None:
        rejected[proof["reason"]] += 1
      else:
        recoverable.append({
          "event_line": line, "tracked_next": restored["cards"][0],
          "raw_candidate_next": correction["cards"][0],
          "score_margin": correction.get("score_margin"),
          "hand_score_margin": correction.get("hand_score_margin"),
        })
  return {
    "schema": "katacr.verified_deck_cycle_offline_audit/v1",
    "mode": "saved_event_card_evidence_diagnostic_only",
    "live_phone_used": False, "models_or_gpu_used": False,
    "synthetic_probe_frame_ids": True,
    "limitations": [
      "Skipped rows omit capture time, frame ID and foreground proof; synthetic IDs evaluate card evidence only, not live frame admissibility.",
      "Historical confirmed actions establish queue continuity. This is not a replay, does not send additional taps, and does not predict outcomes.",
    ],
    "confirmed_cycle_advances": sum(row["confirmed"] for row in confirmations),
    "card_evidence_recoverable_count": len(recoverable),
    "card_evidence_rejected_reasons": dict(rejected),
    "strict_queue_learning": learned, "confirmations": confirmations,
    "recoverable_event_lines": [row["event_line"] for row in recoverable],
    "recoverable_examples": recoverable[:2] + recoverable[-2:],
    "final_cycle": cycle.snapshot(),
  }
