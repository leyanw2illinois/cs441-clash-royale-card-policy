"""Verifier-only hand reads using the resident card and OCR models.

No WDA, YOLO, tracker, SAR update, policy observation, or action is performed
here.  The caller must retain its foreground-app and Training Camp continuity
checks and require two distinct fresh frames before recording a played card.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

import training_camp_shadow as shadow


FAST_HAND_SCHEMA = "katacr.fast_hand_confirmation/v1"


class FastHandStreak:
  """Require two independent fresh rotation reads after caller safety gates.

  Before every call, the live caller must verify the foreground app and run
  its Training Camp continuity guard on this same captured frame.  This class
  supplies additional freshness/uniqueness checks and resets on any unusable
  read; it cannot replace those episode gates.
  """

  def __init__(
    self, pre_cards: Sequence[str], selected_slot: int, *, require_fresh: bool = True,
  ):
    """``require_fresh=False`` keeps uniqueness/order/recognition checks but
    does not discard a post-tap read only because processing took > 1 s; a
    hand rotation captured after the second tap is proof regardless of how
    long the classifier took to read it."""
    self.pre_cards = tuple(pre_cards)
    self.selected_slot = selected_slot
    self.require_fresh = require_fresh is True
    self.last_frame_id: Optional[int] = None
    self.last_capture_monotonic: Optional[float] = None
    self.signature = None
    self.stable_frames = 0

  def observe(
    self, captured: Any, info: Any, *, now: Optional[float] = None
  ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    now = time.monotonic() if now is None else float(now)
    try:
      frame_id = int(captured.frame_id)
      captured_at = float(captured.captured_monotonic)
    except (AttributeError, TypeError, ValueError, OverflowError):
      frame_id, captured_at = -1, math.nan
    age = now - captured_at
    unique = (
      (self.last_frame_id is None or frame_id > self.last_frame_id) and
      (self.last_capture_monotonic is None or captured_at > self.last_capture_monotonic)
    )
    fresh = math.isfinite(age) and 0 <= age <= 1.0 and frame_id >= 0
    timely = fresh if self.require_fresh else (math.isfinite(age) and age >= 0 and frame_id >= 0)
    self.last_frame_id = frame_id
    self.last_capture_monotonic = captured_at
    accepted, evidence = validate_fast_rotation(
      info, pre_cards=self.pre_cards, selected_slot=self.selected_slot,
    )
    evidence.update(frame_id=frame_id, frame_age_ms=age * 1000.0, independent=unique, fresh=fresh,
                    freshness_required=self.require_fresh)
    if accepted is None or not timely or not unique:
      self.signature, self.stable_frames = None, 0
      evidence.update(accepted=False, stable_confirmation_frames=0)
      if not timely or not unique:
        evidence["reason"] = "confirmation_frame_stale_or_replayed"
      return None, evidence
    signature = tuple(accepted["cards"][1:])
    self.stable_frames = self.stable_frames + 1 if signature == self.signature else 1
    self.signature = signature
    evidence["stable_confirmation_frames"] = self.stable_frames
    return (accepted if self.stable_frames >= 2 else None), evidence


def read_fast_hand(
  frame: Any, *, corrector: Any, ocr: Any
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
  """Read timer, hand/costs and elixir without advancing arena state.

  Uses the same normalized crops, classifiers, and thresholds as full
  VisualFusion.  ``last_diagnostics`` is the corrector's only mutation; its
  expected-hand prior is never changed here.
  """
  from katacr.build_dataset.utils.split_part import process_part

  started = time.perf_counter()
  part1 = process_part(frame, 1)
  part3 = process_part(frame, 3)
  crop_ms = (time.perf_counter() - started) * 1000.0
  timer = ocr.process_part1(part1, pil=False)
  timer_ms = (time.perf_counter() - started) * 1000.0 - crop_ms
  cards_started = time.perf_counter()
  cards = corrector.process_part3(part3, pil=False)
  correction = dict(corrector.last_diagnostics)
  cards_ms = (time.perf_counter() - cards_started) * 1000.0
  elixir_started = time.perf_counter()
  elixir = ocr.process_part3_elixir(part3, pil=False)
  elixir_ms = (time.perf_counter() - elixir_started) * 1000.0
  return {
    "time": timer,
    "cards": list(cards),
    "elixir": elixir,
    "card_correction": correction,
  }, {
    "schema": FAST_HAND_SCHEMA,
    "crop_ms": crop_ms,
    "timer_ms": timer_ms,
    "cards_ms": cards_ms,
    "elixir_ms": elixir_ms,
    "total_ms": (time.perf_counter() - started) * 1000.0,
    "arena_updated": False,
    "policy_observation_added": False,
  }


def validate_fast_rotation(
  info: Any, *, pre_cards: Sequence[str], selected_slot: int, max_timer: int = 300
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
  """Require independently recognized identities and readable matching costs.

  Similarity alone is deliberately not an acceptance signal.  The classifier
  must identify the original Next card in the played slot, preserve the other
  three identities, and show a different Next card.  Four cost badges and all
  five non-empty portraits must also meet the existing safety thresholds.
  The smaller Next portrait may have a low assignment margin only when the
  four-card hand margin itself meets the unchanged threshold.
  """
  evidence: Dict[str, Any] = {"schema": FAST_HAND_SCHEMA, "accepted": False}
  if selected_slot not in range(1, 5) or len(pre_cards) != 5:
    evidence["reason"] = "invalid_pre_action_hand"
    return None, evidence
  normalized_pre = [shadow.normalize_policy_card_name(card) for card in pre_cards]
  if (len(set(normalized_pre)) != 5 or
      any(card not in shadow.HOG_26_DECK for card in normalized_pre)):
    evidence["reason"] = "untrusted_pre_action_hand"
    return None, evidence
  if not isinstance(info, dict):
    evidence["reason"] = "hand_read_missing"
    return None, evidence
  correction = info.get("card_correction")
  if (not isinstance(correction, dict) or
      correction.get("schema") != shadow.CARD_CORRECTION_SCHEMA):
    evidence["reason"] = "correction_schema_missing"
    return None, evidence
  cards = correction.get("cards")
  costs = correction.get("hand_costs")
  confidences = correction.get("hand_cost_confidence")
  empties = correction.get("raw_empty_probability")
  if (not isinstance(cards, (list, tuple)) or len(cards) != 5 or
      not isinstance(costs, (list, tuple)) or len(costs) != 4 or
      not isinstance(confidences, (list, tuple)) or len(confidences) != 4 or
      not isinstance(empties, (list, tuple)) or len(empties) != 5):
    evidence["reason"] = "incomplete_hand_or_cost_read"
    return None, evidence
  try:
    timer_value = float(info["time"])
    elixir_value = float(info["elixir"])
    margin = float(correction["hand_score_margin"])
    minimum_margin = float(correction["min_margin"])
    minimum_confidence = float(correction["min_cost_confidence"])
    numeric_confidences = np.asarray(confidences, dtype=np.float64)
    numeric_empties = np.asarray(empties, dtype=np.float64)
    numeric_costs = np.asarray(costs, dtype=np.float64)
  except (KeyError, TypeError, ValueError, OverflowError):
    evidence["reason"] = "invalid_numeric_hand_read"
    return None, evidence
  finite = [timer_value, elixir_value, margin, minimum_margin, minimum_confidence]
  if (not all(math.isfinite(value) for value in finite) or
      not np.isfinite(numeric_confidences).all() or
      not np.isfinite(numeric_empties).all() or
      not np.isfinite(numeric_costs).all()):
    evidence["reason"] = "non_finite_hand_read"
    return None, evidence
  if (timer_value != int(timer_value) or elixir_value != int(elixir_value) or
      not 0 <= timer_value <= max_timer or not 0 <= elixir_value <= 10):
    evidence["reason"] = "timer_or_elixir_invalid"
    return None, evidence
  if (minimum_margin < shadow.CARD_CORRECTION_MIN_MARGIN or
      minimum_confidence < shadow.CARD_COST_MIN_CONFIDENCE or
      not 0 < minimum_confidence <= 1):
    evidence["reason"] = "configured_thresholds_weakened"
    return None, evidence
  if (correction.get("accepted") is not True and
      correction.get("reason") != "assignment_margin_below_threshold"):
    evidence["reason"] = "card_correction_rejected"
    return None, evidence
  normalized_cards = [shadow.normalize_policy_card_name(card) for card in cards]
  expected_hand = list(normalized_pre[1:])
  expected_hand[selected_slot - 1] = normalized_pre[0]
  expected_costs = [shadow.HOG_26_COSTS[card] for card in expected_hand]
  checks = {
    "recognized_hand_margin": margin >= minimum_margin,
    "five_unique_known_cards": (
      len(set(normalized_cards)) == 5 and
      all(card in shadow.HOG_26_DECK for card in normalized_cards)
    ),
    "played_slot_matches_original_next": normalized_cards[selected_slot] == normalized_pre[0],
    "other_slots_unchanged": all(
      normalized_cards[index] == normalized_pre[index]
      for index in range(1, 5) if index != selected_slot
    ),
    "next_card_changed": normalized_cards[0] != normalized_pre[0],
    "all_four_costs_match": list(numeric_costs) == expected_costs,
    "all_four_costs_confident": float(min(numeric_confidences)) >= minimum_confidence,
    "no_empty_portrait": (
      float(min(numeric_empties)) >= 0 and float(max(numeric_empties)) < .20
    ),
  }
  evidence.update(
    checks=checks,
    expected_hand=expected_hand,
    expected_costs=expected_costs,
    cards=normalized_cards,
    hand_margin=margin,
    hand_costs=list(costs),
    hand_cost_confidence=list(confidences),
    raw_empty_probability=list(empties),
  )
  if not all(checks.values()):
    evidence["reason"] = "rotation_evidence_incomplete"
    return None, evidence
  evidence.update(accepted=True, reason="recognized_rotation_and_costs")
  return {
    "time": int(timer_value),
    "cards": normalized_cards,
    "elixir": int(elixir_value),
    "card_correction": correction,
  }, evidence
