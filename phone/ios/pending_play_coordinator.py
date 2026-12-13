"""Glue for the opt-in non-blocking play confirmation (no I/O, no phone, no models of its own).

One object per battle, shared by the live loop (later) and the offline replay harness
(``replay_pending_play.py``).  Per perceived frame that passed the caller's guards::

    coordinator.prepare_frame(image, frame_id)        # before perception: sets / clears the corrector's
                                                      #   pending frame context
    <caller runs perception: corrector.process_part3 runs inside it>
    read = coordinator.evidence(frame_id, captured, info)   # EvidenceRead from that frame
    out = coordinator.observe(read)                   # tracker transitions + verified-cycle bookkeeping
    if out["fatal"]: stop the run exactly like an unconfirmed play today

``register_play`` binds a play to the verified cycle (``begin_play`` / ``begin_overlapping_play``) and
to the tracker immediately after its gesture.  A settled play is confirmed in the cycle from the
tracker's two proof reads (``verification_source="pending_tick_rotation"``); a failed play calls
``fail_play``.  The caller keeps every existing gate (foreground app, Training Camp guard, timer).

The rotation proof is the unchanged ``training_camp_fast_confirm.validate_fast_rotation`` evaluated on
the corrector's raw solver verdict (``pending_raw_correction`` while a play is pending), against each
unsettled play's own pre-play hand.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
  import pending_play as pp
except ModuleNotFoundError:          # imported as ios.pending_play_coordinator
  from ios import pending_play as pp

SCHEMA = "katacr.pending_play_coordinator/v1"


class CoordinatorRefused(RuntimeError):
  """A play could not be bound (no gesture may be sent / the run must stop)."""


def _finite(value: Any) -> Optional[float]:
  if isinstance(value, bool):
    return None
  try:
    number = float(value)
  except (TypeError, ValueError, OverflowError):
    return None
  return number if math.isfinite(number) else None


class PendingPlayCoordinator:
  def __init__(
    self, corrector: Any, *, episode_id: str,
    similarity_fn: Callable[[Any, Any, str], Sequence[float]], ratio: str,
    rotation_validator: Optional[Callable[..., Tuple[Optional[Dict[str, Any]], Dict[str, Any]]]] = None,
    tracker: Optional[pp.PendingPlayTracker] = None,
  ):
    if getattr(corrector, "verified_cycle", None) is None:
      raise ValueError("pending-play coordination needs the corrector's verified deck cycle")
    if rotation_validator is None:
      from training_camp_fast_confirm import validate_fast_rotation as rotation_validator
    self.corrector = corrector
    self.cycle = corrector.verified_cycle
    self.episode_id = episode_id
    self.similarity_fn = similarity_fn
    self.ratio = ratio
    self.validate_rotation = rotation_validator
    self.tracker = tracker or pp.PendingPlayTracker()
    self.decision_images: Dict[str, Any] = {}
    self.frame_similarity: Dict[str, List[float]] = {}
    self.prepared_frame_id: Optional[int] = None
    self.cycle_log: List[Dict[str, Any]] = []
    self.fatal: Optional[Dict[str, Any]] = None

  # ---------------------------------------------------------------- plays
  def register_play(
    self, *, action_id: str, slot: int, card: str, cost: int, pre_cards: Sequence[str], pre_elixir: int,
    decision_image: Any, decision_frame_id: int, decision_captured: float, decision_game_time: int,
    gesture_start: float, gesture_end: float, expected_new_cost: Optional[int] = None,
  ) -> Dict[str, Any]:
    """Bind a play whose gesture was just sent (cycle first, then tracker).

    The live caller binds the cycle *before* the gesture (as ``_execute`` does today) with
    ``begin_cycle`` and registers the tracker after it with ``register_tracker``; offline both happen here.
    """
    proof = self.begin_cycle(action_id, slot, pre_cards)
    return self.register_tracker(
      action_id=action_id, slot=slot, card=card, cost=cost, pre_cards=pre_cards, pre_elixir=pre_elixir,
      decision_image=decision_image, decision_frame_id=decision_frame_id, decision_captured=decision_captured,
      decision_game_time=decision_game_time, gesture_start=gesture_start, gesture_end=gesture_end,
      expected_new_cost=expected_new_cost, cycle_proof=proof)

  def begin_cycle(self, action_id: str, slot: int, pre_cards: Sequence[str]) -> Dict[str, Any]:
    """Cycle binding; raises ``CoordinatorRefused`` (no gesture may be sent)."""
    if self.fatal is not None:
      raise CoordinatorRefused("coordinator already failed closed")
    unsettled = self.tracker.unsettled
    if not unsettled:
      proof = self.cycle.begin_play(action_id, slot, list(pre_cards), episode_id=self.episode_id)
    elif len(unsettled) == 1:
      proof = self.cycle.begin_overlapping_play(action_id, slot, list(pre_cards), episode_id=self.episode_id)
    else:
      raise CoordinatorRefused("two plays are already unsettled")
    self.cycle_log.append({"event": "cycle_begin", "action_id": action_id, "proof": proof})
    if not isinstance(proof, dict) or proof.get("accepted") is not True:
      raise CoordinatorRefused(f"verified deck cycle cannot bind this play: {proof.get('reason') if isinstance(proof, dict) else proof}")
    return proof

  def register_tracker(self, *, decision_image: Any, cycle_proof: Optional[Dict[str, Any]] = None,
                       **play_fields: Any) -> Dict[str, Any]:
    play = pp.PendingPlay(**play_fields)
    try:
      self.tracker.register(play)
    except ValueError as exc:
      self._fail_closed("tracker_registration_refused", str(exc), play.action_id)
      raise CoordinatorRefused(str(exc)) from exc
    self.decision_images[play.action_id] = decision_image
    return {"event": "play_sent", "schema": SCHEMA, "action_id": play.action_id, "slot": play.slot,
            "card": play.card, "cost": play.cost, "exempt_slots": list(play.exempt_slots),
            "cycle": cycle_proof}

  # ---------------------------------------------------------------- frames
  def prepare_frame(self, image: Any, frame_id: int) -> Optional[Dict[str, Any]]:
    """Before perception of a guarded frame.  Inert (context cleared) when nothing is unsettled."""
    self.frame_similarity = {}
    self.prepared_frame_id = int(frame_id)
    pending = sorted(self.tracker.unsettled, key=lambda play: play.order)
    if not pending:
      self.corrector.clear_pending_frame_context()
      return None
    for play in pending:
      reference = self.decision_images.get(play.action_id)
      self.frame_similarity[play.action_id] = [float(x) for x in self.similarity_fn(reference, image, self.ratio)]
    state = self.cycle.projected_state()
    if state is None:
      self._fail_closed("projection_unavailable", "verified cycle cannot project the pending hand", pending[0].action_id)
      self.corrector.clear_pending_frame_context()
      return None
    latest = pending[-1]
    next_known = state["next"] is not None
    # A placeholder that cannot be Next: the latest played card sits at the back of the queue.
    projected = [state["next"] if next_known else latest.card, *state["hand"]]
    context = dict(projected_cards=projected, blocked_slots=tuple(state["blocked_slots"]),
                   similarity=self.frame_similarity[latest.action_id], next_known=next_known,
                   frame_id=int(frame_id))
    self.corrector.set_pending_frame_context(**context)
    return context

  def finish_frame(self) -> None:
    """After perception: the context never leaks into another frame or a verifier-only read."""
    self.corrector.clear_pending_frame_context()
    self.prepared_frame_id = None

  def evidence(self, frame_id: int, captured: float, info: Optional[Dict[str, Any]]) -> pp.EvidenceRead:
    """EvidenceRead from the corrector's diagnostics of this frame (``info["card_correction"]``)."""
    correction = info.get("card_correction") if isinstance(info, dict) else None
    raw = correction
    if isinstance(correction, dict) and isinstance(correction.get("pending_raw_correction"), dict):
      raw = correction["pending_raw_correction"]
    empties = raw.get("raw_empty_probability") if isinstance(raw, dict) else None
    read = pp.EvidenceRead(
      frame_id=int(frame_id), captured=float(captured),
      empty_probability=list(empties) if isinstance(empties, (list, tuple)) and len(empties) == 5 else None,
      similarity=dict(self.frame_similarity),
      hand_costs=list(raw["hand_costs"]) if isinstance(raw, dict) and isinstance(raw.get("hand_costs"), list) else None,
      hand_cost_confidence=(list(raw["hand_cost_confidence"])
                            if isinstance(raw, dict) and isinstance(raw.get("hand_cost_confidence"), list) else None),
      elixir=info.get("elixir") if isinstance(info, dict) else None,
    )
    if isinstance(raw, dict):
      proof_info = {"time": info.get("time"), "elixir": info.get("elixir"), "card_correction": raw}
      for play in self.tracker.unsettled:
        accepted, evidence = self.validate_rotation(proof_info, pre_cards=list(play.pre_cards), selected_slot=play.slot)
        checks = evidence.get("checks") or {}
        read.rotation[play.action_id] = {
          "accepted": accepted is not None, "cards": evidence.get("cards"), "reason": evidence.get("reason"),
          "checks": {**checks, "exact_hand_rotation": bool(checks) and all(checks.values())},
        }
    return read

  def tick_usable(self, read: pp.EvidenceRead, info: Optional[Dict[str, Any]]) -> Tuple[bool, str]:
    """Decision 7: may this pending tick authorise a decision?  (Never stops the run.)"""
    if not self.tracker.has_unsettled():
      return True, "no_pending_play"
    correction = info.get("card_correction") if isinstance(info, dict) else None
    if not isinstance(correction, dict) or correction.get("reason") != "accepted_pending_partial_hand":
      return False, "unaffected_slots_not_verified"
    if not (correction.get("pending_partial_hand") or {}).get("next_known"):
      return False, "projected_next_unknown_observation_only"
    ok, proof = self.tracker.tick_elixir_plausible(read)
    if not ok:
      return False, proof["reason"]
    return True, "pending_tick_usable"

  def observe(self, read: pp.EvidenceRead) -> Dict[str, Any]:
    events = self.tracker.observe(read)
    cycle_events: List[Dict[str, Any]] = []
    settled = [event for event in events if event["event"] == "play_settled"]
    failed = [event for event in events if event["event"] == "play_failed"]
    if settled and self.fatal is None:
      cycle_events.extend(self._confirm_settled(settled))
    if failed and self.fatal is None:
      first = failed[0]
      self._fail_closed("play_failed", first.get("reason"), first["action_id"], detail=first.get("detail"))
    return {"events": events, "cycle": cycle_events, "fatal": self.fatal}

  def end_battle(self, reason: str = "battle_ended_with_unsettled_play") -> Dict[str, Any]:
    events = self.tracker.fail_all(reason)
    if events and self.fatal is None:
      self._fail_closed(reason, reason, events[0]["action_id"])
    return {"events": events, "fatal": self.fatal}

  # ---------------------------------------------------------------- internals
  @staticmethod
  def _proof_rows(play: pp.PendingPlay) -> List[Dict[str, Any]]:
    rows = []
    for item in (play.settled or {}).get("reads", []):
      rows.append({"frame_id": item["frame_id"], "verification_usable": True,
                   "verification_source": "pending_tick_rotation", "proof_of": item["proof_of"],
                   "cards": list(item["cards"]), "checks": dict(item.get("checks") or {}),
                   "elixir": item.get("elixir"), "since_gesture_ms": item.get("since_gesture_ms")})
    return rows

  @staticmethod
  def _row_keys(rows: List[Dict[str, Any]]) -> List[Tuple[Any, ...]]:
    return [(row["frame_id"], row["proof_of"], tuple(row["cards"])) for row in rows]

  def _confirm_settled(self, settled: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    plays = [self.tracker.get(event["action_id"]) for event in settled]
    index = 0
    while index < len(plays):
      play = plays[index]
      rows = self._proof_rows(play)
      ids = [play.action_id]
      if (index + 1 < len(plays) and rows and rows[-1]["proof_of"] == plays[index + 1].action_id and
          self._row_keys(self._proof_rows(plays[index + 1])) == self._row_keys(rows)):
        ids.append(plays[index + 1].action_id)      # both plays proven by the same two reads
        index += 1
      index += 1
      proof = self.cycle.confirm_pending_plays(ids, rows, episode_id=self.episode_id)
      out.append({"event": "cycle_confirm", "action_ids": ids, "proof": proof})
      self.cycle_log.append(out[-1])
      if not isinstance(proof, dict) or proof.get("accepted") is not True:
        self._fail_closed("cycle_confirm_refused", proof.get("reason") if isinstance(proof, dict) else None, ids[0])
        break
      if proof.get("hand"):
        self.corrector.set_expected_hand(proof["hand"])
    return out

  def _fail_closed(self, kind: str, reason: Any, action_id: str, **extra: Any) -> None:
    if self.fatal is not None:
      return
    self.fatal = {"kind": kind, "reason": reason, "action_id": action_id, **extra}
    if self.cycle.invalid_reason is None:
      self.cycle.fail_play(action_id, f"{kind}:{reason}")
    # every other unsettled play stops with it
    self.tracker.fail_all("run_stopped_after_" + kind)
