"""Offline-safe clocks and single-flight action accounting; no phone I/O.

One owner must call this object sequentially.  A separate collector may queue
real frames, but must not mutate this timeline concurrently with a verifier.
``source_pts_s`` is the true source clock (not a fabricated 5 Hz index);
``captured_monotonic_s`` may be host arrival time, not device exposure time.
The two clocks need not share an epoch.  Source frame IDs are ordinal IDs from
that same stream, so their gaps count skipped source frames, not model ticks.

Rows keep unknown masks and real gaps.  Nothing interpolates, duplicates a
state, predicts a missing card, or authorizes a tap.  ``usable`` and rotation
proofs must come from the caller's existing perception/safety gates.  This
module only enforces their ordering, freshness and causal action accounting;
it is not a replacement for Training Camp, foreground, or visual verification.
"""

from __future__ import annotations

import copy
import math
from collections import deque
from typing import Any, Mapping, Sequence


SCHEMA = "katacr.observation_timeline/v1"


class TimelineRejected(RuntimeError):
  """A latched continuity or action-verification failure; reset explicitly."""


def _time(value: Any, name: str) -> float:
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    raise ValueError(f"{name} must be a finite nonnegative number")
  number = float(value)
  if not math.isfinite(number) or number < 0:
    raise ValueError(f"{name} must be a finite nonnegative number")
  return number


def _identifier(value: Any, name: str) -> str:
  if not isinstance(value, str) or not value:
    raise ValueError(f"{name} must be a nonempty string")
  return value


class ObservationTimeline:
  """A bounded real-observation log with at most one unconfirmed action.

  Observation ingestion continues while a play is pending.  An HTTP/tap
  acknowledgement does NOT become executed history: commit needs two distinct,
  fresh source frames, both after the second tap, with matching exact-rotation
  signatures.  Failed/uncertain evidence latches the episode invalid.  Evidence
  and states are copied at the boundary to prevent later mutation/look-ahead.
  """

  def __init__(self, episode_id: str, *, capacity: int = 512):
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 2:
      raise ValueError("capacity must be an integer >= 2")
    self.capacity = capacity
    self.reset(episode_id)

  def reset(self, episode_id: str) -> None:
    self.episode_id = _identifier(episode_id, "episode_id")
    self.invalid_reason: str | None = None
    self._rows: deque[dict[str, Any]] = deque(maxlen=self.capacity)
    self._actions: list[dict[str, Any]] = []
    self._used_action_ids: set[str] = set()
    self._pending: dict[str, Any] | None = None
    self._last: dict[str, Any] | None = None

  def _open(self) -> None:
    if self.invalid_reason is not None:
      raise TimelineRejected(self.invalid_reason)

  def invalidate(self, reason: str) -> None:
    """Use for card-cycle contradiction, disconnect or lost episode continuity."""
    self.invalid_reason = self.invalid_reason or _identifier(reason, "reason")
    self._pending = None
    raise TimelineRejected(self.invalid_reason)

  def _fail(self, reason: str) -> None:
    self.invalidate(reason)

  def observe(
    self, *, frame_id: int, source_pts_s: float, captured_monotonic_s: float,
    observed_monotonic_s: float, state: Mapping[str, Any],
    usable: bool = True, missing_fields: Sequence[str] = (),
  ) -> dict[str, Any]:
    self._open()
    if isinstance(frame_id, bool) or not isinstance(frame_id, int) or frame_id < 0:
      raise ValueError("frame_id must be a nonnegative ordinal integer")
    source = _time(source_pts_s, "source_pts_s")
    captured = _time(captured_monotonic_s, "captured_monotonic_s")
    observed = _time(observed_monotonic_s, "observed_monotonic_s")
    if not isinstance(state, Mapping) or type(usable) is not bool:
      raise ValueError("state must be a mapping and usable must be boolean")
    if not isinstance(missing_fields, (list, tuple)) or any(
      not isinstance(field, str) or not field for field in missing_fields
    ):
      raise ValueError("missing_fields must be a sequence of nonempty names")
    missing = tuple(missing_fields)
    if usable and missing:
      raise ValueError("a row with unknown required fields cannot be marked usable")
    if observed < captured:
      self._fail("observation_completed_before_capture")
    self.check_timeout(observed)
    previous = self._last
    if previous is not None:
      for name, value in (("frame_id", frame_id), ("source_pts_s", source),
                          ("captured_monotonic_s", captured),
                          ("observed_monotonic_s", observed)):
        if value <= previous[name]:
          self._fail(f"non_increasing_{name}")
    row = {
      "frame_id": frame_id, "source_pts_s": source,
      "captured_monotonic_s": captured, "observed_monotonic_s": observed,
      "processing_age_s": observed - captured,
      "source_delta_s": None if previous is None else source - previous["source_pts_s"],
      "capture_delta_s": None if previous is None else captured - previous["captured_monotonic_s"],
      "observed_delta_s": None if previous is None else observed - previous["observed_monotonic_s"],
      "source_frames_skipped": None if previous is None else frame_id - previous["frame_id"] - 1,
      "usable": usable, "missing_fields": list(missing), "state": copy.deepcopy(dict(state)),
      "pending_action_id": self._pending["action_id"] if self._pending else None,
    }
    self._rows.append(row)
    self._last = row
    return copy.deepcopy(row)

  def check_timeout(self, now_monotonic_s: float) -> None:
    self._open()
    now = _time(now_monotonic_s, "now_monotonic_s")
    if self._pending and now > self._pending["deadline_monotonic_s"]:
      self._fail("action_confirmation_timeout")

  def begin_action(
    self, action_id: str, action: Mapping[str, Any], *, based_on_frame_id: int,
    started_monotonic_s: float, max_age_s: float = 1.0,
    confirmation_timeout_s: float = 5.0,
  ) -> None:
    self._open()
    _identifier(action_id, "action_id")
    started = _time(started_monotonic_s, "started_monotonic_s")
    max_age = _time(max_age_s, "max_age_s")
    timeout = _time(confirmation_timeout_s, "confirmation_timeout_s")
    if (timeout == 0 or not isinstance(action, Mapping) or
        type(based_on_frame_id) is not int or based_on_frame_id < 0):
      raise ValueError("positive confirmation timeout and action mapping required")
    self.check_timeout(started)
    if self._pending is not None:
      raise TimelineRejected("action_already_in_flight")
    if action_id in self._used_action_ids:
      self._fail("action_id_reused")
    last = self._last
    if (last is None or based_on_frame_id != last["frame_id"] or not last["usable"] or
        started < last["observed_monotonic_s"] or
        started - last["captured_monotonic_s"] > max_age):
      self._fail("action_anchor_not_latest_fresh_usable_observation")
    self._used_action_ids.add(action_id)
    self._pending = {
      "action_id": action_id, "action": copy.deepcopy(dict(action)),
      "based_on_frame_id": based_on_frame_id, "anchor_source_pts_s": last["source_pts_s"],
      "started_monotonic_s": started, "deadline_monotonic_s": started + timeout,
      "taps_completed_monotonic_s": None, "proofs": [],
    }

  def _pending_for(self, action_id: str, now: float) -> dict[str, Any]:
    self.check_timeout(now)
    if self._pending is None or self._pending["action_id"] != action_id:
      self._fail("confirmation_for_non_pending_action")
    return self._pending

  def note_taps_completed(self, action_id: str, *, taps_sent: int, completed_monotonic_s: float) -> None:
    """Record input acknowledgement only.  This does not commit the action."""
    now = _time(completed_monotonic_s, "completed_monotonic_s")
    pending = self._pending_for(action_id, now)
    if (type(taps_sent) is not int or taps_sent != 2 or
        now < pending["started_monotonic_s"] or
        pending["taps_completed_monotonic_s"] is not None):
      self._fail("invalid_or_duplicate_tap_receipt")
    pending["taps_completed_monotonic_s"] = now

  def confirm_action(
    self, action_id: str, *, frame_id: int, confirmed_monotonic_s: float,
    hand_signature: Sequence[str], exact_rotation: bool, card_cycle_consistent: bool,
    verification_usable: bool, max_age_s: float = 1.0,
  ) -> bool:
    """Consume an existing verifier's proof; return True only on the second.

    ``hand_signature`` is the exact four-slot post-play hand, not Next guesses.
    This module cannot establish visual truth; each True flag must be provided
    by the independent verifier, never inferred from successful HTTP responses.
    """
    now = _time(confirmed_monotonic_s, "confirmed_monotonic_s")
    max_age = _time(max_age_s, "max_age_s")
    pending = self._pending_for(action_id, now)
    taps_time = pending["taps_completed_monotonic_s"]
    if card_cycle_consistent is not True:
      self._fail("card_cycle_contradiction")
    if verification_usable is not True or exact_rotation is not True:
      self._fail("action_rotation_unconfirmed")
    if (not isinstance(hand_signature, (list, tuple)) or len(hand_signature) != 4 or
        any(not isinstance(card, str) or not card for card in hand_signature) or
        len(set(hand_signature)) != 4):
      self._fail("invalid_rotation_signature")
    if type(frame_id) is not int or frame_id < 0:
      self._fail("invalid_confirmation_frame_id")
    row = next((item for item in self._rows if item["frame_id"] == frame_id), None)
    proofs = pending["proofs"]
    if (taps_time is None or row is None or row["captured_monotonic_s"] <= taps_time or
        row["source_pts_s"] <= pending["anchor_source_pts_s"] or
        now < row["observed_monotonic_s"] or now - row["captured_monotonic_s"] > max_age or
        (proofs and (frame_id <= proofs[-1]["frame_id"] or
                     now <= proofs[-1]["confirmed_monotonic_s"]))):
      self._fail("confirmation_frame_not_fresh_independent_post_tap")
    signature = list(hand_signature)
    if proofs and signature != proofs[0]["hand_signature"]:
      self._fail("inconsistent_confirmation_hands")
    proofs.append({
      "frame_id": frame_id, "source_pts_s": row["source_pts_s"],
      "confirmed_monotonic_s": now, "hand_signature": signature,
    })
    if len(proofs) == 1:
      return False
    committed = copy.deepcopy(pending)
    committed["confirmed_monotonic_s"] = now
    committed["confirmation_source_pts_s"] = row["source_pts_s"]
    self._actions.append(committed)
    self._pending = None
    return True

  def fail_action(self, action_id: str, reason: str) -> None:
    self._open()
    if self._pending is None or self._pending["action_id"] != action_id:
      self._fail("failure_for_non_pending_action")
    self._fail(f"unconfirmed_action:{action_id}:{_identifier(reason, 'reason')}")

  def view(self, *, as_of_monotonic_s: float, source_cutoff_s: float | None = None) -> dict[str, Any]:
    """Return a causal copy; never reveal a later observation or confirmation.

    Unknown rows remain masked instead of borrowing a past hand.  No model
    adapter is implied: consumers must explicitly handle the recorded gaps.
    """
    self._open()
    now = _time(as_of_monotonic_s, "as_of_monotonic_s")
    self.check_timeout(now)
    cutoff = None if source_cutoff_s is None else _time(source_cutoff_s, "source_cutoff_s")
    rows = []
    for row in self._rows:
      if row["observed_monotonic_s"] <= now and (cutoff is None or row["source_pts_s"] <= cutoff):
        item = copy.deepcopy(row)
        item["age_at_view_s"] = now - item["captured_monotonic_s"]
        rows.append(item)
    actions = [copy.deepcopy(action) for action in self._actions
               if action["confirmed_monotonic_s"] <= now and
               (cutoff is None or action["confirmation_source_pts_s"] <= cutoff)]
    return {"schema": SCHEMA, "episode_id": self.episode_id,
            "as_of_monotonic_s": now, "source_cutoff_s": cutoff,
            "observations": rows, "confirmed_actions": actions}

  def snapshot(self) -> dict[str, Any]:
    return {"schema": SCHEMA, "episode_id": self.episode_id,
            "valid": self.invalid_reason is None, "invalid_reason": self.invalid_reason,
            "observation_count": len(self._rows), "confirmed_action_count": len(self._actions),
            "pending_action_id": self._pending["action_id"] if self._pending else None,
            "last_frame_id": self._last["frame_id"] if self._last else None}
