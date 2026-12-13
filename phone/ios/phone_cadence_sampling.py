"""Causal, action-preserving sampling of actual author replay frames.

This module does not read devices or files and does not construct new states.
Author replay array indices provide a nominal 5 Hz time scale: ``index / 5``
is NOT a recovered video PTS.  In particular, rounded ``state['time']`` values
must not be used to infer sub-second capture times.

Phone intervals are an augmentation schedule, not new timestamps for author
frames.  Desired observations are rounded *backward* to an existing author
frame.  The returned delta/age features use those selected author indices.
The next-action delay target stays ``future_action_index - anchor`` in source
5 Hz steps; changing history cadence must never rescale that target.

Public samplers return JSON-serializable dictionaries.  A previous action at
author index ``p`` belongs to its actual successor state ``p + 1``.  Every
such successor in the requested history window is retained, even if ordinary
observations must be removed to meet the 50-state limit.  If those mandatory
states alone exceed the limit, sampling fails rather than erasing actions.
"""

from datetime import datetime
import math
from numbers import Integral, Real
import random


SOURCE_FPS = 5.0
MAX_STEPS = 50
MIN_STEPS = 4
SOURCE_TIME_BASIS = "author_array_index_divided_by_5_hz_not_video_pts"


class ActionCapacityError(ValueError):
  """A requested history cannot fit without dropping actual past actions."""


def _integer(value, name, minimum=0):
  if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
    raise ValueError(f"{name} must be an integer >= {minimum}")
  return int(value)


def _positive(value, name):
  if isinstance(value, bool) or not isinstance(value, Real):
    raise ValueError(f"{name} must be a finite positive number")
  value = float(value)
  if not math.isfinite(value) or value <= 0:
    raise ValueError(f"{name} must be a finite positive number")
  return value


def _bounds(anchor, min_index, max_steps):
  anchor = _integer(anchor, "anchor")
  min_index = _integer(min_index, "min_index")
  max_steps = _integer(max_steps, "max_steps", MIN_STEPS)
  if max_steps > MAX_STEPS or min_index > anchor:
    raise ValueError("require min_index <= anchor and 4 <= max_steps <= 50")
  return anchor, min_index, max_steps


def _plays(plays):
  values = [_integer(p, "action index") for p in plays]
  if len(set(values)) != len(values):
    raise ValueError("action indices must be unique")
  return sorted(values)


def intervals_from_captured_at(captured_at):
  """Extract positive differences from ordered real capture timestamps.

  Accepts timezone-aware ISO-8601 strings/datetimes, or numeric monotonic
  seconds.  Clock resets, duplicate captures and mixed clock types fail.
  No missing timestamp is interpolated.  Combine separate episodes only after
  extracting their intervals individually; do not bridge their wall clocks.
  """
  values = list(captured_at)
  if len(values) < 2:
    raise ValueError("at least two capture timestamps are required")
  seconds, clock_type = [], None
  for value in values:
    if isinstance(value, bool):
      raise ValueError("invalid capture timestamp")
    if isinstance(value, Real):
      current_type = "numeric"
      stamp = float(value)
    else:
      current_type = "datetime"
      if isinstance(value, str):
        try:
          value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
          raise ValueError("invalid ISO capture timestamp") from exc
      if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("capture datetime must be timezone-aware")
      stamp = value.timestamp()
    if not math.isfinite(stamp) or clock_type not in (None, current_type):
      raise ValueError("capture timestamps must use one finite clock type")
    clock_type = current_type
    seconds.append(stamp)
  return [_positive(b - a, "capture interval") for a, b in zip(seconds, seconds[1:])]


def intervals_from_live_events(events, *, event="decision_tick"):
  """Use only the actual capture times of the requested live event type."""
  selected = [row["captured_at"] for row in events if row.get("event") == event]
  return intervals_from_captured_at(selected)


def author_delay_label(anchor, future_action_index, *, max_delay=20):
  """Unchanged author 5 Hz delay label, independent of the history sampler."""
  anchor = _integer(anchor, "anchor")
  future = _integer(future_action_index, "future_action_index")
  limit = _integer(max_delay, "max_delay")
  if future < anchor:
    raise ValueError("future action must not precede the anchor")
  return min(future - anchor, limit)


def _finish(indices, plays, *, anchor, max_steps, mode, metadata=None):
  requested = sorted(set(indices))
  if not requested or requested[-1] != anchor:
    raise ValueError("sample must end at its causal anchor")
  start = requested[0]
  successors = [p + 1 for p in _plays(plays) if start <= p + 1 <= anchor]
  mandatory = set(successors) | {anchor}
  if len(mandatory) > max_steps:
    raise ActionCapacityError("too many action successors for the history capacity")
  candidates = set(requested) | mandatory
  # Keep the most recent ordinary observations, but never evict a required
  # successor merely because a sparse schedule contains many action events.
  optional = sorted(candidates - mandatory, reverse=True)
  selected = sorted(mandatory | set(optional[:max_steps - len(mandatory)]))
  if len(selected) < MIN_STEPS:
    raise ValueError("history requires at least four distinct real author frames")
  if any(index > anchor for index in selected):
    raise ValueError("future observations are forbidden")
  timestamps = [index / SOURCE_FPS for index in selected]
  return {
    "schema": "katacr.phone_cadence_sampling/v1",
    "mode": mode,
    "indices": selected,
    "anchor": anchor,
    "actual_steps": len(selected),
    "padding_steps": MAX_STEPS - len(selected),
    "source_fps": SOURCE_FPS,
    "source_time_basis": SOURCE_TIME_BASIS,
    "source_time_seconds": timestamps,
    "delta_seconds": [0.0] + [(b - a) / SOURCE_FPS for a, b in zip(selected, selected[1:])],
    "age_seconds": [(anchor - index) / SOURCE_FPS for index in selected],
    "span_seconds": (anchor - selected[0]) / SOURCE_FPS,
    "requested_start_index": start,
    "action_successor_indices": successors,
    "dropped_ordinary_indices": sorted(candidates - set(selected)),
    "target_delay_basis": "future_action_index_minus_anchor_in_source_5_hz_steps",
    **(metadata or {}),
  }


def dense(anchor, plays=(), *, max_steps=MAX_STEPS, min_index=0):
  """Take a dense suffix of distinct real author frames, with no resampling."""
  anchor, min_index, max_steps = _bounds(anchor, min_index, max_steps)
  start = max(min_index, anchor - max_steps + 1)
  return _finish(range(start, anchor + 1), plays, anchor=anchor,
                 max_steps=max_steps, mode="dense")


def _phone(anchor, plays, *, intervals_seconds, seed, max_steps, min_index,
           schedule_offset, confirmation_gap_seconds=None, gap_after_steps=None):
  anchor, min_index, max_steps = _bounds(anchor, min_index, max_steps)
  seed = _integer(seed, "seed")
  intervals = [_positive(gap, "phone interval") for gap in intervals_seconds]
  if not intervals:
    raise ValueError("provide real positive phone capture intervals")
  if schedule_offset is None:
    offset = random.Random(seed).randrange(len(intervals))
  else:
    offset = _integer(schedule_offset, "schedule_offset")
    if offset >= len(intervals):
      raise ValueError("schedule_offset is outside the interval sequence")
  if confirmation_gap_seconds is not None:
    confirmation_gap_seconds = _positive(confirmation_gap_seconds, "confirmation gap")
    gap_after_steps = _integer(gap_after_steps, "gap_after_steps", 1)
    if gap_after_steps >= max_steps:
      raise ValueError("confirmation gap must lie within the requested history")
  indices, applied_intervals, age = [anchor], [], 0.0
  for rank in range(1, max_steps):
    # Walk the measured interval ordering backward from the seeded offset;
    # cyclic reuse is explicit metadata, not a claim of new phone recordings.
    gap = intervals[(offset - rank + 1) % len(intervals)]
    if rank == gap_after_steps and confirmation_gap_seconds is not None:
      gap = max(gap, confirmation_gap_seconds)
    age += gap
    desired_index = anchor - age * SOURCE_FPS
    if desired_index < min_index - 1e-9:
      break
    index = math.floor(desired_index + 1e-9)
    applied_intervals.append(gap)
    if index not in indices:
      indices.append(index)
  mode = "phone_confirmation_gap" if confirmation_gap_seconds is not None else "phone_irregular"
  metadata = {
    "schedule_seed": seed,
    "schedule_offset": offset,
    "schedule_interval_count": len(intervals),
    "schedule_intervals_seconds_backwards": applied_intervals,
    "schedule_is_cyclic_empirical_augmentation": True,
    "schedule_rounding": "floor_to_existing_author_frame_no_future_or_duplicates",
  }
  if confirmation_gap_seconds is not None:
    metadata.update({"confirmation_gap_seconds": confirmation_gap_seconds,
                     "gap_after_steps": gap_after_steps,
                     "confirmation_gap_operation": "replace_interval_with_max_not_add"})
  return _finish(indices, plays, anchor=anchor, max_steps=max_steps, mode=mode, metadata=metadata)


def phone_irregular(anchor, plays=(), *, intervals_seconds, seed=0,
                    max_steps=MAX_STEPS, min_index=0, schedule_offset=None):
  """Sample actual author frames using a reproducible empirical phone cadence."""
  return _phone(anchor, plays, intervals_seconds=intervals_seconds, seed=seed,
                max_steps=max_steps, min_index=min_index, schedule_offset=schedule_offset)


def phone_confirmation_gap(anchor, plays=(), *, intervals_seconds,
                           confirmation_gap_seconds, gap_after_steps=1, seed=0,
                           max_steps=MAX_STEPS, min_index=0, schedule_offset=None):
  """Add an explicitly measured confirmation blackout to the cadence schedule.

  At ``gap_after_steps`` observations before the anchor, the scheduled gap is
  replaced with the larger of its empirical value and the supplied blackout.
  Actual action-successor frames are still retained inside this gap.  This
  therefore models sparse policy observation, not absent or invented actions.
  """
  return _phone(anchor, plays, intervals_seconds=intervals_seconds, seed=seed,
                max_steps=max_steps, min_index=min_index, schedule_offset=schedule_offset,
                confirmation_gap_seconds=confirmation_gap_seconds, gap_after_steps=gap_after_steps)


def prefix(plan, steps):
  """Take a 4..50-state short causal suffix without duplicating/padding states.

  The result remains action-complete in its newly shortened history window.
  Model padding is left to the consumer and is never represented as a frame.
  """
  steps = _integer(steps, "steps", MIN_STEPS)
  original = list(plan["indices"])
  if steps > MAX_STEPS or steps > len(original):
    raise ValueError("prefix length exceeds available real history or 50")
  if original != sorted(set(original)) or original[-1] != plan["anchor"]:
    raise ValueError("invalid source plan")
  successors = list(plan["action_successor_indices"])
  selected = original[-steps:]
  expected = [i for i in successors if selected[0] <= i <= selected[-1]]
  if any(i not in selected for i in expected):
    raise ValueError("source plan omitted an action successor")
  result = _finish(selected, [i - 1 for i in expected], anchor=plan["anchor"],
                   max_steps=steps, mode=f"{plan['mode']}_prefix{steps}", metadata={
                     "parent_mode": plan["mode"],
                     "parent_actual_steps": len(original),
                   })
  return result


def trim_to_seconds(history_indices, plays, max_seconds, fps=SOURCE_FPS, min_steps=MIN_STEPS):
  """Return an action-complete real-index suffix inside a physical time limit.

  ``history_indices[-1]`` is the unchanged anchor.  Existing observations older
  than ``anchor - max_seconds * fps`` are removed; no state before the original
  history is invented.  All actual ``p + 1`` successor frames inside that
  remaining physical window are included even when absent from a sparse
  schedule.  Future actions are ignored and an action-capacity overflow fails.

  ``fps`` is the source array's declared sampling rate, not the model's current
  observation rate.  The return value is just a list so a caller can recompute
  timing features using its own explicitly documented time basis.
  """
  indices = [_integer(index, "history index") for index in history_indices]
  if not indices or indices != sorted(set(indices)):
    raise ValueError("history_indices must be nonempty, increasing and unique")
  max_seconds = _positive(max_seconds, "max_seconds")
  fps = _positive(fps, "fps")
  min_steps = _integer(min_steps, "min_steps", MIN_STEPS)
  if min_steps > MAX_STEPS:
    raise ValueError("min_steps must be <= 50")
  anchor = indices[-1]
  start = max(indices[0], math.ceil(anchor - max_seconds * fps - 1e-9))
  mandatory = {p + 1 for p in _plays(plays) if start <= p + 1 <= anchor} | {anchor}
  if len(mandatory) > MAX_STEPS:
    raise ActionCapacityError("physical window has too many actual action successors")
  optional = sorted({index for index in indices if index >= start} - mandatory, reverse=True)
  result = sorted(mandatory | set(optional[:MAX_STEPS - len(mandatory)]))
  if len(result) < min_steps:
    raise ValueError("physical window contains too few distinct real observations")
  return result
