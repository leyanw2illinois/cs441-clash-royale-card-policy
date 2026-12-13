"""Reject non-tower policy units whose *floating-point center* is off-arena.

The author StateBuilder converts a body bbox center with ``pixel2cell`` but
does not reject off-arena body centers.  Its later PositionFinder quantizes
and clips those coordinates, which can put a detection from the screen UI
into a valid policy grid cell.  This adapter rejects that input before policy
encoding; it does not alter cropping, tracker memory, raw detector evidence,
checkpoint weights, or any retained unit's coordinates/features.

This is a center-only test, not a bbox-overlap test: a real unit whose body
overlaps the arena edge is retained when its center lies in [0,18) x [0,32).
A center just outside is rejected, even if some bbox pixels overlap the arena.
The four permanent tower BODY classes are exempt.  ``tower-bar`` and other
bar classes are not tower bodies.  The exact names below match the author's
``katacr.constants.label_list.tower_unit_list``; the caller supplies that
checkout's ``idx2unit`` so class numbers are never guessed here.
"""

from __future__ import annotations

import copy
import math
import numbers
import operator
from collections import Counter
from collections.abc import Mapping
from typing import Any


TOWER_BODY_NAMES = frozenset({
  "king-tower", "queen-tower", "cannoneer-tower", "dagger-duchess-tower",
})
ARENA_WIDTH_CELLS = 18
ARENA_HEIGHT_CELLS = 32


def _class_id(value: Any) -> int | None:
  # Do not truncate a fractional class number or accept a boolean as tower 0/1.
  if isinstance(value, bool) or not isinstance(value, numbers.Integral):
    return None
  try:
    return operator.index(value)
  except TypeError:
    return None


def _json_scalar(value: Any) -> Any:
  """Compact diagnostics remain valid under json.dumps(allow_nan=False)."""
  if value is None or isinstance(value, (str, bool)):
    return value
  if isinstance(value, numbers.Real):
    try:
      number = float(value)
    except OverflowError:
      return repr(value)
    return number if math.isfinite(number) else str(number)
  return repr(value)


def _center(xy: Any) -> tuple[list[Any] | None, str | None]:
  if xy is None:
    return None, "missing_xy"
  if isinstance(xy, (str, bytes, Mapping)):
    return [_json_scalar(xy)], "invalid_xy"
  try:
    values = list(xy)
  except TypeError:
    return [_json_scalar(xy)], "invalid_xy"
  diagnostic_xy = [_json_scalar(value) for value in values]
  if (len(values) != 2 or any(isinstance(value, bool) or
                             not isinstance(value, numbers.Real)
                             for value in values)):
    return diagnostic_xy, "invalid_xy"
  try:
    center = [float(value) for value in values]
  except OverflowError:
    return diagnostic_xy, "invalid_xy"
  if not all(map(math.isfinite, center)):
    return diagnostic_xy, "non_finite_xy"
  x, y = center
  if not (0 <= x < ARENA_WIDTH_CELLS and 0 <= y < ARENA_HEIGHT_CELLS):
    return center, "center_outside_arena"
  return center, None


def filter_policy_units(
  state: Mapping[str, Any], *, idx2unit: Mapping[int, str]
) -> tuple[dict[str, Any], dict[str, Any]]:
  """Return an independent policy-state copy and auditable exclusion details.

  Only ``unit_infos`` is filtered.  All other fields, retained-unit metadata,
  and numpy bar/body arrays are deep-copied without modification.  The caller
  should retain its raw state and raw detections for logging, then use the
  returned state for both policy encoding and the serialized ``policy_units``
  summary.  No WDA/model imports or live operations occur in this helper.

  A malformed unit or missing/invalid/non-finite non-tower center is excluded
  with a reason.  A recognized permanent tower BODY is always retained, even
  with an anomalous center; those exceptions are logged separately.  An
  unknown class with a valid center is retained, since this is not a class or
  confidence whitelist.
  """
  if not isinstance(state, Mapping) or not isinstance(idx2unit, Mapping):
    raise TypeError("state and idx2unit must be mappings")
  original_units = state.get("unit_infos", [])
  if (original_units is None or isinstance(original_units, (str, bytes, Mapping))):
    raise ValueError("state unit_infos must be an iterable of unit records")
  try:
    units = list(original_units)
  except TypeError as error:
    raise ValueError("state unit_infos must be an iterable of unit records") from error

  # Do not copy unit bar/body arrays twice on the latency-critical path.
  filtered = {key: copy.deepcopy(value) for key, value in state.items()
              if key != "unit_infos"}
  retained = []
  excluded = []
  tower_exceptions = []
  for index, unit in enumerate(units):
    if not isinstance(unit, Mapping):
      excluded.append({"index": index, "cls": None, "name": None,
                       "xy": None, "reason": "invalid_unit_record"})
      continue
    cls = _class_id(unit.get("cls"))
    name = idx2unit.get(cls) if cls is not None else None
    xy, reason = _center(unit.get("xy"))
    record = {
      "index": index, "cls": cls if cls is not None else _json_scalar(unit.get("cls")),
      "name": name, "xy": xy, "reason": reason,
    }
    if name in TOWER_BODY_NAMES:
      retained.append(copy.deepcopy(unit))
      if reason is not None:
        tower_exceptions.append(record)
    elif reason is not None:
      excluded.append(record)
    else:
      retained.append(copy.deepcopy(unit))
  # If no unit_infos field existed, keep that absence rather than adding data.
  if "unit_infos" in state:
    filtered["unit_infos"] = retained
  diagnostics = {
    "schema": "katacr.policy_unit_filter/v1",
    "coordinate_semantics": "unquantized_body_center_cells",
    "bounds_xy": [[0, ARENA_WIDTH_CELLS], [0, ARENA_HEIGHT_CELLS]],
    "bounds_upper_exclusive": True,
    "raw_unit_count": len(units),
    "kept_unit_count": len(retained),
    "excluded_unit_count": len(excluded),
    "excluded_by_reason": dict(Counter(item["reason"] for item in excluded)),
    "excluded": excluded,
    "tower_body_names": sorted(TOWER_BODY_NAMES),
    "preserved_towers_with_invalid_center": tower_exceptions,
    "coordinates_clamped": False,
  }
  return filtered, diagnostics
