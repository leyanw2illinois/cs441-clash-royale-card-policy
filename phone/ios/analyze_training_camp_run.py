#!/usr/bin/env python3
"""Summarize saved live-run evidence without loading a model or using WDA.

Usage: python ios/analyze_training_camp_run.py ios/test_out/<run-directory>
Only <run-directory>/analysis.json is written.  Missing timings remain null;
suggestions, HTTP taps, and confirmed placements are counted separately.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ACTION_TIMINGS = (
  "tap1_ms", "tap2_ms", "verification_ms", "source_frame_to_place_ms",
)
ROW_TIMINGS = ("perception_ms", "policy_ms", "decision_age_after_policy_ms")


def _number(value: Any) -> bool:
  return (
    isinstance(value, (int, float)) and not isinstance(value, bool)
    and math.isfinite(value) and value >= 0
  )


def _read_object(path: Path, warnings: list[str]) -> dict[str, Any]:
  if not path.exists():
    return {}
  try:
    value = json.loads(path.read_text(encoding="utf-8"))
  except (OSError, UnicodeError, json.JSONDecodeError) as exc:
    warnings.append(f"{path.name}: {exc}")
    return {}
  if not isinstance(value, dict):
    warnings.append(f"{path.name}: expected a JSON object")
    return {}
  return value


def _read_events(path: Path, warnings: list[str]) -> list[dict[str, Any]]:
  if not path.exists():
    return []
  rows = []
  for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
    if not line.strip():
      continue
    try:
      value = json.loads(line)
    except json.JSONDecodeError:
      warnings.append(f"events.jsonl:{line_number}: ignored incomplete or invalid JSON")
      continue
    if isinstance(value, dict):
      rows.append(value)
    else:
      warnings.append(f"events.jsonl:{line_number}: ignored non-object event")
  return rows


def _candidate(row: dict[str, Any]) -> dict[str, Any] | None:
  raw = row.get("raw_candidate")
  if isinstance(raw, dict):
    return raw
  event = row.get("suggestion")
  if isinstance(event, dict):
    value = event.get("suggestion")
    if isinstance(value, dict):
      return value
  return None


def _suggestion_id(row: dict[str, Any]) -> str | None:
  value = row.get("suggestion_id")
  if not value and isinstance(row.get("suggestion"), dict):
    value = row["suggestion"].get("suggestion_id")
  return value if isinstance(value, str) and value else None


def _suggested_card(row: dict[str, Any]) -> str | None:
  candidate = _candidate(row)
  if not candidate:
    return None
  if isinstance(candidate.get("card"), str):
    return candidate["card"]
  cards, slot = row.get("cards"), candidate.get("slot")
  if isinstance(cards, list) and isinstance(slot, int) and 0 <= slot < len(cards):
    return cards[slot]
  return None


def _statistics(values: list[float]) -> dict[str, Any]:
  return {
    "count": len(values),
    "p50": round(statistics.median(values), 3) if values else None,
    "max": round(max(values), 3) if values else None,
  }


def _opponent_counts(row: dict[str, Any]) -> dict[str, int] | None:
  perception = row.get("opponent_perception")
  if not isinstance(perception, dict):
    return None
  units = perception.get("policy_units")
  if isinstance(units, list):
    return dict(Counter(
      unit["name"] for unit in units
      if isinstance(unit, dict) and isinstance(unit.get("name"), str)
      and not unit.get("is_tower") and unit.get("bel") != 0
      and unit.get("side") != "player"
    ))
  counts = perception.get("unit_counts")
  if isinstance(counts, dict):
    return {
      name: count for name, count in counts.items()
      if isinstance(name, str) and isinstance(count, int)
      and not isinstance(count, bool) and count > 0
    }
  return None


def analyze_run(output_dir: Path) -> dict[str, Any]:
  output_dir = output_dir.expanduser().resolve()
  if not output_dir.is_dir():
    raise NotADirectoryError(output_dir)
  warnings: list[str] = []
  summary = _read_object(output_dir / "summary.json", warnings)
  rows = _read_events(output_dir / "events.jsonl", warnings)
  decisions = [row for row in rows if row.get("event") == "decision_tick"]
  policy_decisions = [row for row in decisions if any(
    key in row for key in ("policy_ms", "raw_candidate", "suggestion", "aligned_previous_action")
  )]
  by_suggestion = {_suggestion_id(row): row for row in decisions if _suggestion_id(row)}
  by_frame = {row["frame_id"]: row for row in decisions if "frame_id" in row}

  # A result is saved before the decision row.  A verifier exception can
  # therefore leave a real two-tap attempt with no corresponding JSONL row.
  # Merge by suggestion ID or evidence directory, then let result.json win.
  actions: list[dict[str, Any]] = []
  action_by_id: dict[str, dict[str, Any]] = {}
  action_by_dir: dict[str, dict[str, Any]] = {}

  def add_action(record: dict[str, Any], *, result_file: Path | None = None,
                 decision_row: dict[str, Any] | None = None) -> None:
    sid = _suggestion_id(record)
    directory = result_file.parent.name if result_file else None
    if directory is None and isinstance(record.get("evidence_dir"), str):
      directory = Path(record["evidence_dir"]).name
    item = action_by_id.get(sid) if sid else None
    if item is None and directory:
      item = action_by_dir.get(directory)
    if item is None:
      item = {"record": {}, "result_file": None, "decision_row": None}
      actions.append(item)
    item["record"].update(record)
    if result_file:
      item["result_file"] = str(result_file.relative_to(output_dir))
    if decision_row is not None:
      item["decision_row"] = decision_row
    if sid:
      action_by_id[sid] = item
    if directory:
      action_by_dir[directory] = item

  for row in rows:
    execution = row.get("execution")
    if isinstance(execution, dict):
      add_action(execution, decision_row=row if row in decisions else None)
    elif row.get("event") in ("action_executed", "action_rejected_by_game"):
      add_action(row)
  result_paths = sorted(output_dir.glob("action_*/result.json"))
  for path in result_paths:
    record = _read_object(path, warnings)
    if record:
      add_action(record, result_file=path)

  metrics = {key: [] for key in (
    *ROW_TIMINGS, *ACTION_TIMINGS, "tap_ms", "source_age_before_policy_ms",
    "source_frame_age_ms",
  )}
  for row in rows:
    for key in ROW_TIMINGS:
      if _number(row.get(key)):
        metrics[key].append(float(row[key]))
    if _number(row.get("source_frame_age_ms")):
      metrics["source_frame_age_ms"].append(float(row["source_frame_age_ms"]))
    gate = row.get("gate")
    if isinstance(gate, dict) and _number(gate.get("frame_age_ms")):
      metrics["source_age_before_policy_ms"].append(float(gate["frame_age_ms"]))

  candidate_rejections = Counter(
    row["candidate_rejected"] for row in decisions
    if isinstance(row.get("candidate_rejected"), str)
  )
  skipped_frames = Counter(
    row.get("reason", "unknown") for row in rows if row.get("event") == "frame_skipped"
  )
  action_rejections: Counter[str] = Counter()
  timeline = []
  recovered_decisions = recovered_candidates = attempted = confirmed = taps_sent = 0
  for item in actions:
    record = item["record"]
    sid = _suggestion_id(record)
    source = record.get("model_source_frame")
    source = source if isinstance(source, dict) else {}
    linked = item["decision_row"]
    if linked is None and sid:
      linked = by_suggestion.get(sid)
    if linked is None:
      linked = by_frame.get(source.get("frame_id"))
    recovered = linked is None
    recovered_decisions += int(recovered)
    original_suggestion_row = by_suggestion.get(sid) if sid else None
    candidate_logged = (
      (linked is not None and _candidate(linked) is not None)
      or (original_suggestion_row is not None and _candidate(original_suggestion_row) is not None)
    )
    recovered_candidates += int(not candidate_logged)
    action_taps = record.get("taps_sent", 0)
    action_taps = action_taps if isinstance(action_taps, int) and not isinstance(action_taps, bool) else 0
    taps_sent += max(action_taps, 0)
    placed = record.get("placement_confirmed") is True
    placed = placed and record.get("card_consumed_confirmed") is not False
    # A recorded placement proves an attempt even if an older writer omitted
    # its tap counter.  Do not invent a tap count from that confirmation.
    attempted += int(action_taps > 0 or placed)
    confirmed += int(placed)
    if record.get("event") == "action_rejected_by_game":
      action_rejections["action_rejected_by_game"] += 1
    timing = {key: record[key] for key in ACTION_TIMINGS if _number(record.get(key))}
    for key, value in timing.items():
      metrics[key].append(float(value))
    for key in ("tap1_ms", "tap2_ms"):
      if key in timing:
        metrics["tap_ms"].append(float(timing[key]))
    before_gate = record.get("before_gate")
    before_gate = before_gate if isinstance(before_gate, dict) else {}
    if recovered and _number(before_gate.get("frame_age_ms")):
      metrics["source_age_before_policy_ms"].append(float(before_gate["frame_age_ms"]))
    game_time = record.get("game_time", source.get("game_time", before_gate.get("timer")))
    if game_time is None and linked is not None:
      game_time = linked.get("game_time")
    timeline.append({
      "result_file": item["result_file"], "suggestion_id": sid,
      "game_time": game_time, "confirmed_game_time": record.get("confirmed_game_time"),
      "source_frame_id": source.get("frame_id", linked.get("frame_id") if linked else None),
      "source_captured_at": source.get("captured_at", linked.get("captured_at") if linked else None),
      "card": record.get("recognized_card", record.get("card")),
      "action": record.get("action"), "event": record.get("event"),
      "taps_sent": action_taps, "placement_confirmed": placed,
      "status": "confirmed" if placed else "unconfirmed",
      "recovered_unlogged_decision": recovered, "timing_ms": timing,
    })

  previous_counts = None
  classes = set()
  changes = []
  for row in decisions:
    counts = _opponent_counts(row)
    if counts is None:
      continue
    classes.update(counts)
    if counts != previous_counts:
      added = {} if previous_counts is None else dict(Counter(counts) - Counter(previous_counts))
      removed = {} if previous_counts is None else dict(Counter(previous_counts) - Counter(counts))
      changes.append({
        "game_time": row.get("game_time"), "frame_id": row.get("frame_id"),
        "initial_observation": previous_counts is None, "unit_counts": counts,
        "added_unit_counts": added, "removed_unit_counts": removed,
        "suggested_card": _suggested_card(row), "candidate": _candidate(row),
        "candidate_rejected": row.get("candidate_rejected"),
      })
    previous_counts = counts

  live_result = summary.get("live_result")
  live_result = live_result if isinstance(live_result, dict) else {}
  reported_actions = live_result.get("actions")
  if isinstance(reported_actions, int) and reported_actions != confirmed:
    warnings.append(
      f"summary reports {reported_actions} actions, but explicit placement confirmations total {confirmed}"
    )
  return {
    "schema": "katacr.training_camp_analysis/v1",
    "output_dir": str(output_dir), "analyzed_at": datetime.now(timezone.utc).isoformat(),
    "run_status": summary.get("status"), "stop_reason": live_result.get("stop_reason"),
    "run_finished": bool(summary.get("finished_at")), "summary_error": summary.get("error"),
    "configured_max_actions": summary.get("max_actions"),
    "configured_max_frame_age_seconds": summary.get("max_frame_age_seconds"),
    "counts": {
      "event_rows": len(rows), "decision_ticks_logged": len(decisions),
      "policy_decisions_logged": len(policy_decisions),
      "decisions_recovered_from_action_results": recovered_decisions,
      "decision_count": len(policy_decisions) + recovered_decisions,
      "candidates_logged": sum(_candidate(row) is not None for row in decisions),
      "candidates_recovered_from_action_results": recovered_candidates,
      "candidate_count": sum(_candidate(row) is not None for row in decisions) + recovered_candidates,
      "candidate_rejection_count": sum(candidate_rejections.values()),
      "action_records": len(actions), "attempted_actions": attempted,
      "confirmed_placements": confirmed, "unconfirmed_attempts": attempted - confirmed,
      "taps_sent": taps_sent,
    },
    "candidate_rejections": dict(candidate_rejections), "frame_skips": dict(skipped_frames),
    "action_rejections": dict(action_rejections),
    "metrics_ms": {key: _statistics(values) for key, values in metrics.items()},
    "opponent_policy_classes": sorted(classes), "opponent_class_changes": changes,
    "action_timeline": timeline, "summary_reported_live_result": live_result,
    "input_warnings": warnings,
    "interpretation": {
      "placements": "Only explicit placement_confirmed=true counts; suggestions and taps are separate.",
      "opponents": "Only logged policy units are summarized; class changes do not prove a tactical response.",
      "timings": "Only recorded finite timings are aggregated; absent measurements remain null.",
      "source_age_before_policy_ms": "Gate frame age includes perception and occurs before policy inference.",
      "source_frame_age_ms": "Only an explicit source_frame_age_ms field is used; age is not estimated.",
      "source_frame_to_place_ms": "Recorded source capture to completion of the placement tap, not confirmation.",
    },
  }


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("output_dir", type=Path, help="existing live-run output directory")
  args = parser.parse_args(argv)
  try:
    analysis = analyze_run(args.output_dir)
  except (OSError, ValueError) as exc:
    parser.error(str(exc))
  path = Path(analysis["output_dir"]) / "analysis.json"
  path.write_text(json.dumps(analysis, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
  print(json.dumps({"analysis": str(path), "counts": analysis["counts"]}, ensure_ascii=False))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
