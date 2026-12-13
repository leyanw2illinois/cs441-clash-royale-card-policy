"""Pure train/development input planning for the context × time-feature study.

No inference, optimization, phone access, synthetic frames or target rewriting.
The two cohorts are paired at the same current anchor.  Author inputs reuse
the old cache's full and genuinely encoded preferred-10s views.  A changed BBD
history produces an explicit pending encode plan, NEVER the old full tokens.

Only train/validation rows are accepted by default.  Test rows are filtered
before any prediction or quality field is examined.  A separate explicit
allow_sealed_test=True author-only call permits only the complete pinned test
group, never a mixed train/test selection.  Author source time is index / 5, a
nominal array sampling scale rather than recovered video PTS.  BBD time uses
actual source_pts.  Targets remain unchanged; separate reliability masks say
which targets may enter each loss or metric.
"""

import copy
import hashlib
import io
import json
import lzma
import math
from numbers import Integral
from pathlib import Path


CONTEXTS = ("full50", "10s_preferred")
AUTHOR_MODES = ("dense", "phone_irregular", "phone_confirmation_gap")
SPLITS = ("train", "validation")
SEALED_AUTHOR_GROUP = "20240512_133140"


def _sha256(path):
  digest = hashlib.sha256()
  with Path(path).open("rb") as stream:
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def _allowed_splits(values, *, allow_sealed_test=False):
  values = tuple(values)
  if allow_sealed_test and values == ("test",):
    return values
  if not values or any(value not in SPLITS for value in values):
    raise ValueError("only train and validation/development are permitted")
  return values


def _indices(record):
  result = list(record["indices"])
  if (not 4 <= len(result) <= 50 or result != sorted(set(result)) or
      any(isinstance(i, bool) or not isinstance(i, Integral) or i < 0 for i in result) or
      result[-1] != record["anchor"] or len(result) != record["actual_steps"]):
    raise ValueError("invalid causal history: require 4..50 distinct actual frames ending at anchor")
  return [int(i) for i in result]


def timing_features(times):
  """Registered log1p(delta/.2), log1p(age), validity; right padding is zero."""
  times = [float(value) for value in times]
  if (not 4 <= len(times) <= 50 or any(not math.isfinite(value) for value in times) or
      any(b <= a for a, b in zip(times, times[1:]))):
    raise ValueError("timing requires actual finite increasing source times")
  delta = [0.] + [b - a for a, b in zip(times, times[1:])]
  age = [times[-1] - time for time in times]
  features = [[math.log1p(gap / .2), math.log1p(old), 1.] for gap, old in zip(delta, age)]
  features.extend([[0., 0., 0.]] * (50 - len(times)))
  return {"time_features": features, "delta_seconds": delta, "age_seconds": age,
          "span_seconds": age[0], "source_times_seconds": times}


def target_masks(record):
  """Do not mutate an unknown target into an asserted different label."""
  target = record["target"]
  if len(target) != 4:
    raise ValueError("target must be slot/y/x/delay")
  slot, y, x, delay = target
  if (any(isinstance(v, bool) or not isinstance(v, Integral) for v in target) or
      not -1 <= slot < 4 or not 0 <= delay <= 20):
    raise ValueError("target slot/delay is outside the declared source vocabulary")
  reliable = bool(record.get("target_verified", record["cohort"] == "author"))
  slot_mask = reliable and slot >= 0 and delay < 20
  position_mask = slot_mask and bool(record.get("position_ok", False))
  if position_mask and not (0 <= y < 32 and 0 <= x < 18):
    raise ValueError("spatially supervised target is out of bounds")
  return {"timing_target_mask": True, "slot_target_mask": slot_mask,
          "position_target_mask": position_mask, "delay_censored": delay == 20,
          "target_verified": reliable}


def _new_cohort():
  return {"records": [], "tokens": [], "source_indices": []}


def _normal_record(record, *, context, mode, source_index, baseline_prediction, times, clock):
  row = copy.deepcopy(record)
  ids = _indices(row)
  row.update(timing_features(times))
  row.update(target_masks(row))
  fallback = bool(row.get("fallback_to_original_full_history", row.get("trim_rejected", False)))
  row.update(context_cohort=context, source_mode=row["mode"], mode=mode,
             source_cache_index=source_index, baseline_prediction=copy.deepcopy(baseline_prediction),
             clock=clock, indices=ids, actual_steps=len(ids), padding_steps=50 - len(ids),
             non_native=any(gap > .21 for gap in row["delta_seconds"][1:]) and not fallback,
             paired_key=f"{row['cohort']}|{row['episode']}|{row['anchor']}|{mode}",
             data_role={"train": "train", "validation": "development", "test": "sealed_final_evaluation"}[row["split"]],
             window_preference_seconds=10. if context == "10s_preferred" else None,
             window_limit_met=row["span_seconds"] <= 10. + 1e-8 if context == "10s_preferred" else None,
             requires_encode=False, token_source_index=source_index)
  return row


def _append(cohort, record, token, source_index):
  cohort["records"].append(record)
  cohort["tokens"].append(token)
  cohort["source_indices"].append(source_index)


def build_author_context_cohorts(records, tokens, *, allowed_splits=SPLITS, allow_sealed_test=False):
  """Reuse three full anchor views and their true corresponding 10s tokens.

  Dense is the same real history in both cohorts, not duplicated extra modes.
  ``tokens`` is any sequence with one token tensor per input record; references
  are returned without modifying their contents.  The caller may stack them.
  """
  allowed = _allowed_splits(allowed_splits, allow_sealed_test=allow_sealed_test)
  if len(records) != len(tokens):
    raise ValueError("records and token rows differ")
  selected, by_key = [], {}
  for index, row in enumerate(records):
    if row["split"] not in allowed:
      continue  # Do not inspect test predictions or quality fields.
    if row["cohort"] != "author":
      continue
    if row["split"] == "test" and SEALED_AUTHOR_GROUP not in row["episode"]:
      raise ValueError("only the explicitly pinned sealed author recording may be opened")
    key = (row["episode"], row["anchor"], row["mode"])
    if key in by_key:
      raise ValueError("duplicate author anchor/mode")
    by_key[key] = (index, row)
    if row["mode"] in AUTHOR_MODES:
      selected.append((index, row))
  result = {context: _new_cohort() for context in CONTEXTS}
  for full_index, full in selected:
    mode = full["mode"]
    short_mode = mode if mode == "dense" else mode + "_10s"
    short_key = (full["episode"], full["anchor"], short_mode)
    if short_key not in by_key:
      raise ValueError("missing paired encoded author 10s view")
    short_index, short = by_key[short_key]
    if (list(full["target"]) != list(short["target"]) or
        list(full["hand_cards"]) != list(short["hand_cards"])):
      raise ValueError("paired author views disagree on current target/hand")
    baseline = full.get("original_prediction")
    if baseline is None or len(baseline) != 4:
      raise ValueError("full author baseline prediction is missing")
    for context, index, source in (("full50", full_index, full),
                                    ("10s_preferred", short_index, short)):
      ids = _indices(source)
      row = _normal_record(source, context=context, mode=mode, source_index=index,
                           baseline_prediction=baseline, times=[i / 5. for i in ids],
                           clock="author_array_index_div5_not_video_PTS")
      if context == "10s_preferred" and not row["window_limit_met"] and not row.get("trim_rejected", False):
        raise ValueError("encoded author view exceeds 10s without an explicit fallback")
      _append(result[context], row, tokens[index], index)
  full_pairs = {r["paired_key"] for r in result["full50"]["records"]}
  short_pairs = {r["paired_key"] for r in result["10s_preferred"]["records"]}
  if full_pairs != short_pairs:
    raise ValueError("unpaired author cohorts")
  result["summary"] = {
    "author_pairs": len(selected), "test_quality_read": allowed == ("test",),
    "sealed_test_explicitly_authorized": allowed == ("test",) and allow_sealed_test,
    "source_clock": "author_array_index_div5_not_video_PTS",
    "counts_by_split": {split: sum(r["split"] == split for _, r in selected) for split in allowed},
    "preferred_fallback_n": sum(bool(r.get("trim_rejected", False)) for r in result["10s_preferred"]["records"]),
  }
  return result


def bbd_action_successors(data):
  """Align a verified actual event with the first accepted later observation.

  BBD is sparsely sampled, so this is NOT blindly array_index + 1.  For author
  5 Hz data the corresponding convention is action[p] -> state[p + 1].
  Multiple actions sharing one accepted successor are ambiguous and fail any
  history that would include that successor; they are never converted to noop.
  """
  valid = [i for i, row in enumerate(data["rows"]) if row["valid"] and data["state"][i] is not None]
  by_successor, collision_times = {}, {}
  for action in data["verified_actions"]:
    event_time = float(action["video_t"])
    successor = next((i for i in valid if data["rows"][i]["source_pts"] > event_time), None)
    if successor is None:
      continue
    if successor in collision_times:
      collision_times[successor].append(event_time)
    elif successor in by_successor:
      collision_times[successor] = [by_successor.pop(successor)["video_t"], event_time]
    else:
      by_successor[successor] = action
  return {"actions": by_successor, "collision_times": collision_times}


def _check_bbd_history(data, indices, alignment):
  times = [float(data["rows"][i]["source_pts"]) for i in indices]
  if any(not data["rows"][i]["valid"] or data["state"][i] is None for i in indices):
    raise ValueError("unapproved BBD state in history")
  timing_features(times)
  start, end = times[0], times[-1]
  needed = [i for i in alignment["actions"] if start <= data["rows"][i]["source_pts"] <= end]
  if any(i not in indices for i in needed):
    raise ValueError("BBD history omitted an actual past-action successor")
  if any(start <= data["rows"][i]["source_pts"] <= end for i in alignment["collision_times"]):
    raise ValueError("BBD action collision cannot be represented by one previous-action token")
  return times


def _bbd_row(record, data, alignment, indices, *, context, source_index, fallback_reason=None):
  source = copy.deepcopy(record)
  source.update(indices=indices, actual_steps=len(indices), trim_rejected=fallback_reason is not None,
                fallback_to_original_full_history=fallback_reason is not None)
  times = _check_bbd_history(data, indices, alignment)
  proof = next((action for action in data["verified_actions"]
                if abs(float(action["video_t"]) - float(record["event_time"])) < 1e-6), None)
  if source.get("target_verified", False) and proof is None:
    raise ValueError("verified BBD target lacks independent source evidence")
  if source.get("position_ok", False) and not (proof and proof["spatial_verified"] and source.get("target_verified", False)):
    raise ValueError("BBD spatial mask lacks an independently verified action")
  row = _normal_record(source, context=context, mode=record["mode"], source_index=source_index,
                       baseline_prediction=record.get("original_prediction"), times=times,
                       clock="actual_video_source_pts")
  row["hand_cards"] = [int(c) for c in data["state"][record["anchor"]]["cards"][1:]]
  row["fallback_reason"] = fallback_reason
  row["action_successor_indices"] = [i for i in indices if i in alignment["actions"]]
  return row


def plan_bbd_context_cohorts(records, tokens, datasets, *, max_seconds=10., allowed_splits=SPLITS):
  """Return full-token references plus explicit true-encoding plans for trims.

  Changed 10s rows have ``tokens[row] is None`` and ``requires_encode=True``.
  Each encode plan has cohort_row, indices, source states and exact previously
  verified actions.  No source state or target is altered.  Calling code must
  run the full upstream model and fill these pending positions before training.
  """
  allowed = _allowed_splits(allowed_splits)
  if len(records) != len(tokens):
    raise ValueError("records and token rows differ")
  max_seconds = float(max_seconds)
  if not math.isfinite(max_seconds) or max_seconds <= 0:
    raise ValueError("max_seconds must be finite and positive")
  result = {context: _new_cohort() for context in CONTEXTS}
  result["encode_plans"] = []
  summary = {split: {"rows": 0, "reused": 0, "requires_encode": 0, "fallback_lt4": 0,
                     "omitted_actions": 0} for split in allowed}
  alignments = {}
  for source_index, record in enumerate(records):
    if record["split"] not in allowed:
      continue
    if record["cohort"] != "bbd":
      continue
    data = datasets[record["episode"]]
    if record["episode"] not in alignments:
      alignments[record["episode"]] = bbd_action_successors(data)
    alignment = alignments[record["episode"]]
    indices = _indices(record)
    full = _bbd_row(record, data, alignment, indices, context="full50", source_index=source_index)
    _append(result["full50"], full, tokens[source_index], source_index)
    end = full["source_times_seconds"][-1]
    trimmed = [i for i in indices if float(data["rows"][i]["source_pts"]) >= end - max_seconds - 1e-8]
    fallback = None
    if len(trimmed) < 4:
      fallback = "physical window contains too few distinct real observations"
      trimmed = list(indices)
    short = _bbd_row(record, data, alignment, trimmed, context="10s_preferred", source_index=source_index,
                      fallback_reason=fallback)
    short.update(window_preference_seconds=max_seconds,
                 window_limit_met=short["span_seconds"] <= max_seconds + 1e-8)
    changed = trimmed != indices
    row_index = len(result["10s_preferred"]["records"])
    if changed:
      short.update(requires_encode=True, token_source_index=None)
      previous_actions = []
      for index in trimmed:
        action = alignment["actions"].get(index)
        previous_actions.append({"card_id": int(action["slot"]), "xy": copy.deepcopy(action["xy_cells"])}
                                if action is not None else {"card_id": 0, "xy": None})
      result["encode_plans"].append({
        "context_cohort": "10s_preferred", "cohort_row": row_index,
        "source_cache_index": source_index, "episode": record["episode"],
        "anchor": record["anchor"], "indices": list(trimmed),
        "states": [data["state"][i] for i in trimmed],
        "game_timesteps": [data["state"][i]["time"] for i in trimmed],
        "previous_actions": previous_actions, "record": short,
      })
    _append(result["10s_preferred"], short, None if changed else tokens[source_index], source_index)
    count = summary[record["split"]]
    count["rows"] += 1
    count["requires_encode"] += changed
    count["reused"] += not changed
    count["fallback_lt4"] += fallback is not None
  result["summary"] = {"counts_by_split": summary, "test_quality_read": False,
                       "source_clock": "actual_video_source_pts", "max_seconds": max_seconds}
  return result


def build_encode_features(plan, build_feature, state_filter=None):
  """Use a caller's already-loaded author feature builder; no CNN is invoked.

  A state_filter may return a cleaned state or ``(cleaned_state, audit)`` as
  offline_filter_units does.  Raw arrays are read-only inputs to the callback.
  """
  if len(plan["states"]) != len(plan["previous_actions"]) or len(plan["states"]) != len(plan["indices"]):
    raise ValueError("encode-plan source rows/actions are unpaired")
  result = []
  for state, action in zip(plan["states"], plan["previous_actions"]):
    if state_filter is not None:
      filtered = state_filter(state)
      state = filtered[0] if isinstance(filtered, tuple) else filtered
    result.append(build_feature(state, action))
  return result


def fill_encoded_tokens(cohort, encoded_by_row):
  """Materialize all pending rows without substituting their old full tokens.

  Returns a new cohort.  ``encoded_by_row`` maps a pending cohort row to the
  newly computed token tensor; missing, extraneous or None results fail.
  """
  pending = {i for i, row in enumerate(cohort["records"]) if row.get("requires_encode", False)}
  if set(encoded_by_row) != pending or any(encoded_by_row[i] is None for i in pending):
    raise ValueError("every and only pending changed history needs a true encoded tensor")
  out = {"records": copy.deepcopy(cohort["records"]), "tokens": list(cohort["tokens"]),
         "source_indices": list(cohort["source_indices"])}
  for index in pending:
    if out["tokens"][index] is not None:
      raise ValueError("pending changed history already contains an old/full tensor")
    out["tokens"][index] = encoded_by_row[index]
    out["records"][index]["requires_encode"] = False
    out["records"][index]["encoded_context_history"] = True
  if any(token is None for token in out["tokens"]):
    raise ValueError("unencoded data cannot enter training")
  return out


def _load_cache(cache_dir):
  """Read/hash existing immutable cache; no test metric is inspected."""
  import numpy as np
  cache_dir = Path(cache_dir)
  manifest_path, records_path = cache_dir / "manifest.json", cache_dir / "records.json"
  manifest = json.loads(manifest_path.read_text())
  token_path = Path(manifest["tokens_file"])
  if _sha256(token_path) != manifest["tokens_sha256"]:
    raise ValueError("frozen source tokens changed")
  records = json.loads(records_path.read_text())
  tokens = np.load(token_path, allow_pickle=False)["tokens"]
  if tokens.shape != (len(records), 150, 192):
    raise ValueError("source token tensor shape differs")
  provenance = {"manifest_sha256": _sha256(manifest_path), "records_sha256": _sha256(records_path),
                "tokens_sha256": manifest["tokens_sha256"], "base_params_sha256": manifest["base_params_sha256"],
                "source_cache": str(cache_dir.resolve())}
  return records, tokens, provenance


def load_author_context_cohorts(cache_dir, *, allowed_splits=SPLITS, allow_sealed_test=False):
  """Load train/development by default; require an explicit sealed-only switch.

  The caller must first freeze its selection and pass integration/old-control
  gates.  This pure loader cannot certify those external experiment receipts.
  It never implicitly enables test or allows train/test mixing.
  """
  allowed = _allowed_splits(allowed_splits, allow_sealed_test=allow_sealed_test)
  if allowed == ("test",):
    manifest = json.loads((Path(cache_dir) / "manifest.json").read_text())
    if manifest.get("final_holdout_group") != SEALED_AUTHOR_GROUP:
      raise ValueError("cache does not declare the pinned sealed author recording")
  records, tokens, provenance = _load_cache(cache_dir)
  result = build_author_context_cohorts(records, tokens, allowed_splits=allowed,
                                      allow_sealed_test=allow_sealed_test)
  result["provenance"] = provenance
  return result


def load_bbd_context_cohorts(cache_dir, compiled_dir, *, max_seconds=10., allowed_splits=SPLITS):
  """Load only needed compiled train/development battles, never a test battle."""
  import numpy as np
  allowed = _allowed_splits(allowed_splits)
  records, tokens, provenance = _load_cache(cache_dir)
  needed = {r["episode"] for r in records if r["split"] in allowed and r["cohort"] == "bbd"}
  summary_path = Path(compiled_dir) / "summary.json"
  summary = json.loads(summary_path.read_text())
  datasets, source_hashes = {}, {}
  for item in summary["battles"]:
    if item["battle_tag"] not in needed:
      continue
    path = Path(item["file"])
    if _sha256(path) != item["sha256"]:
      raise ValueError("compiled BBD source changed")
    datasets[item["battle_tag"]] = np.load(io.BytesIO(lzma.decompress(path.read_bytes())), allow_pickle=True).item()
    source_hashes[str(path)] = item["sha256"]
  if set(datasets) != needed:
    raise ValueError("needed BBD development/train source is missing")
  result = plan_bbd_context_cohorts(records, tokens, datasets, max_seconds=max_seconds, allowed_splits=allowed)
  provenance.update(compiled_summary_sha256=_sha256(summary_path), compiled_source_sha256=source_hashes)
  result["provenance"] = provenance
  return result
