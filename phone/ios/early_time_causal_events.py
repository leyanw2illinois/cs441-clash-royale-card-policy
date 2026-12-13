"""Replacement-event sidecar; never alters the original neural frame bank.

Author action labels are automatic negative-elixir/OCR inferences, potentially
backfilled by an offset that the archive discards.  p+1 is NOT confirmation.
This module admits only a conservative source-state rotation proxy available
by the current anchor.  It is not independent manual deployment/XY truth.
"""

import argparse
import collections
import copy
import hashlib
import io
import json
import lzma
from pathlib import Path
import tarfile


CLOCK_EPS = 1e-9
SCHEMA = "katacr.causal_event_override/v1"
RULE = {
  "candidate": "first adjacent pair with the played slot holding the same different nonempty card",
  "precondition": "pre-action state[p-1] and state[p] have identical five unique known nonempty cards",
  "slot_limit": "candidate second frame must precede the next annotated same-slot action",
  "rotation": "replacement matches old Next; both complete post hands and Next identical; other three hand slots unchanged throughout the interval",
  "no_later_retry": "a first stable replacement failing these checks rejects the event; no search for a later coincidental match",
  "memory_source_time": "first stable replacement observation (q-1)/5, not backfilled action reference p/5",
  "confirmation_time": "second adjacent source observation q/5, must be <= current anchor",
  "author_xy": "unknown for memory; the automatic action XY remains only a source reference",
  "truth_level": "source-state rotation-corroborated automatic annotation, not independent manual truth or original detector-emission time",
}


def sha(path):
  result = hashlib.sha256()
  with Path(path).open("rb") as stream:
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
      result.update(chunk)
  return result.hexdigest()


def row_order_sha256(records):
  keys = [[r["cohort"], r["episode"], r["anchor"], r["mode"], r["indices"]] for r in records]
  return hashlib.sha256(json.dumps(keys, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def author_rotation_events(replay, vocabulary):
  """Pure past-evidence plan; no inferred detector offset or XY confirmation."""
  valid = set(vocabulary.values()) - {vocabulary["empty"]}
  states, actions = replay["state"], replay["action"]
  plays = [p for p, action in enumerate(actions) if action["card_id"]]
  same_slot = {slot: [p for p in plays if int(actions[p]["card_id"]) == slot] for slot in range(1, 5)}
  events = {}
  for p in plays:
    if p + 1 >= len(states):
      continue
    slot = int(actions[p]["card_id"])
    if not 1 <= slot <= 4:
      raise ValueError("invalid author annotation slot")
    before = list(map(int, states[p]["cards"]))
    identity = before[slot] if len(before) == 5 and before[slot] in valid else -1
    event = {"source_action_index": p, "source_successor_index": p + 1,
      "source_reference_time": p / 5., "slot": slot, "card_policy_id": identity,
      "source_identity_known": identity >= 0, "confirmed": False, "confirmation_index": None,
      "memory_source_time": None, "confirmation_time": None,
      "xy_reference": None if actions[p]["xy"] is None else list(map(float, actions[p]["xy"])), "xy_verified": False,
      "identity_source": "automatic_author_annotation_plus_pre_action_card_and_source_rotation_proxy",
      "independent_manual_truth": False, "detector_emission_time_known": False,
      "reason": "pre_state_unusable"}
    events[p + 1] = event
    if (identity < 0 or len(set(before)) != 5 or any(card not in valid for card in before) or p == 0 or
        list(map(int, states[p - 1]["cards"])) != before):
      continue
    limit = next((i for i in same_slot[slot] if i > p), len(states))
    candidate = None
    for q in range(p + 2, limit):
      left, right = list(map(int, states[q - 1]["cards"])), list(map(int, states[q]["cards"]))
      if len(left) == len(right) == 5 and left[slot] == right[slot] and right[slot] in valid and right[slot] != identity:
        candidate = q
        break
    if candidate is None:
      event["reason"] = "no_two_frame_replacement_before_next_same_slot_annotation"
      continue
    q = candidate
    left, right = list(map(int, states[q - 1]["cards"])), list(map(int, states[q]["cards"]))
    event["first_stable_replacement_index"] = q
    if right[slot] != before[0]:
      event["reason"] = "first_replacement_not_old_next"
      continue
    if (left != right or len(set(right)) != 5 or any(card not in valid for card in right) or right[0] == before[0]):
      event["reason"] = "post_hand_or_next_not_two_frame_consistent"
      continue
    others = [k for k in range(1, 5) if k != slot]
    if any(int(states[t]["cards"][k]) != before[k] for t in range(p + 1, q + 1) for k in others):
      event["reason"] = "intervening_other_hand_slot_change_or_unknown"
      continue
    event.update(confirmed=True, confirmation_index=q, memory_source_time=(q - 1) / 5.,
                 confirmation_time=q / 5., reason="first_rotation_pair_source_corroborated")
  return events


def author_override_window(record, events):
  """No future corroboration index/time is placed into model input arrays."""
  import numpy as np
  out = {"card_ids": np.full(50, -1, np.int32), "xy": np.zeros((50, 2), np.float32),
    "source_times": np.zeros(50, np.float64), "confirmation_times": np.zeros(50, np.float64),
    "verified": np.zeros(50, np.bool_), "xy_verified": np.zeros(50, np.bool_),
    "action_event_mask": np.zeros(50, np.bool_), "card_identity_known": np.zeros(50, np.bool_),
    "slots": np.zeros(50, np.int32), "successor_times": np.zeros(50, np.float64)}
  anchor = record["anchor"]
  for rank, index in enumerate(record["indices"]):
    event = events.get(index)
    if event is None:
      continue
    out["action_event_mask"][rank] = True  # Existing automatic source annotation, not new truth.
    out["slots"][rank] = event["slot"]
    out["successor_times"][rank] = index / 5.
    available = event["confirmed"] and event["confirmation_index"] <= anchor
    if not available:
      continue
    out["card_ids"][rank] = event["card_policy_id"]
    out["card_identity_known"][rank] = True
    out["source_times"][rank] = event["memory_source_time"]
    out["confirmation_times"][rank] = event["confirmation_time"]
    out["verified"][rank] = True
  return out


def build_causal_override(frame_manifest_path, output_dir, *, events_dir=None):
  """One archive pass, no CNN, original targets/bank untouched; fresh outputs."""
  import numpy as np
  try:
    from early_time_cache_data import event_window
  except ModuleNotFoundError as error:
    if error.name != "early_time_cache_data":
      raise
    from ios.early_time_cache_data import event_window
  frame_manifest_path, output_dir = Path(frame_manifest_path).resolve(), Path(output_dir).resolve()
  frame = json.loads(frame_manifest_path.read_text())
  if frame.get("stage") != "full" or frame.get("schema") != "katacr.early_time_frame_cache/v1":
    raise ValueError("sidecar requires the completed full neural frame bank")
  if sha(frame["records_file"]) != frame["records_sha256"]:
    raise ValueError("frame records changed")
  records = json.loads(Path(frame["records_file"]).read_text())
  if len(records) != 1528 or any(r["split"] not in ("train", "validation") for r in records):
    raise ValueError("require all 1528 train/development rows, no sealed test")
  if output_dir.exists():
    raise FileExistsError("fresh sidecar directory required")
  events_dir = Path(events_dir).resolve() if events_dir is not None else Path(frame["shared_file"]).parent.parent / "causal_events_v1"
  if not str(events_dir).startswith("/Users/leyanwang/tools/KataCR-early-time/20261015/"):
    raise ValueError("event arrays must be outside Drive under the new tools experiment")
  if events_dir.exists():
    raise FileExistsError("fresh event array directory required")
  archive_path, classifier_path = Path(frame["author_archive"]), Path(frame["classifier_metadata"])
  for path in (archive_path, classifier_path):
    if sha(path) != frame["source_hashes"][str(path)]:
      raise ValueError("pinned author archive/classifier vocabulary changed")
  vocabulary = {name: int(index) for name, index in json.loads(classifier_path.read_text())["card2idx"].items()}
  needed = {}
  for index, row in enumerate(records):
    if row["cohort"] == "author":
      needed.setdefault(row["episode"], []).append((index, row))
  if len(needed) != 32:
    raise ValueError("expected the pinned 30 train and two development author episodes")
  shard_info = {(item["cohort"], item["episode"]): item for item in frame["shards"]}
  output = [None] * len(records)
  source_hashes = {str(frame_manifest_path): sha(frame_manifest_path), str(Path(frame["records_file"])): frame["records_sha256"],
    str(archive_path): frame["source_hashes"][str(archive_path)], str(classifier_path): frame["source_hashes"][str(classifier_path)],
    str(Path(__file__).resolve()): sha(__file__)}
  source_summary = collections.Counter()
  reason_counts, referenced_reason_counts = collections.Counter(), collections.Counter()
  episode_receipts, event_audit = [], []
  with tarfile.open(archive_path, "r|gz") as archive:
    for member in archive:
      if member.name not in needed:
        continue
      if member.size > 64 * 1024 * 1024:
        raise ValueError("unexpected author episode size")
      blob = archive.extractfile(member).read()
      episode_sha = hashlib.sha256(blob).hexdigest()
      if episode_sha != shard_info[("author", member.name)]["source_sha256"]:
        raise ValueError("source author member differs from the completed neural bank")
      data = np.load(io.BytesIO(lzma.decompress(blob)), allow_pickle=True).item()
      events = author_rotation_events(data, vocabulary)
      referenced = {i for _, row in needed[member.name] for i in row["indices"] if i in events}
      source_summary["episodes"] += 1
      source_summary["automatically_inferred_action_annotations"] += len(events)
      source_summary["referenced_unique_action_annotations"] += len(referenced)
      source_summary["offset_fields_retained"] += sum("offset" in a for a in data["action"])
      for index, event in events.items():
        reason_counts[event["reason"]] += 1
        if index in referenced:
          referenced_reason_counts[event["reason"]] += 1
          event_audit.append({"episode": member.name, **event})
      for row_index, row in needed[member.name]:
        output[row_index] = author_override_window(row, events)
      episode_receipts.append({"member": member.name, "sha256": episode_sha})
      print(json.dumps({"author_sidecar_episodes": source_summary["episodes"], "expected": 32}), flush=True)
  if source_summary["episodes"] != 32:
    raise ValueError("missing required train/development source episode")
  # BBD uses its already hashed independent source brackets without changing
  # event identity, timestamp, confirmation, or per-anchor availability masks.
  shard_metadata, shard_clocks = {}, {}
  for row_index, row in enumerate(records):
    if row["cohort"] != "bbd":
      continue
    key = row["bank_key"]
    if key not in shard_metadata:
      item = shard_info[(row["cohort"], row["episode"])]
      if sha(item["metadata_file"]) != item["metadata_sha256"] or sha(item["npz_file"]) != item["npz_sha256"]:
        raise ValueError("BBD source event/clock shard changed")
      shard_metadata[key] = json.loads(Path(item["metadata_file"]).read_text())
      with np.load(item["npz_file"], allow_pickle=False) as stored:
        shard_clocks[key] = {int(i): float(t) for i, t in zip(stored["frame_indices"], stored["source_times"])}
      source_hashes[str(Path(item["metadata_file"]))] = item["metadata_sha256"]
      source_hashes[str(Path(item["npz_file"]))] = item["npz_sha256"]
    events = {int(index): event for index, event in shard_metadata[key]["events_by_frame"].items()}
    output[row_index] = event_window(row["indices"], shard_clocks[key], events)
  if any(item is None for item in output):
    raise ValueError("sidecar omitted a paired row")
  arrays = {key: np.stack([item[key] for item in output]) for key in output[0]}
  coverage = {}
  for row, values in zip(records, output):
    key = row["cohort"] + ":" + row["split"]
    count = coverage.setdefault(key, {"windows": 0, "annotation_exposures": 0, "available_corroborated_events": 0,
      "unavailable_or_unconfirmed_events": 0, "old_memory_windows": 0, "old_memory_events": 0,
      "old_xy_verified_events": 0, "old_xy_unknown_events": 0})
    if row["cohort"] == "author":
      anchor = row["anchor"] / 5.
    else:
      anchor = shard_clocks[row["bank_key"]][row["anchor"]]
    old = values["verified"] & (values["source_times"] < anchor - 10. - CLOCK_EPS)
    count["windows"] += 1
    count["annotation_exposures"] += int(values["action_event_mask"].sum())
    count["available_corroborated_events"] += int(values["verified"].sum())
    count["unavailable_or_unconfirmed_events"] += int((values["action_event_mask"] & ~values["verified"]).sum())
    count["old_memory_windows"] += int(old.any())
    count["old_memory_events"] += int(old.sum())
    count["old_xy_verified_events"] += int((old & values["xy_verified"]).sum())
    count["old_xy_unknown_events"] += int((old & ~values["xy_verified"]).sum())
  output_dir.mkdir(parents=True)
  events_dir.mkdir(parents=True)
  events_file = events_dir / "events.npz"
  np.savez_compressed(events_file, **arrays)
  report = {"schema": SCHEMA, "neural_bank_modified": False, "supersedes_cached_event_metadata": True,
    "neural_replay_parity_does_not_validate_old_event_metadata": True, "phone_used": False,
    "model_forward_or_optimization": False, "sealed_test_quality_read": False,
    "source_action_truth": "author automatic negative-elixir/OCR labels with lost backfill offset, not independent manual truth",
    "author_rule": RULE, "counts": dict(source_summary), "source_reason_counts": dict(reason_counts),
    "referenced_reason_counts": dict(referenced_reason_counts), "coverage": coverage,
    "author_source_members": episode_receipts,
    "remaining_limitation": "Original neural previous-action inputs still inherit source backfill; this sidecar repairs new memory eligibility, not complete original-source online causality.",
    "not_actual_deployment_time": "Author source_times are first stable replacement-observation proxies; reference p/5 is audit-only.",
    "author_event_audit": event_audit}
  report_file = output_dir / "report.json"
  with report_file.open("x") as stream:
    json.dump(report, stream, indent=2, allow_nan=False)
  manifest = {"schema": SCHEMA, "frame_manifest_file": str(frame_manifest_path), "frame_manifest_sha256": sha(frame_manifest_path),
    "records_file": frame["records_file"], "records_sha256": frame["records_sha256"], "row_order_sha256": row_order_sha256(records),
    "rows": len(records), "base_sha256": frame["base_sha256"], "events_file": str(events_file), "events_sha256": sha(events_file),
    "report_file": str(report_file), "report_sha256": sha(report_file), "source_hashes": source_hashes,
    "author_rule": RULE, "supersedes_cached_event_metadata": True, "neural_bank_modified": False,
    "event_fields": {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in arrays.items()}}
  manifest_file = output_dir / "manifest.json"
  with manifest_file.open("x") as stream:
    json.dump(manifest, stream, indent=2, allow_nan=False)
  return {"manifest_path": str(manifest_file), **manifest}


def load_causal_override(manifest_path, frame_manifest_path):
  """Strict frame/source/order binding.  This wholly replaces cached events."""
  import numpy as np
  manifest = json.loads(Path(manifest_path).read_text())
  frame_manifest_path = Path(frame_manifest_path).resolve()
  if (manifest["schema"] != SCHEMA or str(frame_manifest_path) != manifest["frame_manifest_file"] or
      sha(frame_manifest_path) != manifest["frame_manifest_sha256"]):
    raise ValueError("causal sidecar is not bound to this immutable neural frame bank")
  frame = json.loads(frame_manifest_path.read_text())
  if frame["base_sha256"] != manifest["base_sha256"] or frame["records_sha256"] != manifest["records_sha256"]:
    raise ValueError("causal sidecar original model/rows differ")
  if sha(frame["records_file"]) != manifest["records_sha256"]:
    raise ValueError("frame row data changed")
  records = json.loads(Path(frame["records_file"]).read_text())
  if len(records) != manifest["rows"] or row_order_sha256(records) != manifest["row_order_sha256"]:
    raise ValueError("causal sidecar source row order changed")
  for path, expected in manifest["source_hashes"].items():
    if sha(path) != expected:
      raise ValueError("causal sidecar pinned source changed: " + path)
  if sha(manifest["events_file"]) != manifest["events_sha256"] or sha(manifest["report_file"]) != manifest["report_sha256"]:
    raise ValueError("causal sidecar arrays/report changed")
  with np.load(manifest["events_file"], allow_pickle=False) as stored:
    events = {key: stored[key] for key in stored.files}
  if set(events) != set(manifest["event_fields"]):
    raise ValueError("causal sidecar fields differ")
  for key, field in manifest["event_fields"].items():
    if list(events[key].shape) != field["shape"] or str(events[key].dtype) != field["dtype"]:
      raise ValueError("causal sidecar shape/dtype changed")
  return {"events": events, "manifest": manifest, "report": json.loads(Path(manifest["report_file"]).read_text()),
          "row_order_sha256": manifest["row_order_sha256"]}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--frame-manifest", type=Path, required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--events-dir", type=Path)
  args = parser.parse_args()
  result = build_causal_override(args.frame_manifest, args.output_dir, events_dir=args.events_dir)
  print(json.dumps({"complete": True, "manifest": result["manifest_path"], "rows": result["rows"],
                    "neural_bank_modified": False, "supersedes_cached_event_metadata": True}), flush=True)


if __name__ == "__main__":
  main()
