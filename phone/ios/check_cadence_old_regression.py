"""Read-only old-data regression of one frozen cadence residual.

This is NOT a new holdout, a hyperparameter search, a full-game replay, or a
deployment authorization.  It evaluates old author 000112 and old Badr only.
Original upstream tokens are reused without rerunning the CNN.  Consequently
the tested histories are exactly the old cached histories, NOT newly encoded
10-second contexts.  The report cannot certify the complete context+adapter
policy.  No new sealed test group is opened or summarized.
"""

import argparse
import hashlib
import io
import json
import lzma
import math
import os
from pathlib import Path
import socket
import tarfile


HERE = Path(__file__).resolve().parent
OLD_AUTHOR_GROUP = "20240512_000112"
OLD_BADR = "00YYY0RUC80J"


def sha256(path):
  digest = hashlib.sha256()
  with Path(path).open("rb") as stream:
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def _checked_indices(record):
  indices = record["indices"]
  if (not isinstance(indices, list) or not 4 <= len(indices) <= 50 or
      any(type(index) is not int or index < 0 for index in indices) or
      indices != sorted(set(indices)) or indices[-1] != record["anchor"] or
      len(indices) != record["actual_steps"]):
    raise ValueError("invalid actual-history indices")
  return indices


def _time_features(times):
  """Same finite transforms as the registered training code; no target input."""
  if (not 4 <= len(times) <= 50 or any(not math.isfinite(t) for t in times) or
      any(b <= a for a, b in zip(times, times[1:]))):
    raise ValueError("time features require ordered actual source times")
  delta = [0.] + [b - a for a, b in zip(times, times[1:])]
  age = [times[-1] - time for time in times]
  features = [[math.log1p(dt / .2), math.log1p(old), 1.] for dt, old in zip(delta, age)]
  features.extend([[0., 0., 0.]] * (50 - len(times)))
  return features, delta, age


def _checked_hand(cards):
  hand = [int(card) for card in cards[1:]]
  if len(hand) != 4 or any(not 0 <= card < 11 for card in hand):
    raise ValueError("current hand is outside the original policy vocabulary")
  return hand


def _finish_record(record, times, cards, *, clock):
  out = dict(record)
  features, delta, age = _time_features(times)
  out.update(time_features=features, delta_seconds=delta, age_seconds=age,
             hand_cards=_checked_hand(cards), span_seconds=age[0],
             non_native=any(dt > .21 for dt in delta[1:]), clock=clock)
  return out


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--experiment", type=Path, required=True)
  parser.add_argument("--cache", type=Path, required=True,
                      help="Selected new experiment cache: reads manifest ONLY, never its records/test metrics")
  parser.add_argument("--author-cache", type=Path,
                      default=HERE / "test_out/temporal_block_author_cache_20261014")
  parser.add_argument("--bbd-cache", type=Path,
                      default=HERE / "test_out/bbd_chronological_next_20261015")
  parser.add_argument("--compiled-bbd", type=Path,
                      default=Path("/Users/leyanwang/tools/KataCR-bbd-states/20261015-final-compiled"))
  parser.add_argument("--archive", type=Path,
                      default=Path("/Users/leyanwang/tools/KataCR-full-transfer-20261010.tar.gz"))
  parser.add_argument("--output", type=Path)
  parser.add_argument("--diagnostic-weights", type=Path,
                      help="Explicit unselected failed trial, diagnostics only; never creates SELECTION.json")
  parser.add_argument("--diagnostic-weights-sha256",
                      help="Required SHA256 pin when diagnostic weights bypass the absent selection")
  args = parser.parse_args()
  diagnostic = args.diagnostic_weights is not None
  if diagnostic != (args.diagnostic_weights_sha256 is not None):
    parser.error("diagnostic weights and their explicit SHA256 pin must be provided together")
  selection_file = args.experiment / "SELECTION.json"
  if not selection_file.is_file() and not diagnostic:
    print(json.dumps({"skipped": True, "reason": "no frozen SELECTION.json; no regression run",
                      "phone_used": False, "new_holdout_read": False}), flush=True)
    return
  selection_manifest_file = args.cache / "manifest.json"
  selected_manifest = json.loads(selection_manifest_file.read_text())
  cache_manifest_sha = sha256(selection_manifest_file)
  if diagnostic:
    selection_sha = None
    weights = args.diagnostic_weights
    expected_weights_sha = args.diagnostic_weights_sha256.lower()
    training_file = args.experiment / "TRAINING.json"
    training = json.loads(training_file.read_text())
    if training["base_sha256"] != selected_manifest["base_params_sha256"]:
      raise ValueError("diagnostic training record original model differs")
  else:
    selection_sha = sha256(selection_file)
    selection = json.loads(selection_file.read_text())
    if selection.get("kind") != "residual":
      raise ValueError("Existing frozen tokens can test a selected residual only. A context-only selection needs newly encoded 10-second histories; no no-op pass is emitted.")
    if cache_manifest_sha != selection["cache_manifest_sha256"]:
      raise ValueError("selection cache manifest changed")
    weights = Path(selection["weights"])
    expected_weights_sha = selection["weights_sha256"]
  weights_sha = sha256(weights)
  if weights_sha != expected_weights_sha:
    raise ValueError("frozen weights do not match their explicit hash pin")
  output = args.output or args.experiment / ("DIAGNOSTIC_OLD_REGRESSION.json" if diagnostic else "OLD_REGRESSION.json")
  if output.exists():
    raise FileExistsError("fresh regression output required; never overwrite an evaluation")
  if not output.parent.is_dir():
    raise FileNotFoundError("output parent must already exist")

  os.environ.update(JAX_PLATFORMS="cpu", KATACR_CONTROL="none", KATACR_TAP_MODE="dry",
                    MPLCONFIGDIR="/private/tmp/katacr-old-regression-mpl")
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS", None)
  def offline(*a, **kw):
    raise OSError("old regression forbids network and phone connections")
  socket.socket.connect = offline
  socket.create_connection = offline
  socket.getaddrinfo = offline

  import numpy as np
  import jax
  import jax.numpy as jnp
  from flax import serialization
  from offline_bbd_runtime import load_shadow
  from cadence_action_adapter import initialize_adapter, forward_adapter, decode_heads
  from cadence_repair_metrics import paired_check

  shadow = load_shadow(output.parent)
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  runtime = shadow.PolicyRuntime(shadow.DEFAULT_CHECKPOINT_ROOT / shadow.DEFAULT_POLICY_RELATIVE, 3, 3.)
  base = runtime.train_state.params
  base_sha = hashlib.sha256(serialization.to_bytes(base)).hexdigest()
  if base_sha != selected_manifest["base_params_sha256"]:
    raise ValueError("selected original model differs")
  template = {"block": base["StARBlock_5"]["TransformerBlock_1"], "norm": base["LayerNorm_0"],
              "heads": {key: base[key] for key in ("Dense_3", "Dense_4", "Dense_5", "Dense_6")}}
  initial = initialize_adapter()
  candidate = serialization.from_bytes(initial, weights.read_bytes())
  if any(not np.all(np.isfinite(leaf)) for leaf in jax.tree_util.tree_leaves(candidate)):
    raise ValueError("selected residual contains nonfinite parameters")

  provenance = {str(selection_manifest_file): cache_manifest_sha,
                str(weights): weights_sha}
  if diagnostic:
    provenance[str(training_file)] = sha256(training_file)
  else:
    provenance[str(selection_file)] = selection_sha
  records, selected_tokens = [], []
  sources = []
  for cache_dir, cohort, episode in ((args.author_cache, "author", OLD_AUTHOR_GROUP),
                                      (args.bbd_cache, "bbd", OLD_BADR)):
    manifest_file, record_file = cache_dir / "manifest.json", cache_dir / "records.json"
    manifest = json.loads(manifest_file.read_text())
    rows = json.loads(record_file.read_text())
    if manifest["base_params_sha256"] != base_sha:
      raise ValueError("old cache original model differs")
    token_path = Path(manifest["tokens_file"])
    if sha256(token_path) != manifest["tokens_sha256"]:
      raise ValueError("old frozen tokens changed")
    chosen = [i for i, row in enumerate(rows) if row["cohort"] == cohort and
              row["split"] == "validation" and
              (episode in row["episode"] if cohort == "author" else episode == row["episode"])]
    if not chosen:
      raise ValueError("required old regression cohort is absent")
    token_array = np.load(token_path, allow_pickle=False)["tokens"]
    if token_array.shape != (len(rows), 150, 192) or not np.all(np.isfinite(token_array[chosen])):
      raise ValueError("old tokens shape or finiteness differs")
    provenance.update({str(manifest_file): sha256(manifest_file), str(record_file): sha256(record_file),
                       str(token_path): manifest["tokens_sha256"]})
    sources.append((cohort, manifest, [(i, rows[i]) for i in chosen]))
    selected_tokens.extend(token_array[chosen])

  author_source = sources[0][1]
  archive_sha = sha256(args.archive)
  if archive_sha != author_source["archive_sha256"] or archive_sha != selected_manifest["archive_sha256"]:
    raise ValueError("author source archive changed")
  provenance[str(args.archive)] = archive_sha
  author_metadata = {row["member"]: row for row in author_source["episodes"]
                     if row["cohort"] == "author" and row["split"] == "validation" and
                     OLD_AUTHOR_GROUP in row["member"]}
  author_replays = {}
  with tarfile.open(args.archive, "r:gz") as archive:
    for member_name in sorted({row["episode"] for _, row in sources[0][2]}):
      if OLD_AUTHOR_GROUP not in member_name or member_name not in author_metadata:
        raise ValueError("only the pinned old author recording may be opened")
      member = archive.getmember(member_name)
      if member.size > 64 * 1024 * 1024:
        raise ValueError("unexpected author replay size")
      blob = archive.extractfile(member).read()
      if hashlib.sha256(blob).hexdigest() != author_metadata[member_name]["sha256"]:
        raise ValueError("old author replay changed")
      author_replays[member_name] = np.load(io.BytesIO(lzma.decompress(blob)), allow_pickle=True).item()
  for cache_index, row in sources[0][2]:
    indices = _checked_indices(row)
    replay = author_replays[row["episode"]]
    plays = [i for i, action in enumerate(replay["action"]) if action["card_id"]]
    future = next(i for i in plays if i >= row["anchor"])
    action = replay["action"][future]
    target = [int(action["card_id"]) - 1, int(action["xy"][1]), int(action["xy"][0]),
              min(20, future - row["anchor"])]
    if target != row["target"]:
      raise ValueError("old author target does not match its source event")
    if any(p + 1 not in indices for p in plays if indices[0] <= p + 1 <= row["anchor"]):
      raise ValueError("old author history omitted a past action successor")
    normalized = _finish_record(row, [i / 5. for i in indices], replay["state"][row["anchor"]]["cards"],
                                clock="author_array_index_div5_not_video_PTS")
    normalized.update(target_verified=True, position_ok=bool(row["position_ok"]), source_cache_index=cache_index)
    records.append(normalized)

  compiled_summary = args.compiled_bbd / "summary.json"
  summary = json.loads(compiled_summary.read_text())
  item = next(item for item in summary["battles"] if item["battle_tag"] == OLD_BADR)
  bbd_path = Path(item["file"])
  if sha256(bbd_path) != item["sha256"]:
    raise ValueError("old Badr source changed")
  provenance.update({str(compiled_summary): sha256(compiled_summary), str(bbd_path): item["sha256"]})
  bbd = np.load(io.BytesIO(lzma.decompress(bbd_path.read_bytes())), allow_pickle=True).item()
  for cache_index, row in sources[1][2]:
    indices = _checked_indices(row)
    if any(not bbd["rows"][i]["valid"] or bbd["state"][i] is None for i in indices):
      raise ValueError("old Badr contains an unapproved observation")
    normalized = _finish_record(row, [float(bbd["rows"][i]["source_pts"]) for i in indices],
                                bbd["state"][row["anchor"]]["cards"], clock="actual_video_source_pts")
    proof = next((action for action in bbd["verified_actions"]
                  if abs(action["video_t"] - row["event_time"]) < 1e-6), None)
    verified = bool(row["target_verified"] and proof is not None)
    if row["target_verified"] and proof is None:
      raise ValueError("Badr target verification lacks its independent source proof")
    target = list(row["target"])
    if not verified:
      target[0] = -1
    position = bool(row["position_ok"] and verified and target[0] >= 0 and proof["spatial_verified"])
    if row["position_ok"] and not position:
      raise ValueError("Badr position mask lacks verified action/slot/spatial evidence")
    normalized.update(target=target, target_verified=verified, position_ok=position,
                      source_cache_index=cache_index)
    records.append(normalized)

  tokens = np.asarray(selected_tokens, np.float32)
  if len(tokens) != len(records):
    raise ValueError("record/token ordering mismatch")
  last = np.asarray([row["actual_steps"] - 1 for row in records], np.int32)
  time = np.asarray([row["time_features"] for row in records], np.float32)
  hands = np.asarray([row["hand_cards"] for row in records], np.int32)
  gate = np.asarray([row["non_native"] for row in records], np.bool_)
  @jax.jit
  def infer(params, x, lp, tf, cards, mask):
    outputs = forward_adapter(params, template, x, lp, tf, cards, mask, runtime.config)
    decoded = decode_heads(outputs, mask)
    return jnp.stack([decoded[key] for key in ("slot", "y", "x", "delay")], -1)
  def predict(params, mask):
    predictions = []
    for start in range(0, len(records), 32):
      stop = start + 32
      predictions.extend(np.asarray(jax.device_get(infer(params, tokens[start:stop], last[start:stop],
        time[start:stop], hands[start:stop], mask[start:stop]))).tolist())
    if any(any(value < 0 for value in row) for row in predictions):
      raise ValueError("regression model produced an invalid/nonfinite row")
    return predictions
  original_prediction = predict(initial, np.zeros_like(gate))
  if predict(initial, gate) != original_prediction:
    raise ValueError("zero-initialized cadence decode differs from original independent heads")
  candidate_prediction = predict(candidate, gate)
  grouped = {}
  for cohort in ("author", "bbd"):
    for mode in sorted({row["mode"] for row in records if row["cohort"] == cohort}):
      ix = [i for i, row in enumerate(records) if row["cohort"] == cohort and row["mode"] == mode]
      group = paired_check([records[i] for i in ix], [original_prediction[i] for i in ix],
                           [candidate_prediction[i] for i in ix])
      group.update(old_regression_only=True, mode=mode,
                   target_verified_n=sum(records[i]["target_verified"] for i in ix),
                   spatial_verified_n=sum(records[i]["position_ok"] for i in ix))
      grouped[f"{cohort}:{mode}"] = group
  failures = [f"{name}:{failure}" for name, group in grouped.items() for failure in group["failures"]]
  if ((not diagnostic and sha256(selection_file) != selection_sha) or sha256(weights) != weights_sha or
      sha256(selection_manifest_file) != cache_manifest_sha):
    raise ValueError("frozen choice changed during regression")
  if hashlib.sha256(serialization.to_bytes(base)).hexdigest() != base_sha:
    raise ValueError("original parameters changed")
  output_records = []
  for row, original, after in zip(records, original_prediction, candidate_prediction):
    output_records.append({key: value for key, value in row.items() if key != "time_features"} |
                          {"original_prediction": original, "candidate_prediction": after})
  report = {
    "schema": "katacr.old_cadence_regression/v1", "old_regression_only": True,
    "phone_used": False, "optimization_or_retuning": False, "new_holdout_read": False,
    "selection_sha256": selection_sha, "candidate_weights_sha256": weights_sha,
    "diagnostic_only": diagnostic, "eligible_for_deployment": False,
    "candidate_kind": "unselected_failed_trial_diagnostic" if diagnostic else "frozen_selected_residual",
    "original_parameters_sha256": base_sha, "original_weights_unchanged": True,
    "tested_history_policy": "existing old frozen histories only; no 10-second context re-encoding",
    "full_context_plus_adapter_candidate_certified": False,
    "baseline": "original_prediction recomputed from hash-checked frozen tokens and original block/heads",
    "cohorts": ["old author 000112 validation", "old BBD Badr validation"],
    "sources_sha256": provenance, "groups": grouped, "failures": failures,
    "non_regression_on_tested_histories": not failures, "records": output_records,
    "limitations": [
      "Old controls were previously inspected; these are not fresh blind-test results and cannot select or retune weights.",
      "This isolates the frozen selected residual on existing histories; changed 10-second sampling is not evaluated without new upstream tokens.",
      "Teacher-forced approved observations only; not interactive play, complete video coverage, win rate, or a tactical correctness oracle.",
      "BBD slot/position metrics require independently verified targets; unknown labels are masked and sparse spatial labels cannot establish modern-defense quality.",
      "Opposite-lane error means disagreement with the recorded demonstration, not necessarily a proven defensive mistake.",
      "Censored delay 20 means at least 20 source 5 Hz steps, not an exact four-second wait.",
    ],
  }
  with output.open("x") as stream:
    json.dump(report, stream, indent=2, allow_nan=False)
  print(json.dumps({"old_regression_only": True, "output": str(output),
                    "records": len(records), "groups": grouped, "failures": failures,
                    "diagnostic_only": diagnostic, "eligible_for_deployment": False,
                    "new_holdout_read": False, "full_context_policy_evaluated": False}), flush=True)


if __name__ == "__main__":
  main()
