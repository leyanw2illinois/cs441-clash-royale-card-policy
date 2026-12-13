"""Old-control regression of one frozen complete history/time policy.

Only old author 000112 and old Badr are evaluated.  A preferred-10s author
history whose indices change is re-encoded through the original FULL upstream
model; frozen tokens are never sliced to impersonate a shorter context.
No optimization, threshold fitting, phone I/O or sealed-test read occurs.
"""

import argparse
import copy
import hashlib
import io
import json
import lzma
import os
from pathlib import Path
import socket
import tarfile


HERE = Path(__file__).resolve().parent
OLD_AUTHOR = "20240512_000112"
OLD_BADR = "00YYY0RUC80J"
CONTEXTS = ("full50", "10s_preferred")
ENCODINGS = ("neutral", "real")


def sha(path):
  result = hashlib.sha256()
  with Path(path).open("rb") as stream:
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
      result.update(chunk)
  return result.hexdigest()


def _dataset_helpers():
  try:
    from history_time_dataset import timing_features, target_masks
    from phone_cadence_sampling import trim_to_seconds
  except ModuleNotFoundError as error:
    if error.name not in ("history_time_dataset", "phone_cadence_sampling"):
      raise
    from ios.history_time_dataset import timing_features, target_masks
    from ios.phone_cadence_sampling import trim_to_seconds
  return timing_features, target_masks, trim_to_seconds


def checked_indices(record):
  indices = list(record["indices"])
  if (not 4 <= len(indices) <= 50 or indices != sorted(set(indices)) or
      any(type(index) is not int or index < 0 for index in indices) or
      indices[-1] != record["anchor"] or len(indices) != record["actual_steps"]):
    raise ValueError("invalid actual history indices")
  return indices


def plan_author_history(record, replay, context_policy):
  """Pure real-state plan; target untouched, original p -> successor p+1."""
  if context_policy not in CONTEXTS:
    raise ValueError("unknown context policy")
  timing_features, target_masks, trim_to_seconds = _dataset_helpers()
  full = checked_indices(record)
  if OLD_AUTHOR not in record["episode"] or record["split"] != "validation":
    raise ValueError("only the old 000112 author control is allowed")
  plays = [i for i, action in enumerate(replay["action"]) if action["card_id"]]
  future = next(i for i in plays if i >= record["anchor"])
  action = replay["action"][future]
  expected = [int(action["card_id"]) - 1, int(action["xy"][1]), int(action["xy"][0]),
              min(20, future - record["anchor"])]
  if expected != list(record["target"]):
    raise ValueError("old author target differs from the pinned source action")
  if any(p + 1 not in full for p in plays if full[0] <= p + 1 <= record["anchor"]):
    raise ValueError("original history omitted a past-action successor")
  indices, fallback = full, None
  if context_policy == "10s_preferred":
    try:
      indices = trim_to_seconds(full, plays, 10.)
    except ValueError as error:
      if str(error) != "physical window contains too few distinct real observations":
        raise
      fallback = str(error)
  row = copy.deepcopy(record)
  row.update(indices=indices, actual_steps=len(indices), padding_steps=50 - len(indices),
             target_verified=True, context_cohort=context_policy,
             fallback_to_original_full_history=fallback is not None, trim_rejected=fallback is not None,
             fallback_reason=fallback, source_full_indices=full,
             reencoded_context_history=indices != full)
  row.update(timing_features([index / 5. for index in indices]))
  row.update(target_masks(row))
  row["non_native"] = any(gap > .21 for gap in row["delta_seconds"][1:]) and fallback is None
  row["clock"] = "author_array_index_div5_not_video_PTS"
  row["hand_cards"] = [int(card) for card in replay["state"][record["anchor"]]["cards"][1:]]
  states = [replay["state"][index] for index in indices]
  previous = [replay["action"][index - 1] if index else {"card_id": 0, "xy": None} for index in indices]
  return {"record": row, "indices": indices, "states": states, "previous_actions": previous,
          "game_timesteps": [state["time"] for state in states], "requires_encode": indices != full}


def score_old_groups(records, baseline, candidate):
  """Same non-regression checks, but no extra near-wait improvement required."""
  try:
    from cadence_repair_metrics import paired_check
  except ModuleNotFoundError as error:
    if error.name != "cadence_repair_metrics":
      raise
    from ios.cadence_repair_metrics import paired_check
  if len(records) != len(baseline) or len(records) != len(candidate):
    raise ValueError("unpaired old regression")
  groups, failures = {}, []
  keys = [(r["cohort"], r["episode"], r["anchor"], r["mode"]) for r in records]
  if len(keys) != len(set(keys)):
    raise ValueError("duplicate old regression source key")
  for cohort, mode in sorted({(r["cohort"], r["mode"]) for r in records}):
    ix = [i for i, r in enumerate(records) if r["cohort"] == cohort and r["mode"] == mode]
    rr = []
    for i in ix:
      row = dict(records[i], target=list(records[i]["target"]))
      if not row.get("slot_target_mask", row.get("target_verified", True)):
        row["target"][0] = -1
      row["position_ok"] = bool(row.get("position_target_mask", row.get("position_ok", False)))
      rr.append(row)
    old, new = [baseline[i] for i in ix], [candidate[i] for i in ix]
    result = paired_check(rr, old, new)
    if result["candidate"]["long_wait_n"] > result["baseline"]["long_wait_n"]:
      result["failures"].append("long_wait_n")
    native = [i for i in ix if not records[i]["non_native"]]
    result["native_or_disabled_n"] = len(native)
    if any(baseline[i] != candidate[i] for i in native):
      result["failures"].append("native_or_fallback_not_identical")
    result["long_wait_by_target"] = {}
    for bucket in ("near", "mid", "wait"):
      jj = [j for j, row in enumerate(rr) if ("near" if row["target"][3] <= 2 else
            "mid" if row["target"][3] < 10 else "wait") == bucket]
      result["long_wait_by_target"][bucket] = {"n": len(jj),
        "baseline": sum(old[j][3] >= 10 for j in jj), "candidate": sum(new[j][3] >= 10 for j in jj)}
    result.update(old_regression_only=True, improvement_required=False)
    name = f"{cohort}:{mode}"
    groups[name] = result
    failures.extend(f"{name}:{failure}" for failure in result["failures"])
  if not records:
    failures.append("empty_coverage")
  return {"groups": groups, "failures": failures, "passed": not failures,
          "old_regression_only": True, "improvement_required": False}


def choose_candidate(experiment, diagnostic_cell=None, diagnostic_weights_sha256=None):
  """No selection means no run unless an explicit diagnostic cell is given."""
  experiment = Path(experiment)
  selection_path = experiment / "SELECTION.json"
  if diagnostic_cell is None and not selection_path.is_file():
    return None
  protocol_path = experiment / "PROTOCOL.json"
  protocol = json.loads(protocol_path.read_text())
  if diagnostic_cell is not None:
    choices = {f"{context}__{encoding}": (context, encoding) for context in CONTEXTS for encoding in ENCODINGS}
    if diagnostic_cell not in choices:
      raise ValueError("unknown explicitly requested diagnostic cell")
    context, encoding = choices[diagnostic_cell]
    weights = Path(protocol["storage"]["weights"]) / f"{diagnostic_cell}_final.msgpack"
    observed_sha = sha(weights)
    if diagnostic_weights_sha256 is not None and observed_sha != diagnostic_weights_sha256:
      raise ValueError("diagnostic final weights differ from their explicit SHA pin")
    return {"context_policy": context, "time_encoding": encoding, "weights": str(weights),
            "weights_sha256": observed_sha, "diagnostic_only": True, "selection_sha256": None,
            "protocol_sha256": sha(protocol_path), "cell": diagnostic_cell}
  selection = json.loads(selection_path.read_text())
  if selection["context_policy"] not in CONTEXTS or selection["time_encoding"] not in ENCODINGS:
    raise ValueError("invalid selected history/time policy")
  if sha(selection["weights"]) != selection["weights_sha256"]:
    raise ValueError("frozen selection weights changed")
  return {**selection, "diagnostic_only": False, "selection_sha256": sha(selection_path),
          "protocol_sha256": sha(protocol_path)}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--experiment", type=Path, required=True)
  parser.add_argument("--author-cache", type=Path,
                      default=HERE / "test_out/temporal_block_author_cache_20261014")
  parser.add_argument("--archive", type=Path,
                      default=Path("/Users/leyanwang/tools/KataCR-full-transfer-20261010.tar.gz"))
  parser.add_argument("--diagnostic-cell", choices=[f"{c}__{t}" for c in CONTEXTS for t in ENCODINGS])
  parser.add_argument("--diagnostic-weights-sha256")
  parser.add_argument("--reencoded-token-dir", type=Path)
  parser.add_argument("--output", type=Path)
  args = parser.parse_args()
  if args.diagnostic_weights_sha256 is not None and args.diagnostic_cell is None:
    parser.error("a diagnostic hash pin requires --diagnostic-cell")
  choice = choose_candidate(args.experiment, args.diagnostic_cell, args.diagnostic_weights_sha256)
  if choice is None:
    print(json.dumps({"skipped": True, "reason": "no SELECTION.json or explicit diagnostic cell",
                      "phone_used": False, "sealed_test_read": False}), flush=True)
    return
  diagnostic = choice["diagnostic_only"]
  output = args.output or args.experiment / ("DIAGNOSTIC_OLD_REGRESSION.json" if diagnostic else "OLD_REGRESSION.json")
  if output.exists():
    raise FileExistsError("fresh old-control report required; do not overwrite")
  protocol = json.loads((args.experiment / "PROTOCOL.json").read_text())
  receipt = json.loads((args.experiment / "PRETRAIN_RECEIPT.json").read_text())
  for path, expected in receipt["hashes"].items():
    if sha(path) != expected:
      raise ValueError("sealed prepare source changed: " + path)
  context, encoding = choice["context_policy"], choice["time_encoding"]
  weights = Path(choice["weights"])
  manifest_path = args.experiment / "DATA_MANIFEST.json"
  data_manifest = json.loads(manifest_path.read_text())
  if data_manifest["base_sha256"] != protocol["sources"]["base_sha256"]:
    raise ValueError("prepared base model differs from protocol")

  os.environ.update(JAX_PLATFORMS="cpu", KATACR_CONTROL="none", KATACR_TAP_MODE="dry",
                    MPLCONFIGDIR="/private/tmp/katacr-history-time-old-mpl")
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS", None)
  def offline(*a, **kw):
    raise OSError("history/time old controls forbid phone and network access")
  socket.socket.connect = offline
  socket.create_connection = offline
  socket.getaddrinfo = offline
  import numpy as np
  import jax
  import jax.numpy as jnp
  import flax.linen as nn
  from flax import serialization
  from offline_bbd_runtime import load_shadow
  from extract_bbd_states import offline_filter_units
  from cadence_action_adapter import initialize_adapter, forward_adapter, decode_heads
  from history_time_dataset import build_encode_features
  shadow = load_shadow(output.parent)
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.policy.offline.dataset import build_feature
  from katacr.constants.label_list import idx2unit
  runtime = shadow.PolicyRuntime(shadow.DEFAULT_CHECKPOINT_ROOT / shadow.DEFAULT_POLICY_RELATIVE, 3, 3.)
  base = runtime.train_state.params
  base_sha = hashlib.sha256(serialization.to_bytes(base)).hexdigest()
  if base_sha != data_manifest["base_sha256"]:
    raise ValueError("original checkpoint differs")
  if choice.get("original_base_sha256", base_sha) != base_sha:
    raise ValueError("selected trial original checkpoint differs")
  initial = initialize_adapter()
  candidate = serialization.from_bytes(initial, weights.read_bytes())
  if any(not np.isfinite(leaf).all() for leaf in jax.tree_util.tree_leaves(candidate)):
    raise ValueError("nonfinite frozen residual")
  template = {"block": base["StARBlock_5"]["TransformerBlock_1"], "norm": base["LayerNorm_0"],
    "heads": {k: base[k] for k in ("Dense_3", "Dense_4", "Dense_5", "Dense_6")}}
  @jax.jit
  def infer(params, token, last, timing, hands, gate):
    decoded = decode_heads(forward_adapter(params, template, token, last, timing, hands, gate, runtime.config), gate)
    return jnp.stack([decoded[k] for k in ("slot", "y", "x", "delay")], -1)
  def predict(params, tokens, records, *, original_decode=False):
    predictions = []
    for start in range(0, len(records), 32):
      rr = records[start:start + 32]
      time = np.asarray([r["time_features"] for r in rr], np.float32)
      if encoding == "neutral":
        time[..., :2] = 0
      gate = np.asarray([r["non_native"] and not original_decode for r in rr], np.bool_)
      result = infer(params, np.asarray(tokens[start:start + 32], np.float32),
        np.asarray([r["actual_steps"] - 1 for r in rr], np.int32), time,
        np.asarray([r["hand_cards"] for r in rr], np.int32), gate)
      predictions.extend(np.asarray(jax.device_get(result)).tolist())
    if any(any(value < 0 for value in row) for row in predictions):
      raise ValueError("invalid/nonfinite regression inference")
    return predictions
  def encode(states, actions, rtgs, timesteps, last):
    captured = []
    def hook(next_fun, aa, kk, hook_context):
      if hook_context.method_name == "__call__" and hook_context.module.scope.path == ("StARBlock_5", "TransformerBlock_1"):
        captured.append(aa[0])
      return next_fun(*aa, **kk)
    with nn.intercept_methods(hook):
      heads = runtime.model.apply({"params": base}, states, actions, rtgs, timesteps, train=False)
    if len(captured) != 1:
      raise ValueError("ambiguous upstream token capture")
    return captured[0], tuple(head[:, last] for head in heads)
  encode_jit = jax.jit(encode)

  old_manifest_path, old_records_path = args.author_cache / "manifest.json", args.author_cache / "records.json"
  old_manifest = json.loads(old_manifest_path.read_text())
  old_records = json.loads(old_records_path.read_text())
  if old_manifest["base_params_sha256"] != base_sha or sha(args.archive) != old_manifest["archive_sha256"]:
    raise ValueError("old author source provenance differs")
  old_token_path = Path(old_manifest["tokens_file"])
  if sha(old_token_path) != old_manifest["tokens_sha256"]:
    raise ValueError("old author tokens changed")
  selected = [(i, r) for i, r in enumerate(old_records) if r["cohort"] == "author" and
              r["split"] == "validation" and OLD_AUTHOR in r["episode"]]
  if len(selected) != 120:
    raise ValueError("expected all 120 old author controls, no filtered hard rows")
  old_tokens = np.load(old_token_path, allow_pickle=False)["tokens"]
  if old_tokens.shape != (len(old_records), 150, 192):
    raise ValueError("old author token shape differs")
  source_members = {row["member"]: row for row in old_manifest["episodes"]
                    if row["cohort"] == "author" and row["split"] == "validation" and OLD_AUTHOR in row["member"]}
  replays = {}
  with tarfile.open(args.archive, "r:gz") as archive:
    for name in sorted({r["episode"] for _, r in selected}):
      member = archive.getmember(name)
      if member.size > 64 * 1024 * 1024:
        raise ValueError("unexpected old author replay size")
      blob = archive.extractfile(member).read()
      if hashlib.sha256(blob).hexdigest() != source_members[name]["sha256"]:
        raise ValueError("old author replay changed")
      replays[name] = np.load(io.BytesIO(lzma.decompress(blob)), allow_pickle=True).item()
  plans = [plan_author_history(r, replays[r["episode"]], context) for _, r in selected]
  full_records = [plan_author_history(r, replays[r["episode"]], "full50")["record"] for _, r in selected]
  baseline = predict(initial, [old_tokens[i] for i, _ in selected], full_records, original_decode=True)
  records, tokens, context_expected, encoded_indices, encoded_tokens = [], [], [], [], []
  for number, ((source_index, _), plan) in enumerate(zip(selected, plans)):
    row = plan["record"]
    row["baseline_prediction"] = baseline[number]
    if plan["requires_encode"]:
      features = build_encode_features(plan, build_feature,
        state_filter=lambda state: offline_filter_units(state, idx2unit=idx2unit)[0])
      n = len(features)
      inputs = ({k: runtime._pad([s[k] for s, a in features], 50) for k in runtime.state_keys},
        {k: runtime._pad([a[k] for s, a in features], 50) for k in runtime.action_keys},
        runtime._pad([np.float32(3)] * n, 50),
        runtime._pad([np.int32(min(int(t), runtime.config.max_timestep)) for t in plan["game_timesteps"]], 50))
      captured, heads = jax.device_get(encode_jit(*inputs, np.int32(n - 1)))
      token = captured[0]
      context_expected.append([int(np.argmax(head)) for head in heads])
      encoded_indices.append(number)
      encoded_tokens.append(token)
    else:
      token = old_tokens[source_index]
      context_expected.append(baseline[number])
    records.append(row)
    tokens.append(token)
    if (number + 1) % 24 == 0:
      print(json.dumps({"old_author_planned": number + 1, "genuinely_reencoded": len(encoded_indices)}), flush=True)

  prepared_token_path = Path(data_manifest["tokens_file"])
  if sha(prepared_token_path) != data_manifest["tokens_sha256"]:
    raise ValueError("prepared context tokens changed")
  context_record_path = args.experiment / f"{context}_records.json"
  context_rows = json.loads(context_record_path.read_text())
  badr = [(i, r) for i, r in enumerate(context_rows) if r["cohort"] == "bbd" and
          r["split"] == "validation" and r["episode"] == OLD_BADR]
  if len(badr) != 56:
    raise ValueError("expected all 56 old Badr controls")
  with np.load(prepared_token_path, allow_pickle=False) as stored:
    context_tokens = stored[context]
  if context_tokens.shape != (len(context_rows), 150, 192):
    raise ValueError("prepared context token shape differs")
  for index, row in badr:
    checked_indices(row)
    if row.get("requires_encode", False) or row.get("clock") != "actual_video_source_pts":
      raise ValueError("Badr context is not an actually materialized source-PTS history")
    records.append(row)
    tokens.append(context_tokens[index])
    baseline.append(row["baseline_prediction"])
    context_expected.append(row["original_prediction"])
  zero = predict(initial, tokens, records)
  if zero != context_expected:
    raise ValueError("zero residual differs from full-original-model context predictions")
  predictions = predict(candidate, tokens, records)
  report = score_old_groups(records, baseline, predictions)
  cache_receipt = None
  if encoded_indices:
    token_dir = args.reencoded_token_dir or Path(protocol["storage"]["raw_cache"]).parent / (
      ("diagnostic_old_" if diagnostic else "selected_old_") + context + "__" + encoding + "_" + choice["weights_sha256"][:12])
    if not str(token_dir.resolve()).startswith("/Users/leyanwang/tools/"):
      raise ValueError("new raw regression tokens must be stored under tools")
    token_dir.mkdir(parents=True, exist_ok=False)
    new_token_path = token_dir / "reencoded_author_contexts.npz"
    np.savez_compressed(new_token_path, tokens=np.asarray(encoded_tokens, np.float32),
                        regression_row_indices=np.asarray(encoded_indices, np.int32))
    cache_receipt = {"tokens_file": str(new_token_path), "tokens_sha256": sha(new_token_path),
                     "changed_author_histories": len(encoded_indices)}
  if sha(weights) != choice["weights_sha256"] or sha(args.experiment / "PROTOCOL.json") != choice["protocol_sha256"]:
    raise ValueError("frozen model/protocol changed during regression")
  if not diagnostic and sha(args.experiment / "SELECTION.json") != choice["selection_sha256"]:
    raise ValueError("frozen selection changed during regression")
  if hashlib.sha256(serialization.to_bytes(base)).hexdigest() != base_sha:
    raise ValueError("original model mutated")
  output_records = []
  for row, original, current, zero_current in zip(records, baseline, predictions, zero):
    output_records.append({key: value for key, value in row.items() if key != "time_features"} |
      {"baseline_prediction": original, "candidate_prediction": current, "context_original_prediction": zero_current})
  report.update(schema="katacr.complete_history_time_old_regression/v1", phone_used=False,
    sealed_test_read=False, optimization_or_retuning=False, diagnostic_only=diagnostic,
    eligible_for_deployment=False, selection_sha256=choice["selection_sha256"],
    weights_sha256=choice["weights_sha256"], context_policy=context, time_encoding=encoding,
    original_parameters_sha256=base_sha, original_weights_unchanged=True,
    source_hashes={str(old_manifest_path): sha(old_manifest_path), str(old_records_path): sha(old_records_path),
      str(old_token_path): old_manifest["tokens_sha256"], str(args.archive): old_manifest["archive_sha256"],
      str(manifest_path): sha(manifest_path), str(context_record_path): sha(context_record_path),
      str(prepared_token_path): data_manifest["tokens_sha256"],
      str(args.experiment / "PRETRAIN_RECEIPT.json"): sha(args.experiment / "PRETRAIN_RECEIPT.json")},
    true_author_context_reencodings=len(encoded_indices), reencoded_cache=cache_receipt,
    fallback_n=sum(bool(r.get("fallback_to_original_full_history", False)) for r in records),
    zero_context_parity=True, full_context_policy_evaluated=True, records=output_records,
    limitations=["Previously inspected controls only, not a new blind test or a reason to retune/reselect.",
      "Teacher-forced approved frames, not complete closed-loop play or a measured win rate.",
      "Sparse BBD spatial labels and demonstration lane mismatches do not prove modern defensive competence.",
      "Neutral removes added delta/age only; validity and original backbone game-timestep information remain."])
  with output.open("x") as stream:
    json.dump(report, stream, indent=2, allow_nan=False)
  print(json.dumps({"output": str(output), "old_regression_only": True, "passed": report["passed"],
    "failures": report["failures"], "diagnostic_only": diagnostic, "eligible_for_deployment": False,
    "true_author_context_reencodings": len(encoded_indices), "sealed_test_read": False}), flush=True)


if __name__ == "__main__":
  main()
