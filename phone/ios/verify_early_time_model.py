"""Saved early-time artifacts vs independent complete raw-model forwards.

No optimization, test quality, phone access, threshold edits or selection
mutation.  Actual raw full/recent states rerun CNN/local/global computation.
Auxiliary arena hidden is compared independently of the zero-output delay head,
so zero initialization cannot conceal incorrect early injection or re-ranking.
"""

import argparse
import hashlib
import json
import os
import socket
from pathlib import Path


ARMS = ("early_time", "early_time_split_memory")
HEADS = ("slot", "y", "x", "delay")
EVENT_KEYS = ("card_ids", "xy", "xy_verified", "source_times", "confirmation_times", "verified")


def sha(path):
  result = hashlib.sha256()
  with Path(path).open("rb") as stream:
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
      result.update(chunk)
  return result.hexdigest()


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--experiment", type=Path, required=True)
  p.add_argument("--manifest", type=Path)
  args = p.parse_args()
  out = args.experiment
  destination = out / "INTEGRATION.json"
  if destination.exists():
    raise FileExistsError("preserve previous integration receipt")
  # Training writes its summary only after both fixed endpoints are saved.
  if not (out / "TRAINING.json").is_file():
    raise ValueError("wait until both fixed training arms have completed")
  training = json.loads((out / "TRAINING.json").read_text())
  if training.get("both_arms_completed") is not True:
    raise ValueError("TRAINING receipt does not confirm both registered arms completed")
  protocol = json.loads((out / "PROTOCOL.json").read_text())
  weights_root = Path(protocol["storage"]["weights"])
  final_paths = {arm: weights_root / (arm + "_final.msgpack") for arm in ARMS}
  if any(not path.is_file() for path in final_paths.values()):
    raise ValueError("both fixed final weight files are required")
  receipt_path = out / "PRETRAIN_RECEIPT.json"
  receipt = json.loads(receipt_path.read_text())
  for path, expected in receipt["hashes"].items():
    if sha(path) != expected:
      raise ValueError("sealed implementation/input changed: " + path)
  manifest_path = args.manifest or Path(protocol["storage"]["cache_manifest"])
  amendment_path = out / "CAUSAL_EVENT_AMENDMENT.json"
  amendment = json.loads(amendment_path.read_text())
  if amendment.get("registered_before_optimization_or_candidate_quality") is not True:
    raise ValueError("causal event override was not registered before candidate quality")
  event_manifest_path = Path(amendment["override_manifest"])
  sealed_hashes = {Path(path).resolve(): digest for path, digest in receipt["hashes"].items()}
  for path in (manifest_path, amendment_path, event_manifest_path):
    if path.resolve() not in sealed_hashes or sha(path) != sealed_hashes[path.resolve()]:
      raise ValueError("required frame/causal/amendment artifact is not hash-bound to training")
  selection_path = out / "SELECTION.json"
  selection_sha = sha(selection_path) if selection_path.exists() else None
  selection = json.loads(selection_path.read_text()) if selection_sha else None
  os.environ.update(JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1", KATACR_CONTROL="none", KATACR_TAP_MODE="dry",
                    MPLCONFIGDIR="/private/tmp/katacr-early-full-integration-mpl")
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS", None)
  def offline(*a, **kw):
    raise OSError("raw-model integration forbids phone/network access")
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
  from early_time_cache_data import (load_cached_experiment, assemble_cached_window,
                                     load_window_source, position_embedding_key)
  from early_time_multiscale import (initialize_early_time, forward_early_time,
    decode_early_time, _timing, _old_event_memory, CLOCK_EPS)
  from early_time_causal_events import load_causal_override

  data = load_cached_experiment(manifest_path, materialize=False)
  manifest = data["manifest"]
  if manifest["stage"] != "full":
    raise ValueError("saved-artifact verification requires the approved full frame bank")
  causal = load_causal_override(event_manifest_path, manifest_path)
  causal_events = {key: np.asarray(causal["events"][key]) for key in EVENT_KEYS}
  event_file = Path(causal["manifest"]["events_file"])
  if event_file.resolve() not in sealed_hashes or sha(event_file) != sealed_hashes[event_file.resolve()]:
    raise ValueError("causal event tensors are not the exact training-sidecar artifact")
  if any(value.shape[0] != len(data["records"]) for value in causal_events.values()):
    raise ValueError("causal sidecar rows do not match the frame bank")
  shadow = load_shadow(out)
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.policy.offline.dataset import build_feature
  from katacr.constants.label_list import idx2unit
  runtime = shadow.PolicyRuntime(shadow.DEFAULT_CHECKPOINT_ROOT / shadow.DEFAULT_POLICY_RELATIVE, 3, 3.)
  base = runtime.train_state.params
  base_sha = hashlib.sha256(serialization.to_bytes(base)).hexdigest()
  if base_sha != manifest["base_sha256"] or base_sha != protocol["base_sha256"]:
    raise ValueError("original model changed")
  position = base
  for key in position_embedding_key(base):
    position = position[key]
  np.testing.assert_array_equal(position, data["position_embedding"])
  template = {"blocks": tuple(base[f"StARBlock_{i}"]["TransformerBlock_1"] for i in range(6)),
    "norm": base["LayerNorm_0"], "heads": {key: base[key] for key in ("Dense_3", "Dense_4", "Dense_5", "Dense_6")},
    "position_embedding": position}

  def window(index):
    row = data["records"][index]
    result = assemble_cached_window(row, data["shards"][row["bank_key"]], data["shared"], data["shard_metadata"][row["bank_key"]])
    # Superseded shard events are never used for model inputs, structural case
    # selection, availability masks, counts or the raw-forward memory branch.
    result["events"] = {key: value[index] for key, value in causal_events.items()}
    return result
  selected = {}
  def append(index, role):
    if role not in selected.setdefault(index, []):
      selected[index].append(role)
  dev = [(i, r) for i, r in enumerate(data["records"]) if r["split"] == "validation"]
  for mode in ("dense", "phone_irregular", "phone_confirmation_gap"):
    matches = [i for i, r in dev if r["cohort"] == "author" and r["mode"] == mode]
    if not matches:
      raise ValueError("missing real author development view: " + mode)
    append(matches[0], "author_development_" + mode)
  bbd = [i for i, r in dev if r["cohort"] == "bbd" and r["episode"] == "00YYY0RUC80J"]
  if not bbd:
    raise ValueError("missing old Badr numeric control")
  append(bbd[0], "old_Badr_control")
  # Select structural coverage by clocks/evidence masks ONLY, never by a target
  # or candidate prediction.  A train-only structural case is numerical QA.
  old_event_covered, short_fallback_covered = False, False
  for index, row in dev + [(i, r) for i, r in enumerate(data["records"]) if r["split"] == "train"]:
    w = window(index)
    n = w["actual_steps"]
    current = w["source_times"][n - 1]
    e = w["events"]
    old = e["verified"] & (e["source_times"] < current - 10. - CLOCK_EPS) & (e["confirmation_times"] <= current + CLOCK_EPS)
    if np.any(old) and not old_event_covered:
      append(index, "old_confirmed_event_case")
      old_event_covered = True
    recent_n = int(np.sum(w["source_times"][:n] >= current - 10. - CLOCK_EPS))
    if recent_n < 4 and not short_fallback_covered:
      append(index, "short_recent_clean_fallback")
      short_fallback_covered = True
    if old_event_covered and short_fallback_covered:
      break

  source_cache, cases = {}, []
  def inputs_for(raw):
    features = [build_feature(offline_filter_units(state, idx2unit=idx2unit)[0], previous)
                for state, previous in zip(raw["states"], raw["previous_actions"])]
    n = len(features)
    return ({key: runtime._pad([state[key] for state, action in features], 50) for key in runtime.state_keys},
      {key: runtime._pad([action[key] for state, action in features], 50) for key in runtime.action_keys},
      runtime._pad([np.float32(3)] * n, 50),
      runtime._pad([np.int32(min(int(t), runtime.config.max_timestep)) for t in raw["game_timesteps"]], 50))
  for index, roles in selected.items():
    record, w = data["records"][index], window(index)
    full = load_window_source(record, manifest, source_cache=source_cache)
    recent = load_window_source(record, manifest, recent=True, source_cache=source_cache)
    if full["indices"] != record["indices"]:
      raise ValueError("raw source full indices differ from frame-bank row")
    cases.append({"index": index, "roles": roles, "record": record, "window": w,
                  "full": full, "recent": recent, "full_inputs": inputs_for(full), "recent_inputs": inputs_for(recent)})

  @jax.jit
  def raw_auxiliary(states, actions, rtgs, timesteps, timing, time_projection, last):
    found_first, found_norm = [], []
    delta = jnp.repeat(timing.astype(time_projection.dtype) @ time_projection, 3, axis=1)
    def hook(next_fun, aa, kk, context):
      path = context.module.scope.path
      if context.method_name == "__call__" and path == ("StARBlock_0", "TransformerBlock_1"):
        found_first.append(True)
        aa = (aa[0] + delta, *aa[1:])
      result = next_fun(*aa, **kk)
      if context.method_name == "__call__" and path == ("LayerNorm_0",):
        found_norm.append(result)
      return result
    with nn.intercept_methods(hook):
      runtime.model.apply({"params": base}, states, actions, rtgs, timesteps, train=False)
    if len(found_first) != 1 or len(found_norm) != 1:
      raise ValueError("actual first-global injection/final-norm capture missing or ambiguous")
    hidden = found_norm[0].reshape(-1, 50, 2, 192)
    return hidden[jnp.arange(hidden.shape[0]), last, 1]

  def original_clean(inputs, last):
    heads = jax.device_get(runtime._forward(base, *inputs))
    return {key: np.asarray(head)[0:1, last] for key, head in zip(HEADS, heads)}
  compiled_replay = {arm: jax.jit(lambda params, initial, local, last, times, events, gate, arm=arm:
      forward_early_time(params, template, initial, local, last, times, events, data["padding"], gate, runtime.config, arm=arm))
      for arm in ARMS}
  artifacts = [(arm, "final_step300", final_paths[arm]) for arm in ARMS]
  if selection is not None and int(selection["step"]) != 300:
    artifacts.append((selection["arm"], "selected_checkpoint", Path(selection["weights"])))
  reports, all_passed = [], True
  for arm, artifact_role, path in artifacts:
    weight_sha = sha(path)
    if artifact_role == "selected_checkpoint" and weight_sha != selection["weights_sha256"]:
      raise ValueError("selected saved checkpoint changed")
    params = serialization.from_bytes(initialize_early_time(arm=arm), path.read_bytes())
    checks = []
    for case in cases:
      row, w = case["record"], case["window"]
      n = w["actual_steps"]
      events = {key: np.asarray(value)[None] for key, value in w["events"].items()}
      output = jax.device_get(compiled_replay[arm](params, w["initial_global_posfree"][None],
        w["local_projections"][None], np.array([n - 1], np.int32), w["source_times"][None], events,
        np.array([w["non_native"]], np.bool_)))
      clean = original_clean(case["full_inputs"], n - 1)
      auxiliary = case["full"] if arm == "early_time" else case["recent"]
      aux_inputs = case["full_inputs"] if arm == "early_time" else case["recent_inputs"]
      aux_n = len(auxiliary["indices"])
      if arm == "early_time_split_memory":
        actual_relative = np.asarray(output["recent_indices"])[0, :aux_n].tolist()
        if [row["indices"][i] for i in actual_relative] != auxiliary["indices"]:
          raise ValueError("raw and bank recent membership/ranking differ; do not relax parity")
      aux_times = np.zeros((1, 50), np.asarray(w["source_times"]).dtype)
      aux_times[0, :aux_n] = auxiliary["source_times"]
      timing = _timing(jnp.asarray(aux_times), jnp.array([aux_n - 1], jnp.int32))[0]
      raw_arena = raw_auxiliary(*aux_inputs, timing, params["time_projection"], jnp.array([aux_n - 1], jnp.int32))
      current = jnp.asarray([case["full"]["source_times"][-1]])
      if arm == "early_time_split_memory":
        memory, attention, old_mask, event_valid = _old_event_memory(params, raw_arena, current, events)
        if not bool(np.asarray(event_valid).all()):
          raise ValueError("invalid amended causal events in independent raw memory branch")
      else:
        memory = jnp.zeros_like(raw_arena)
        attention = jnp.zeros((1, 0))
      requested = bool(w["non_native"])
      actual_gaps = np.diff(np.asarray(case["full"]["source_times"], np.float64))
      enabled = requested and bool(np.any(actual_gaps > .21)) and len(case["recent"]["indices"]) >= 4
      residual = (raw_arena + memory) @ params["delay_projection"] if enabled else jnp.zeros((1, 21), jnp.float32)
      raw_result = {key: value for key, value in clean.items()}
      raw_result["delay"] = clean["delay"] + np.asarray(residual)
      errors = {key: float(np.max(np.abs(np.asarray(output[key]) - np.asarray(raw_result[key])))) for key in HEADS}
      auxiliary_error = float(np.max(np.abs(np.asarray(output["auxiliary_arena_hidden"]) - np.asarray(raw_arena))))
      cached_clean_error = max(float(np.max(np.abs(data["clean_outputs"][key][case["index"]:case["index"]+1] - clean[key]))) for key in HEADS)
      decoded = decode_early_time(output)
      raw_decoded = decode_early_time(raw_result)
      decoded_equal = all(np.array_equal(decoded[key], raw_decoded[key]) for key in HEADS)
      action_clean = all(np.array_equal(np.argmax(output[key], -1), np.argmax(clean[key], -1)) for key in ("slot", "y", "x"))
      fallback_equal = enabled or np.array_equal(decoded["delay"], np.argmax(clean["delay"], -1))
      finite = all(np.isfinite(np.asarray(value)).all() for value in raw_result.values())
      passed = bool(finite and max(errors.values()) <= 2e-4 and auxiliary_error <= 2e-4 and
                    cached_clean_error <= 2e-4 and decoded_equal and action_clean and fallback_equal)
      all_passed &= passed
      checks.append({"row_index": case["index"], "roles": case["roles"], "cohort": row["cohort"],
        "source_split": row["split"], "episode": row["episode"], "anchor": row["anchor"], "mode": row["mode"],
        "full_indices": case["full"]["indices"], "auxiliary_indices": auxiliary["indices"],
        "source_sha256": case["full"]["source_sha256"], "actual_steps": n, "auxiliary_steps": aux_n,
        "recent_steps": len(case["recent"]["indices"]), "native": not bool(np.any(actual_gaps > .21)),
        "residual_enabled": enabled, "fallback_to_clean": len(case["recent"]["indices"]) < 4,
        "old_event_count": int(np.asarray(output["old_event_count"])[0]),
        "event_source": "hash_bound_causal_override_not_legacy_shard_events",
        "raw_first_global_injection_verified": True, "raw_final_norm_arena_capture_verified": True,
        "auxiliary_hidden_checked_independently_of_delay_head": True,
        "memory_formula_shared_pure_helper": arm == "early_time_split_memory",
        "logit_errors": errors, "auxiliary_arena_max_abs_error": auxiliary_error,
        "cached_original_clean_max_abs_error": cached_clean_error,
        "decoded_equal": decoded_equal, "clean_card_and_xy_decoded_unchanged": action_clean,
        "native_or_short_delay_unchanged": bool(fallback_equal), "passed": passed})
    reports.append({"arm": arm, "artifact_role": artifact_role, "weights": str(path), "weights_sha256": weight_sha,
      "time_projection_l2": float(np.linalg.norm(params["time_projection"])),
      "delay_projection_l2": float(np.linalg.norm(params["delay_projection"])), "checks": checks,
      "passed": all(check["passed"] for check in checks)})
  if selection is not None and int(selection["step"]) == 300:
    if sha(selection["weights"]) != selection["weights_sha256"] or sha(final_paths[selection["arm"]]) != selection["weights_sha256"]:
      raise ValueError("selected step300 differs from tested final artifact")
  if hashlib.sha256(serialization.to_bytes(base)).hexdigest() != base_sha:
    raise ValueError("original base parameters changed")
  if (sha(selection_path) if selection_path.exists() else None) != selection_sha:
    raise ValueError("selection receipt changed")
  result = {"purpose": "saved_model_numerical_integration_not_quality_selection_or_deployment",
    "phone_used": False, "training_performed": False, "test_quality_evaluated": False,
    "diagnostic_only": selection is None, "selection_modified": False, "selection_file_sha256": selection_sha,
    "cache_manifest_sha256": sha(manifest_path), "pretrain_receipt_sha256": sha(receipt_path),
    "causal_event_manifest": str(event_manifest_path), "causal_event_manifest_sha256": sha(event_manifest_path),
    "causal_event_tensors_sha256": sha(event_file),
    "causal_event_report_sha256": causal["manifest"].get("report_sha256"),
    "causal_event_amendment_sha256": sha(amendment_path),
    "legacy_shard_events_used_for_memory": False,
    "structural_coverage": {"confirmed_old_event_available_in_allowed_cache": old_event_covered,
                            "short_recent_fallback_available_in_allowed_cache": short_fallback_covered},
    "base_sha256": base_sha, "base_unchanged": True, "script_sha256": sha(__file__),
    "tolerance": 2e-4, "cases_chosen_only_by_input_structure_not_prediction_quality": True,
    "artifacts": reports, "passed": bool(all_passed)}
  with destination.open("x") as stream:
    json.dump(result, stream, indent=2, allow_nan=False)
  print(json.dumps({"output": str(destination), "passed": bool(all_passed), "artifact_count": len(reports),
                    "cases_per_artifact": len(cases), "diagnostic_only": selection is None}), flush=True)
  if not all_passed:
    raise SystemExit(1)


if __name__ == "__main__":
  main()
