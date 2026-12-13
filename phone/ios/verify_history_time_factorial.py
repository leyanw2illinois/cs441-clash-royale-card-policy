"""Full-model/frozen-token integration checks for four saved offline cells.

No phone/network access, optimization, test-quality evaluation or selection
mutation.  Run only after all four fixed training cells have finished.  Every
cell uses real author development histories; full50 also receives a genuinely
re-encoded real prefix16 (last index15), never a slice of old contextual tokens.
"""

import argparse
import hashlib
import io
import json
import lzma
import os
import socket
import tarfile
from pathlib import Path


CONTEXTS = ("full50", "10s_preferred")
ENCODINGS = ("neutral", "real")
MODES = ("dense", "phone_irregular", "phone_confirmation_gap")


def sha(path):
  h = hashlib.sha256()
  with Path(path).open("rb") as stream:
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
      h.update(chunk)
  return h.hexdigest()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--experiment", type=Path, required=True)
  parser.add_argument("--author-cache", type=Path, default=Path(__file__).resolve().parent /
                      "test_out/phone_cadence_repair_20261015/cache_v2")
  parser.add_argument("--weights-root", type=Path)
  args = parser.parse_args()
  out = args.experiment
  destination = out / "INTEGRATION.json"
  if destination.exists():
    raise FileExistsError("integration receipt already exists; do not overwrite")
  training = json.loads((out / "TRAINING.json").read_text())
  if training.get("all_four_cells_completed") is not True:
    raise ValueError("wait for all four cells; never verify partial running training")
  protocol = json.loads((out / "PROTOCOL.json").read_text())
  receipt = json.loads((out / "PRETRAIN_RECEIPT.json").read_text())
  for path, expected in receipt["hashes"].items():
    if sha(path) != expected:
      raise ValueError("sealed source changed: " + path)
  manifest = json.loads((out / "DATA_MANIFEST.json").read_text())
  source_manifest = json.loads((args.author_cache / "manifest.json").read_text())
  if source_manifest["base_params_sha256"] != manifest["base_sha256"]:
    raise ValueError("old author and new combined caches have different base weights")
  if source_manifest["tokens_sha256"] != protocol["sources"]["author_tokens_sha256"]:
    raise ValueError("source author cache differs from protocol")
  for path in (args.author_cache / "manifest.json", args.author_cache / "records.json"):
    expected = manifest["source_hashes"].get(str(path))
    if expected is None:
      # prepare may record a relative or absolute path; resolve identities,
      # never guess a same-named manifest from another cache.
      candidates = [value for key, value in manifest["source_hashes"].items()
                    if Path(key).resolve() == path.resolve()]
      if len(candidates) != 1:
        raise ValueError("author source path missing/ambiguous in data manifest")
      expected = candidates[0]
    if sha(path) != expected:
      raise ValueError("author source manifest/records changed")
  source_rows = json.loads((args.author_cache / "records.json").read_text())
  development_source = {i: r for i, r in enumerate(source_rows)
                        if r["cohort"] == "author" and r["split"] == "validation"}
  del source_rows
  token_path = Path(manifest["tokens_file"])
  if sha(token_path) != manifest["tokens_sha256"]:
    raise ValueError("combined tokens changed")
  source_token_path = Path(source_manifest["tokens_file"])
  if sha(source_token_path) != source_manifest["tokens_sha256"]:
    raise ValueError("old author tokens changed")
  selection_path = out / "SELECTION.json"
  selection_sha = sha(selection_path) if selection_path.exists() else None
  selection = json.loads(selection_path.read_text()) if selection_sha else None
  weights_root = args.weights_root or Path(protocol["storage"]["weights"])

  os.environ.update(JAX_PLATFORMS="cpu", KATACR_CONTROL="none", KATACR_TAP_MODE="dry",
                    MPLCONFIGDIR="/private/tmp/katacr-history-time-integration-mpl")
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS", None)
  def offline(*a, **kw):
    raise OSError("integration verification forbids phone/network access")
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
  from history_time_runtime import HistoryTimeRuntime
  from history_time_dataset import timing_features

  # Source rows are filtered to development BEFORE examining any prediction or
  # target.  No test-quality field is inspected anywhere in this script.
  samples = {}
  context_rows = {}
  with np.load(token_path, allow_pickle=False) as combined, np.load(source_token_path, allow_pickle=False) as old:
    for context in CONTEXTS:
      rows = json.loads((out / (context + "_records.json")).read_text())
      candidates = [(i, r) for i, r in enumerate(rows)
                    if r["cohort"] == "author" and r["split"] == "validation"]
      context_rows[context] = []
      for mode in MODES:
        chosen = [(i, r) for i, r in candidates if r["mode"] == mode and
                  (mode == "dense" or context == "full50" or
                   (4 <= r["actual_steps"] < 50 and not r.get("fallback_to_original_full_history", False)))]
        if not chosen:
          raise ValueError("missing real development integration view: " + context + ":" + mode)
        row_number, row = chosen[0]
        old_index = int(row["source_cache_index"])
        if old_index not in development_source:
          raise ValueError("source integration row is not author development")
        source = development_source[old_index]
        expected_source_mode = mode if context == "full50" or mode == "dense" else mode + "_10s"
        if (source["mode"] != expected_source_mode or source["episode"] != row["episode"] or
            source["anchor"] != row["anchor"] or source["indices"] != row["indices"] or
            source["actual_steps"] != row["actual_steps"]):
          raise ValueError("new context row does not correspond to exact old author view")
        tokens = np.asarray(combined[context][row_number]).copy()
        if not np.array_equal(tokens, old["tokens"][old_index]):
          raise ValueError("author frozen tokens differ from exact source context")
        sample = {"record": row, "tokens": tokens, "supplemental": False,
                  "combined_cache_row": row_number, "source_cache_row": old_index}
        context_rows[context].append(sample)
        samples[row["episode"]] = None
  replay_sources = {m["member"]: m for m in source_manifest["episodes"]
                    if m.get("split") == "validation" and m.get("cohort") == "author"}
  archive_path = Path("/Users/leyanwang/tools/KataCR-full-transfer-20261010.tar.gz")
  with tarfile.open(archive_path, "r:gz") as archive:
    for episode in samples:
      if episode not in replay_sources:
        raise ValueError("development replay provenance missing")
      member = archive.getmember(episode)
      if not member.isfile() or member.size > 64 * 1024 * 1024:
        raise ValueError("unexpected replay archive member")
      blob = archive.extractfile(member).read()
      if hashlib.sha256(blob).hexdigest() != replay_sources[episode]["sha256"]:
        raise ValueError("actual development replay blob changed")
      samples[episode] = np.load(io.BytesIO(lzma.decompress(blob)), allow_pickle=True).item()
  shadow = load_shadow(out)
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.policy.offline.dataset import build_feature
  from katacr.constants.label_list import idx2unit
  runtime = shadow.PolicyRuntime(shadow.DEFAULT_CHECKPOINT_ROOT / shadow.DEFAULT_POLICY_RELATIVE, 3, 3.)
  base = runtime.train_state.params
  base_sha = hashlib.sha256(serialization.to_bytes(base)).hexdigest()
  if base_sha != manifest["base_sha256"] or base_sha != protocol["sources"]["base_sha256"]:
    raise ValueError("original base checkpoint mismatch")
  template = {"block": base["StARBlock_5"]["TransformerBlock_1"], "norm": base["LayerNorm_0"],
              "heads": {key: base[key] for key in ("Dense_3", "Dense_4", "Dense_5", "Dense_6")}}
  def real_inputs(record):
    episode = samples[record["episode"]]
    indices = record["indices"]
    if (indices != sorted(set(indices)) or not 4 <= len(indices) <= 50 or
        indices[-1] != record["anchor"]):
      raise ValueError("integration history is not a real causal prefix")
    features = []
    for index in indices:
      state = offline_filter_units(episode["state"][index], idx2unit=idx2unit)[0]
      previous = episode["action"][index - 1] if index > 0 else {"card_id": 0, "xy": None}
      features.append(build_feature(state, previous))
    n = len(indices)
    return ({k: runtime._pad([state[k] for state, action in features], 50) for k in runtime.state_keys},
            {k: runtime._pad([action[k] for state, action in features], 50) for k in runtime.action_keys},
            runtime._pad([np.float32(3)] * n, 50),
            runtime._pad([np.int32(min(int(episode["state"][i]["time"]), runtime.config.max_timestep)) for i in indices], 50))

  @jax.jit
  def encode_actual(states, actions, rtgs, timesteps):
    captured = []
    def hook(next_fun, aa, kk, context):
      if context.method_name == "__call__" and context.module.scope.path == ("StARBlock_5", "TransformerBlock_1"):
        captured.append(aa[0])
      return next_fun(*aa, **kk)
    with nn.intercept_methods(hook):
      runtime.model.apply({"params": base}, states, actions, rtgs, timesteps, train=False)
    if len(captured) != 1:
      raise ValueError("supplemental real-prefix upstream capture missing/ambiguous")
    return captured[0]

  # Existing full-context rows are all50.  A real suffix16 needs NEW upstream
  # encoding; slicing full contextual tokens would retain removed history.
  source = next(s for s in context_rows["full50"] if s["record"]["mode"] == "phone_irregular")
  supplemental_record = dict(source["record"])
  real_indices = list(source["record"]["indices"][-16:])
  supplemental_record.update(indices=real_indices, actual_steps=16, padding_steps=34,
                             mode="phone_irregular_supplemental_prefix16")
  supplemental_record.update(timing_features([i / 5. for i in real_indices]))
  supplemental_record["non_native"] = any(d > .21 for d in supplemental_record["delta_seconds"][1:])
  supplemental_record["fallback_to_original_full_history"] = False
  supplemental_inputs = real_inputs(supplemental_record)
  supplemental_tokens = np.asarray(jax.device_get(encode_actual(*supplemental_inputs)))[0]
  context_rows["full50"].append({"record": supplemental_record, "tokens": supplemental_tokens,
      "supplemental": True, "combined_cache_row": None, "source_cache_row": source["source_cache_row"]})
  initial = initialize_adapter()
  @jax.jit
  def frozen_forward(params, token, last, timing, hand, mask):
    return forward_adapter(params, template, token, last, timing, hand, mask, runtime.config)

  cell_reports = {}
  all_passed = True
  selected_weights_checked = False
  for context in CONTEXTS:
    for encoding in ENCODINGS:
      cell = context + "__" + encoding
      final_path = weights_root / (cell + "_final.msgpack")
      artifacts = [("final_step600", final_path)]
      selected_this_cell = selection is not None and selection["context_policy"] == context and selection["time_encoding"] == encoding
      if selected_this_cell and int(selection["step"]) != 600:
        artifacts.append(("selected_checkpoint", Path(selection["weights"])))
      cell_reports[cell] = {}
      for role, weight_path in artifacts:
        weight_sha = sha(weight_path)
        if role == "selected_checkpoint" and weight_sha != selection["weights_sha256"]:
          raise ValueError("selected checkpoint SHA differs")
        params = serialization.from_bytes(initial, weight_path.read_bytes())
        wrapper = HistoryTimeRuntime(runtime, params, context_policy=context, time_encoding=encoding)
        checks = []
        for sample in context_rows[context]:
          row = sample["record"]
          inputs = supplemental_inputs if sample["supplemental"] else real_inputs(row)
          n = len(row["indices"])
          real_tf = np.asarray(row["time_features"], np.float32)[None]
          expected_tf = real_tf.copy()
          if encoding == "neutral":
            expected_tf[..., :2] = 0
          np.testing.assert_array_equal(expected_tf[..., 2], real_tf[..., 2])
          hands = np.asarray(inputs[0]["cards"][:, n - 1, 1:], np.int32)
          if not np.array_equal(hands[0], np.asarray(row["hand_cards"])):
            raise ValueError("current actual hand differs from frozen-cache hand")
          gate = np.asarray([row["non_native"]], np.bool_)
          actual = wrapper.predict_inputs(*inputs, last_position=n - 1, time_features=real_tf,
              hand_cards=hands, non_native=gate,
              enable_residual=not row.get("fallback_to_original_full_history", False))
          expected = jax.device_get(frozen_forward(params, sample["tokens"][None], np.asarray([n - 1], np.int32),
                                                   expected_tf, hands, gate))
          decoded = jax.device_get(decode_heads(expected, gate))
          errors = {key: float(np.max(np.abs(np.asarray(actual["outputs"][key]) - np.asarray(value))))
                    for key, value in expected.items()}
          finite = all(np.isfinite(np.asarray(value)).all() for value in expected.values())
          decoded_equal = all(np.array_equal(np.asarray(actual["decoded"][key]), np.asarray(value))
                              for key, value in decoded.items())
          passed = bool(finite and max(errors.values()) <= 2e-4 and decoded_equal)
          all_passed = all_passed and passed
          checks.append({"mode": row["mode"], "episode": row["episode"], "anchor": row["anchor"],
            "source_split": "validation_development_not_test", "indices": row["indices"], "actual_steps": n,
            "actual_last_position": n - 1, "combined_cache_row": sample["combined_cache_row"],
            "source_author_cache_row": sample["source_cache_row"], "span_seconds": row["span_seconds"],
            "supplemental_real_prefix": sample["supplemental"],
            "frozen_token_origin": "fresh_complete_upstream_prefix_encode" if sample["supplemental"] else "sha_verified_combined_and_old_author_cache",
            "frozen_token_sha256": hashlib.sha256(sample["tokens"].tobytes()).hexdigest(),
            "previous_action_source": "actual_replay_action_at_source_index_minus1_each_real_observation",
            "non_native": bool(gate[0]), "physical_time_features_added": encoding == "real",
            "validity_column_equal_real": True, "logit_max_abs_error_by_head": errors,
            "maximum_logit_error": max(errors.values()), "all_decoded_fields_equal": decoded_equal,
            "passed": passed, "quality_evaluation": False})
        if not any(check["actual_steps"] < 50 for check in checks):
          raise ValueError("cell did not exercise a true short input")
        cell_reports[cell][role] = {"weights": str(weight_path), "weights_sha256": weight_sha,
          "context_policy": context, "time_encoding": encoding, "checks": checks,
          "passed": all(check["passed"] for check in checks)}
        if role == "selected_checkpoint":
          selected_weights_checked = True
      if selected_this_cell and int(selection["step"]) == 600:
        if sha(selection["weights"]) != selection["weights_sha256"] or sha(final_path) != selection["weights_sha256"]:
          raise ValueError("selected step600 is not byte-identical to tested final weights")
        selected_weights_checked = True
        cell_reports[cell]["selected_step600_alias"] = {"weights": selection["weights"],
          "weights_sha256": selection["weights_sha256"], "byte_identical_to_tested_final": True}
  base_unchanged = hashlib.sha256(serialization.to_bytes(base)).hexdigest() == base_sha
  selection_unchanged = (sha(selection_path) if selection_path.exists() else None) == selection_sha
  if not base_unchanged or not selection_unchanged:
    raise ValueError("original parameters or selection receipt mutated")
  result = {"phone_used": False, "training_performed": False, "test_quality_evaluated": False,
    "verification_scope": "saved_artifact_full_model_consistency_not_tactical_quality_or_deployment",
    "diagnostic_only": selection is None, "selection_present": selection is not None,
    "selection_modified": False, "selection_file_sha256": selection_sha,
    "selected_weights_checked": selected_weights_checked, "original_base_sha256": base_sha,
    "original_base_unchanged": base_unchanged, "tolerance_max_abs_logits": 2e-4,
    "data_manifest_sha256": sha(out / "DATA_MANIFEST.json"), "tokens_sha256": manifest["tokens_sha256"],
    "source_author_manifest_sha256": sha(args.author_cache / "manifest.json"),
    "replay_blob_sha256_verified": True, "script_sha256": sha(__file__),
    "cells": cell_reports, "passed": all_passed}
  with destination.open("x") as stream:
    json.dump(result, stream, indent=2, allow_nan=False)
  print(json.dumps({"output": str(destination), "passed": all_passed, "diagnostic_only": result["diagnostic_only"],
                    "selected_weights_checked": selected_weights_checked,
                    "cell_check_counts": {cell: sum(len(artifact.get("checks", [])) for artifact in artifacts.values())
                                           for cell, artifacts in cell_reports.items()}}), flush=True)
  if not all_passed:
    raise SystemExit(1)


if __name__ == "__main__":
  main()
