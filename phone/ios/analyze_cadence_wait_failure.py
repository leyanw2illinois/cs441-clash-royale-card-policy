"""Read-only train/validation failure diagnosis; no search, training or phone.

The unsuccessful predeclared final LR3e-4 weights are not a deployment choice.
Only allowed split rows are indexed before token inference.  No test prediction
or quality statistic is read, computed, displayed or used by this diagnostic.
"""
import argparse
import hashlib
import json
import os
import socket
from pathlib import Path


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--experiment", type=Path, required=True)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--weights", type=Path, required=True)
  args = parser.parse_args()
  destination = args.experiment / "WAIT_DIAGNOSIS.json"
  if destination.exists():
    raise FileExistsError("diagnosis must use a fresh output, not overwrite a result")
  os.environ.update(JAX_PLATFORMS="cpu", KATACR_CONTROL="none", KATACR_TAP_MODE="dry",
                    MPLCONFIGDIR="/private/tmp/katacr-wait-diagnosis-mpl")
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS", None)
  def offline(*a, **kw):
    raise OSError("wait diagnosis forbids network and phone access")
  socket.socket.connect = offline
  socket.create_connection = offline
  socket.getaddrinfo = offline
  import numpy as np
  import jax
  import jax.numpy as jnp
  from flax import serialization
  from offline_bbd_runtime import load_shadow
  from cadence_action_adapter import initialize_adapter, forward_adapter, decode_heads
  from cadence_repair_metrics import assess_views

  training = json.loads((args.experiment / "TRAINING.json").read_text())
  final_trial = next(t for t in training["trials"] if t["lr"] == .0003 and t["step"] == 300)
  if training["best"] is not None or final_trial["validation"]["passed"]:
    raise ValueError("this tool is specifically a failed-final-trial diagnosis")
  manifest = json.loads((args.cache / "manifest.json").read_text())
  all_records = json.loads((args.cache / "records.json").read_text())
  # Cache includes a sealed deterministic holdout.  Reject it at indexing, not
  # after forward.  Never call assess_views with split='test'.
  allowed = [(i, r) for i, r in enumerate(all_records) if r["split"] in ("train", "validation")]
  del all_records
  modes = {"dense", "phone_irregular_10s", "phone_confirmation_gap_10s"}
  inference = [(index, record) for index, record in allowed if record["mode"] in modes]
  token_file = Path(manifest["tokens_file"])
  if hashlib.sha256(token_file.read_bytes()).hexdigest() != manifest["tokens_sha256"]:
    raise ValueError("cached token SHA mismatch")
  with np.load(token_file, allow_pickle=False) as archive:
    tokens = archive["tokens"][[index for index, _ in inference]]
  records = [record for _, record in inference]
  initial = initialize_adapter()
  params = serialization.from_bytes(initial, args.weights.read_bytes())
  shadow = load_shadow(args.experiment)
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  runtime = shadow.PolicyRuntime(shadow.DEFAULT_CHECKPOINT_ROOT / shadow.DEFAULT_POLICY_RELATIVE, 3, 3.)
  base = runtime.train_state.params
  base_bytes = serialization.to_bytes(base)
  base_sha = hashlib.sha256(base_bytes).hexdigest()
  if base_sha != manifest["base_params_sha256"] or base_sha != training["base_sha256"]:
    raise ValueError("frozen original model differs")
  template = {"block": base["StARBlock_5"]["TransformerBlock_1"], "norm": base["LayerNorm_0"],
              "heads": {k: base[k] for k in ("Dense_3", "Dense_4", "Dense_5", "Dense_6")}}
  last = np.asarray([r["actual_steps"] - 1 for r in records], np.int32)
  timing = np.asarray([r["time_features"] for r in records], np.float32)
  hand = np.asarray([r["hand_cards"] for r in records], np.int32)
  mask = np.asarray([r["non_native"] for r in records], np.bool_)
  @jax.jit
  def diagnostic_forward(adapter, x, lp, time, cards, gate):
    outputs = forward_adapter(adapter, template, x, lp, time, cards, gate, runtime.config)
    decoded = decode_heads(outputs, gate)
    prediction = jnp.stack([decoded[k] for k in ("slot", "y", "x", "delay")], -1)
    return outputs["delay"], prediction
  results = {}
  for name, adapter in (("baseline", initial), ("candidate", params)):
    delays, predictions = [], []
    for start in range(0, len(records), 32):
      stop = min(start + 32, len(records))
      delay, prediction = jax.device_get(diagnostic_forward(adapter, tokens[start:stop], last[start:stop],
          timing[start:stop], hand[start:stop], mask[start:stop]))
      delays.extend(delay)
      predictions.extend(prediction)
    results[name] = {"delay": np.asarray(delays), "prediction": np.asarray(predictions)}
  if results["baseline"]["prediction"].tolist() != [r["original_prediction"] for r in records]:
    raise ValueError("zero adapter no longer matches original cached predictions")
  if hashlib.sha256(serialization.to_bytes(base)).hexdigest() != base_sha:
    raise ValueError("original model mutated")

  def stats(values):
    values = np.asarray(values, np.float64)
    if not values.size:
      return {"n": 0}
    return {"n": int(values.size), "mean": float(values.mean()), "min": float(values.min()),
            "median": float(np.median(values)), "p95": float(np.quantile(values, .95)), "max": float(values.max())}
  def delay_diagnostics(logits):
    logits = np.asarray(logits, np.float64)
    exp = np.exp(logits - logits.max())
    probability = exp / exp.sum()
    order = np.argsort(logits)[::-1]
    return {"argmax": int(order[0]), "near_probability": float(probability[:3].sum()),
            "later_minus_near_max_margin": float(logits[3:].max() - logits[:3].max()),
            "top1_minus_top2_margin": float(logits[order[0]] - logits[order[1]]),
            "top_three": [{"delay": int(i), "logit": float(logits[i]), "probability": float(probability[i])} for i in order[:3]]}
  lookup = {(r["split"], r["episode"], r["anchor"], r["mode"]): i for i, r in enumerate(records)}
  original_lookup = {(r["split"], r["episode"], r["anchor"], r["mode"]): r for _, r in allowed}
  aggregate = {}
  validation_near_samples = []
  for split in ("train", "validation"):
    split_summary = {}
    for mode in ("phone_irregular_10s", "phone_confirmation_gap_10s"):
      ix = [i for i, r in enumerate(records) if r["split"] == split and r["mode"] == mode and r["target"][3] <= 2]
      baseline_gap, candidate_gap, shifts, token_cosines, dense_divergences = [], [], [], [], []
      before_after = {"fixed_vs_full": 0, "regressed_vs_full": 0, "still_waiting_vs_full": 0,
                      "both_timely_vs_full": 0, "candidate_false_wait_n": 0,
                      "false_wait_but_near_mass_at_least_half_n": 0}
      for i in ix:
        r = records[i]
        dense_i = lookup[(split, r["episode"], r["anchor"], "dense")]
        full = original_lookup[(split, r["episode"], r["anchor"], mode.removesuffix("_10s"))]
        old_wait = full["original_prediction"][3] > 2
        new_wait = results["candidate"]["prediction"][i, 3] > 2
        before_after["fixed_vs_full" if old_wait and not new_wait else
                     "regressed_vs_full" if new_wait and not old_wait else
                     "still_waiting_vs_full" if old_wait else "both_timely_vs_full"] += 1
        before_after["candidate_false_wait_n"] += int(new_wait)
        bd = delay_diagnostics(results["baseline"]["delay"][i])
        cd = delay_diagnostics(results["candidate"]["delay"][i])
        before_after["false_wait_but_near_mass_at_least_half_n"] += int(new_wait and cd["near_probability"] >= .5)
        baseline_gap.append(bd["later_minus_near_max_margin"])
        candidate_gap.append(cd["later_minus_near_max_margin"])
        shifts.append(float(np.sqrt(np.mean((results["candidate"]["delay"][i] - results["baseline"]["delay"][i]) ** 2))))
        similarity = {}
        for label, offset in (("card", 1), ("arena", 2)):
          a = np.asarray(tokens[dense_i, last[dense_i] * 3 + offset], np.float64)
          b = np.asarray(tokens[i, last[i] * 3 + offset], np.float64)
          similarity[label] = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))
        token_cosines.append(similarity["arena"])
        dense_divergences.append(int(results["baseline"]["prediction"][dense_i, 3]) != int(results["baseline"]["prediction"][i, 3]))
        if split == "validation":
          validation_near_samples.append({"episode": Path(r["episode"]).name, "anchor": r["anchor"], "mode": mode,
            "target": r["target"], "actual_steps": r["actual_steps"], "span_seconds": r["span_seconds"],
            "trim_fallback": r.get("trim_rejected", False), "non_native": r["non_native"],
            "full_sparse_original_prediction": full["original_prediction"],
            "trimmed_original_prediction": results["baseline"]["prediction"][i].tolist(),
            "candidate_prediction": results["candidate"]["prediction"][i].tolist(),
            "dense_original_prediction": results["baseline"]["prediction"][dense_i].tolist(),
            "trimmed_original_delay": bd, "candidate_delay": cd,
            "dense_original_delay": delay_diagnostics(results["baseline"]["delay"][dense_i]),
            "before_last_global_current_token_cosine_vs_dense": similarity})
      split_summary[mode] = {"near_n": len(ix), **before_after,
        "trimmed_baseline_later_minus_near_margin": stats(baseline_gap),
        "candidate_later_minus_near_margin": stats(candidate_gap),
        "delay_logit_rms_change": stats(shifts), "upstream_current_arena_cosine_vs_dense": stats(token_cosines),
        "trimmed_original_delay_argmax_differs_from_dense_n": sum(dense_divergences)}
    aggregate[split] = split_summary
  assessments = {}
  for split in ("train", "validation"):
    rows = [r for _, r in allowed if r["split"] == split]
    prediction = []
    for r in rows:
      key = (split, r["episode"], r["anchor"], r["mode"])
      prediction.append(results["candidate"]["prediction"][lookup[key]].tolist() if key in lookup else r["original_prediction"])
    assessments[split] = assess_views(rows, prediction, split=split)
  time_delta = timing @ np.asarray(params["time_projection"])
  active_delta, active_token, delay_change = [], [], []
  for i, r in enumerate(records):
    if not mask[i]:
      continue
    n = r["actual_steps"]
    active_delta.extend(np.linalg.norm(time_delta[i, :n], axis=-1))
    active_token.extend(np.linalg.norm(tokens[i, :n*3].reshape(n, 3, 192)[:, 2], axis=-1))
    delay_change.extend(np.abs(results["candidate"]["delay"][i] - results["baseline"]["delay"][i]))
  report = {
    "purpose": "failed_final_trial_read_only_diagnosis_not_selection_or_deployment", "phone_used": False,
    "training_performed": False, "test_quality_read_or_computed": False,
    "allowed_splits": ["train", "validation"], "inference_rows": len(records),
    "fixed_trial": {"lr": .0003, "step": 300, "weights": str(args.weights),
      "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
      "validation_failures": final_trial["validation"]["failures"]},
    "base_sha256": base_sha, "base_unchanged": True,
    "cache_manifest_sha256": hashlib.sha256((args.cache / "manifest.json").read_bytes()).hexdigest(),
    "tokens_sha256": manifest["tokens_sha256"],
    "parameter_norms": {name: {"l2": float(np.linalg.norm(value)), "max_abs": float(np.max(np.abs(value)))}
                        for name, value in ((name, np.asarray(value)) for name, value in params.items())},
    "time_projection_row_l2": np.linalg.norm(np.asarray(params["time_projection"]), axis=1).tolist(),
    "time_projection_singular_values": np.linalg.svd(np.asarray(params["time_projection"]), compute_uv=False).tolist(),
    "non_native_injected_time_vector_l2": stats(active_delta), "non_native_upstream_arena_vector_l2": stats(active_token),
    "non_native_delay_logit_absolute_change": stats(delay_change),
    "assessment_train_validation_only": assessments, "near_wait_diagnostics": aggregate,
    "validation_near_samples": validation_near_samples,
    "interpretation_limits": ["Current sparse tokens already passed the first five frozen StAR blocks; cosine drift is evidence of upstream context distortion, not proof information is irrecoverably lost.",
      "Logit/parameter magnitude alone cannot distinguish limited capacity from generalization or competing losses.",
      "Near-probability mass versus per-class argmax is diagnostic only; no threshold, loss or decision rule was changed.",
      "No new weight candidate is selected. Final holdout remains sealed. Human demonstration consistency is not verified tactical optimality."],
  }
  with destination.open("x") as stream:
    json.dump(report, stream, indent=2, allow_nan=False)
  print(json.dumps({"output": str(destination), "inference_rows": len(records), "test_quality_computed": False,
                    "near_wait_diagnostics": aggregate, "parameter_norms": report["parameter_norms"]}), flush=True)


if __name__ == "__main__":
  main()
