"""Fixed saved-artifact immediate-suggestion diagnostics; no model selection.

Only author development72 and old Badr56 rows may be forwarded.  A suggestion
with delay<=2 is NOT an executed action or actual saved waiting time.  Human
reference disagreement is not proof of tactical illegality.  Unknown labels
remain unknown, with explicit denominators instead of invented correctness.
Run only after all four registered training cells have completed.
"""

import argparse
import hashlib
import json
import os
import socket
from pathlib import Path


CONTEXTS = ("full50", "10s_preferred")
ENCODINGS = ("neutral", "real")
BADR = "00YYY0RUC80J"


def sha(path):
  h = hashlib.sha256()
  with Path(path).open("rb") as stream:
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
      h.update(chunk)
  return h.hexdigest()


def rate(numerator, denominator):
  return numerator / denominator if denominator else None


def label_quality(records, predictions):
  """Describe supplied suggestions against only independently usable labels.

  This is not a safety pass/fail or a tactical success score.  Caller chooses
  the subset, e.g. all immediate suggestions or newly released suggestions.
  """
  from run_history_time_factorial import metric_record
  if len(records) != len(predictions):
    raise ValueError("unpaired quality rows")
  out = {"n": len(records), "timing_label_n": 0, "near_target_n": 0,
         "earlier_than_reference_window_target_gt2_n": 0,
         "premature_long_wait_target_ge10_n": 0, "timing_unverified_n": 0,
         "reliable_slot_n": 0, "wrong_slot_n": 0, "slot_unverified_or_inactive_n": 0,
         "independently_unverified_slot_n": 0, "censored_inactive_slot_n": 0,
         "reliable_position_target_n": 0, "xy_unverified_or_inactive_n": 0,
         "wrong_slot_excluded_from_xy_n": 0, "correct_slot_xy_n": 0,
         "correct_slot_xy_exact_n": 0, "correct_slot_xy_large_l1_gt2_n": 0}
  distances = []
  for source, prediction in zip(records, predictions):
    record = metric_record(source)
    target = record["target"]
    slot, y, x, delay = map(int, prediction)
    if not (0 <= slot < 4 and 0 <= y < 32 and 0 <= x < 18 and 0 <= delay <= 20):
      raise ValueError("invalid decoded prediction in diagnostic")
    timing = bool(source.get("timing_target_mask", True))
    out["timing_label_n"] += timing
    out["timing_unverified_n"] += not timing
    if timing:
      out["near_target_n"] += target[3] <= 2
      out["earlier_than_reference_window_target_gt2_n"] += target[3] > 2
      out["premature_long_wait_target_ge10_n"] += target[3] >= 10
    slot_reliable = target[0] >= 0 and target[3] < 20
    out["reliable_slot_n"] += slot_reliable
    out["slot_unverified_or_inactive_n"] += not slot_reliable
    out["independently_unverified_slot_n"] += not bool(source.get("target_verified", source["cohort"] == "author"))
    out["censored_inactive_slot_n"] += target[3] == 20
    wrong_slot = slot_reliable and slot != target[0]
    out["wrong_slot_n"] += wrong_slot
    position = slot_reliable and bool(record["position_ok"])
    out["reliable_position_target_n"] += position
    out["xy_unverified_or_inactive_n"] += not position
    out["wrong_slot_excluded_from_xy_n"] += position and wrong_slot
    if position and not wrong_slot:
      distance = abs(y - target[1]) + abs(x - target[2])
      distances.append(distance)
      out["correct_slot_xy_n"] += 1
      out["correct_slot_xy_exact_n"] += distance == 0
      out["correct_slot_xy_large_l1_gt2_n"] += distance > 2
  out.update(wrong_slot_rate=rate(out["wrong_slot_n"], out["reliable_slot_n"]),
             premature_long_wait_rate=rate(out["premature_long_wait_target_ge10_n"], out["timing_label_n"]),
             earlier_than_reference_window_rate=rate(out["earlier_than_reference_window_target_gt2_n"], out["timing_label_n"]),
             correct_slot_xy_l1_mean=rate(sum(distances), len(distances)),
             correct_slot_xy_large_l1_gt2_rate=rate(out["correct_slot_xy_large_l1_gt2_n"], out["correct_slot_xy_n"]),
             correct_slot_xy_exact_rate=rate(out["correct_slot_xy_exact_n"], out["correct_slot_xy_n"]))
  return out


def release_summary(records, baseline, candidate):
  if not len(records) == len(baseline) == len(candidate):
    raise ValueError("unpaired release diagnostics")
  baseline_immediate = [i for i, p in enumerate(baseline) if p[3] <= 2]
  candidate_immediate = [i for i, p in enumerate(candidate) if p[3] <= 2]
  new = [i for i in candidate_immediate if baseline[i][3] > 2]
  retained = [i for i in candidate_immediate if baseline[i][3] <= 2]
  withdrawn = [i for i in baseline_immediate if candidate[i][3] > 2]
  def quality(indices, predictions):
    return label_quality([records[i] for i in indices], [predictions[i] for i in indices])
  return {"total_evaluated_windows": len(records),
          "baseline_immediate": quality(baseline_immediate, baseline),
          "candidate_immediate": quality(candidate_immediate, candidate),
          "newly_released_immediate": quality(new, candidate),
          "retained_immediate_candidate_quality": quality(retained, candidate),
          "withdrawn_immediate_baseline_quality": quality(withdrawn, baseline),
          "retained_immediate_changed_card_or_position_n": sum(baseline[i][:3] != candidate[i][:3] for i in retained),
          "retained_immediate_changed_any_output_n": sum(baseline[i] != candidate[i] for i in retained)}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--experiment", type=Path, required=True)
  args = parser.parse_args()
  out = args.experiment
  destination = out / "RELEASE_DIAGNOSTICS.json"
  if destination.exists():
    raise FileExistsError("preserve previous diagnostics; output already exists")
  training = json.loads((out / "TRAINING.json").read_text())
  if training.get("all_four_cells_completed") is not True:
    raise ValueError("wait until fixed four-cell training has finished")
  receipt = json.loads((out / "PRETRAIN_RECEIPT.json").read_text())
  for path, expected in receipt["hashes"].items():
    if sha(path) != expected:
      raise ValueError("sealed experiment input changed: " + path)
  protocol = json.loads((out / "PROTOCOL.json").read_text())
  manifest = json.loads((out / "DATA_MANIFEST.json").read_text())
  token_path = Path(manifest["tokens_file"])
  if sha(token_path) != manifest["tokens_sha256"]:
    raise ValueError("prepared tokens changed")
  selection_path = out / "SELECTION.json"
  selection_sha = sha(selection_path) if selection_path.exists() else None
  selection = json.loads(selection_path.read_text()) if selection_sha else None
  weights_root = Path(protocol["storage"]["weights"])
  os.environ.update(JAX_PLATFORMS="cpu", KATACR_CONTROL="none", KATACR_TAP_MODE="dry",
                    MPLCONFIGDIR="/private/tmp/katacr-release-diagnostics-mpl")
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS", None)
  def offline(*a, **kw):
    raise OSError("release diagnostics forbids phone/network access")
  socket.socket.connect = offline
  socket.create_connection = offline
  socket.getaddrinfo = offline
  import numpy as np
  import jax
  import jax.numpy as jnp
  from flax import serialization
  from offline_bbd_runtime import load_shadow
  from cadence_action_adapter import initialize_adapter, forward_adapter, decode_heads
  from run_history_time_factorial import physical_features, metric_record
  shadow = load_shadow(out)
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  runtime = shadow.PolicyRuntime(shadow.DEFAULT_CHECKPOINT_ROOT / shadow.DEFAULT_POLICY_RELATIVE, 3, 3.)
  base = runtime.train_state.params
  base_sha = hashlib.sha256(serialization.to_bytes(base)).hexdigest()
  if base_sha != manifest["base_sha256"] or base_sha != protocol["sources"]["base_sha256"]:
    raise ValueError("frozen original base differs")
  template = {"block": base["StARBlock_5"]["TransformerBlock_1"], "norm": base["LayerNorm_0"],
              "heads": {key: base[key] for key in ("Dense_3", "Dense_4", "Dense_5", "Dense_6")}}
  initial = initialize_adapter()
  @jax.jit
  def infer(params, tokens, last, timing, hand, mask):
    decoded = decode_heads(forward_adapter(params, template, tokens, last, timing, hand, mask, runtime.config), mask)
    return jnp.stack([decoded[k] for k in ("slot", "y", "x", "delay")], -1)
  prepared = {}
  with np.load(token_path, allow_pickle=False) as archive:
    for context in CONTEXTS:
      all_rows = json.loads((out / (context + "_records.json")).read_text())
      selected_rows = [(i, r) for i, r in enumerate(all_rows) if r["split"] == "validation" and
                       (r["cohort"] == "author" or (r["cohort"] == "bbd" and r["episode"] == BADR))]
      rows = [r for _, r in selected_rows]
      if sum(r["cohort"] == "author" for r in rows) != 72 or sum(r["cohort"] == "bbd" for r in rows) != 56:
        raise ValueError("expected exact author development72 + old Badr56; no silent coverage change")
      prepared[context] = {"records": rows,
        "tokens": np.asarray(archive[context])[[i for i, _ in selected_rows]],
        "last": np.asarray([r["actual_steps"] - 1 for r in rows], np.int32),
        "time": np.asarray([r["time_features"] for r in rows], np.float32),
        "hand": np.asarray([r["hand_cards"] for r in rows], np.int32),
        "mask": np.asarray([r["non_native"] for r in rows], np.bool_)}
  identities = lambda rows: [(r["cohort"], r["episode"], r["anchor"], r["mode"], r["target"], r["baseline_prediction"]) for r in rows]
  if identities(prepared["full50"]["records"]) != identities(prepared["10s_preferred"]["records"]):
    raise ValueError("contexts disagree on matched keys, targets or original baseline")
  artifacts = [(context + "__" + encoding, context, encoding, "final_step600",
                weights_root / (context + "__" + encoding + "_final.msgpack"))
               for context in CONTEXTS for encoding in ENCODINGS]
  if selection is not None and int(selection["step"]) != 600:
    artifacts.append((selection["cell"], selection["context_policy"], selection["time_encoding"],
                      "selected_checkpoint", Path(selection["weights"])))
  reports = []
  for cell, context, encoding, role, weights_path in artifacts:
    weights_sha = sha(weights_path)
    if role == "selected_checkpoint" and weights_sha != selection["weights_sha256"]:
      raise ValueError("selected weights SHA changed")
    params = serialization.from_bytes(initial, weights_path.read_bytes())
    data = prepared[context]
    predictions = []
    encoded_time = physical_features(data["time"], encoding)
    for start in range(0, len(data["records"]), 32):
      b = slice(start, min(start + 32, len(data["records"])))
      predictions.extend(np.asarray(jax.device_get(infer(params, data["tokens"][b], data["last"][b],
        encoded_time[b], data["hand"][b], data["mask"][b]))).tolist())
    rows = data["records"]
    baseline = [r["baseline_prediction"] for r in rows]
    groups = {"all": release_summary(rows, baseline, predictions)}
    for cohort in ("author", "bbd"):
      indices = [i for i, r in enumerate(rows) if r["cohort"] == cohort]
      groups[cohort] = release_summary([rows[i] for i in indices], [baseline[i] for i in indices], [predictions[i] for i in indices])
    for mode in sorted({r["mode"] for r in rows if r["cohort"] == "author"}):
      indices = [i for i, r in enumerate(rows) if r["cohort"] == "author" and r["mode"] == mode]
      groups["author:" + mode] = release_summary([rows[i] for i in indices], [baseline[i] for i in indices], [predictions[i] for i in indices])
    trace = []
    for source, original, candidate in zip(rows, baseline, predictions):
      record = metric_record(source)
      target = record["target"]
      slot_reliable = target[0] >= 0 and target[3] < 20
      xy_reliable = slot_reliable and bool(record["position_ok"])
      same_slot = slot_reliable and candidate[0] == target[0]
      trace.append({"cohort": source["cohort"], "episode": source["episode"], "anchor": source["anchor"],
        "mode": source["mode"], "split": "development" if source["cohort"] == "author" else "old_Badr_control",
        "baseline_prediction": original, "candidate_prediction": candidate,
        "baseline_immediate": original[3] <= 2, "candidate_immediate": candidate[3] <= 2,
        "newly_released": candidate[3] <= 2 and original[3] > 2,
        "reference_delay_class": target[3], "delay_censored": target[3] == 20,
        "timing_target_verified": bool(source.get("timing_target_mask", True)),
        "reliable_slot_target": target[0] if slot_reliable else None,
        "reliable_xy_target_yx": target[1:3] if xy_reliable else None,
        "candidate_wrong_verified_slot": candidate[0] != target[0] if slot_reliable else None,
        "candidate_correct_slot_xy_l1": abs(candidate[1] - target[1]) + abs(candidate[2] - target[2]) if xy_reliable and same_slot else None,
        "actual_steps": source["actual_steps"], "fallback": source.get("fallback_to_original_full_history", False)})
    reports.append({"cell": cell, "context_policy": context, "time_encoding": encoding, "artifact_role": role,
      "weights": str(weights_path), "weights_sha256": weights_sha, "rows_forwarded": len(rows),
      "groups": groups, "rows": trace})
  if hashlib.sha256(serialization.to_bytes(base)).hexdigest() != base_sha:
    raise ValueError("original weights mutated")
  if (sha(selection_path) if selection_path.exists() else None) != selection_sha:
    raise ValueError("selection receipt changed during diagnostics")
  result = {"purpose": "descriptive_fixed_artifact_release_quality_not_selection_or_threshold_search",
    "phone_used": False, "training_performed": False, "test_quality_evaluated": False,
    "thresholds_changed": False, "selection_modified": False, "quality_used_for_selection": False,
    "selection_file_sha256": selection_sha, "original_base_sha256": base_sha, "original_base_unchanged": True,
    "data_manifest_sha256": sha(out / "DATA_MANIFEST.json"), "tokens_sha256": manifest["tokens_sha256"],
    "script_sha256": sha(__file__), "prediction_order": ["slot_zero_based", "y", "x", "delay"],
    "immediate_definition": "predicted delay<=2; recommendation only, not execution or saved real seconds",
    "premature_definition": "immediate recommendation with verified reference delay>=10, including censored20",
    "earlier_reference_definition": "separately report reference delay>2, not the preregistered premature metric",
    "slot_denominator": "independently usable active slot labels with reference delay<20; otherwise unevaluable",
    "xy_denominator": "independently usable XY labels AND predicted slot equals reliable reference slot",
    "denominator_caveat": "unverified and censored reasons may overlap; never add them as independent rows",
    "tactical_caveat": "demonstration disagreement is not established tactical error; few Badr XY labels cannot establish modern defense quality",
    "artifacts": reports}
  with destination.open("x") as stream:
    json.dump(result, stream, indent=2, allow_nan=False)
  print(json.dumps({"output": str(destination), "artifacts": len(reports),
    "immediate_counts": {report["cell"] + ":" + report["artifact_role"]:
      {cohort: {"baseline": report["groups"][cohort]["baseline_immediate"]["n"],
                "candidate": report["groups"][cohort]["candidate_immediate"]["n"],
                "new": report["groups"][cohort]["newly_released_immediate"]["n"]} for cohort in ("author", "bbd")}
      for report in reports}}), flush=True)


if __name__ == "__main__":
  main()
