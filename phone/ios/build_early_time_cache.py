"""Pilot/full position-free frame cache for frozen six-global replay.

No optimization or phone access.  Pilot requires its registered protocol and
compares 32 fixed train/development windows with true full/recent full-model
forwards.  Full is a separately explicit phase requiring a successful pilot.
Every frame is encoded once per episode; no contextual global token is cut to
pretend that an old battlefield observation disappeared.
"""

import argparse
import copy
import hashlib
import io
import json
import lzma
import os
from pathlib import Path
import resource
import socket
import tarfile
import time
import uuid


HERE = Path(__file__).resolve().parent


def sha(path):
  result = hashlib.sha256()
  with Path(path).open("rb") as stream:
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
      result.update(chunk)
  return result.hexdigest()


def json_new(path, value):
  with Path(path).open("x") as stream:
    json.dump(value, stream, indent=2, allow_nan=False)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--stage", choices=("pilot", "full"), required=True)
  p.add_argument("--protocol", type=Path, required=True)
  p.add_argument("--source-experiment", type=Path, default=HERE / "test_out/history_time_factorial_20261015")
  p.add_argument("--output-dir", type=Path, required=True)
  p.add_argument("--cache-dir", type=Path, required=True)
  p.add_argument("--archive", type=Path, default=Path("/Users/leyanwang/tools/KataCR-full-transfer-20261010.tar.gz"))
  p.add_argument("--classifier-metadata", type=Path, default=Path("/Users/leyanwang/tools/KataCR-mac-checkpoints/CardClassification-checkpoints/010/config/metadata"))
  p.add_argument("--pilot-report", type=Path)
  p.add_argument("--full-approved", action="store_true")
  p.add_argument("--resume", action="store_true")
  args = p.parse_args()
  started = time.monotonic()
  protocol = json.loads(args.protocol.read_text())
  if not str(args.cache_dir.resolve()).startswith("/Users/leyanwang/tools/KataCR-early-time/20261015/"):
    p.error("use a fresh pilot/full cache subdirectory under tools/KataCR-early-time/20261015")
  if args.stage == "full":
    if not args.full_approved or args.pilot_report is None:
      p.error("full requires explicit --full-approved and a successful --pilot-report")
    pilot = json.loads(args.pilot_report.read_text())
    if not pilot.get("parity_passed") or pilot.get("stage") != "pilot":
      raise ValueError("full cache requires a successful independent pilot")
  if (args.output_dir / "manifest.json").exists():
    raise FileExistsError("cache already complete; do not repeat it")
  for directory in (args.output_dir, args.cache_dir):
    if directory.exists() and not args.resume:
      raise FileExistsError("fresh directories required, or explicitly --resume completed shards")
    directory.mkdir(parents=True, exist_ok=True)

  os.environ.update(JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1", KATACR_CONTROL="none", KATACR_TAP_MODE="dry",
                    MPLCONFIGDIR="/private/tmp/katacr-early-frame-mpl")
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS", None)
  def offline(*a, **kw):
    raise OSError("early frame cache forbids phone/network connections")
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
  from early_time_cache_data import (choose_windows, episode_plan, author_source_plan, bbd_source_plan,
    position_embedding_key, assemble_cached_window, recent_indices, EVENT_SCHEMA)
  from early_time_multiscale import replay_clean, prepare_recent_stream, CLOCK_EPS
  if not jax.config.x64_enabled:
    raise ValueError("true source-clock selection requires JAX_ENABLE_X64=1 before importing JAX")
  if CLOCK_EPS != 1e-9:
    raise ValueError("core and host must share the registered 1e-9 clock boundary; do not enlarge the horizon")

  source_manifest_path = args.source_experiment / "DATA_MANIFEST.json"
  source_record_path = args.source_experiment / "full50_records.json"
  source_manifest = json.loads(source_manifest_path.read_text())
  source_receipt = json.loads((args.source_experiment / "PRETRAIN_RECEIPT.json").read_text())
  for path, expected in source_receipt["hashes"].items():
    if sha(path) != expected:
      raise ValueError("pinned full-history source changed: " + path)
  if any(sha(path) != expected for path, expected in source_manifest["source_hashes"].items()):
    raise ValueError("underlying source artifact changed")
  all_records = json.loads(source_record_path.read_text())
  selected = choose_windows(all_records, stage=args.stage)
  if args.stage == "full" and len(selected) != 1528:
    raise ValueError("expected existing 1400 train + 128 development windows only")
  groups = episode_plan(selected)
  # Exercise the ACTUAL core's clock/rank selector on every existing train/dev
  # window, including boundary rows absent from the 32 neural pilot samples.
  # These outputs never inspect targets, logits, or candidate quality.  The
  # dummy latent tensors are constant and XLA eliminates their unused gathers.
  @jax.jit
  def clock_ranks(source_times, last_positions):
    batch = source_times.shape[0]
    recent = prepare_recent_stream(jnp.zeros((batch, 50, 2, 192), jnp.float32),
      jnp.zeros((batch, 6, 50, 192), jnp.float32), source_times, last_positions,
      {"initial_global_posfree": jnp.zeros((2, 192), jnp.float32),
       "local_projections": jnp.zeros((6, 192), jnp.float32)})
    return recent["recent_indices"], recent["recent_count"], recent["input_valid"]
  all_clock_rows = choose_windows(all_records, stage="full")
  mismatches, checked_clock_rows, boundary_receipts = [], 0, {}
  for offset in range(0, len(all_clock_rows), 64):
    batch_rows = all_clock_rows[offset:offset + 64]
    clock_inputs = np.zeros((len(batch_rows), 50), np.float64)
    last_positions = np.asarray([row["actual_steps"] - 1 for _, row in batch_rows], np.int32)
    for rank, (_, row) in enumerate(batch_rows):
      times = list(map(float, row["source_times_seconds"]))
      if len(times) != row["actual_steps"] or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("source record lacks its genuine increasing physical times")
      clock_inputs[rank, :len(times)] = times
    ranks, counts, valid = jax.device_get(clock_ranks(clock_inputs, last_positions))
    for rank, (source_index, row) in enumerate(batch_rows):
      n = row["actual_steps"]
      times = clock_inputs[rank, :n]
      host = np.flatnonzero(times >= times[-1] - 10. - 1e-9).tolist()
      actual = np.asarray(ranks[rank, :int(counts[rank])]).tolist()
      same = bool(valid[rank]) and host == actual
      checked_clock_rows += 1
      if not same:
        mismatches.append({"source_record_index": source_index, "host_ranks": host, "jax_ranks": actual,
                           "input_valid": bool(valid[rank])})
      if source_index in (212, 1111, 1112):
        boundary_receipts[str(source_index)] = {"host_ranks": host, "jax_ranks": actual, "equal": same}
  clock_report = {"pure_time_rank_preflight": True, "model_quality_computed": False,
    "jax_enable_x64": True, "source_clock_dtype": "float64", "neural_latent_dtype": "float32",
    "host_boundary_epsilon_seconds": 1e-9, "windows_checked": checked_clock_rows,
    "all_boundary_equal": not mismatches, "mismatches": mismatches, "known_previous_float32_boundary_rows": boundary_receipts}
  clock_report_path = args.output_dir / "clock_rank_preflight.json"
  if clock_report_path.exists():
    if json.loads(clock_report_path.read_text()) != clock_report:
      raise ValueError("resumed pure time/rank preflight changed")
  else:
    json_new(clock_report_path, clock_report)
  if mismatches:
    raise ValueError("float64 host and actual JAX recent selection disagree; do not encode or weaken parity")
  source_tokens_path = Path(source_manifest["tokens_file"])
  if sha(source_tokens_path) != source_manifest["tokens_sha256"]:
    raise ValueError("original frozen tokens changed")
  with np.load(source_tokens_path, allow_pickle=False) as stored:
    last_block_tokens = stored["full50"]
  if last_block_tokens.shape != (len(all_records), 150, 192):
    raise ValueError("original final-block token shape differs")
  classifier = json.loads(args.classifier_metadata.read_text())
  vocabulary = {name: int(index) for name, index in classifier["card2idx"].items()}
  if set(vocabulary.values()) != set(range(11)) or vocabulary.get("empty") != 1:
    raise ValueError("requires the pinned original eleven-card vocabulary")
  author_source_manifest_path = Path(source_manifest["source_metadata"]["author"]["source_cache"]) / "manifest.json"
  author_source_manifest = json.loads(author_source_manifest_path.read_text())
  if sha(args.archive) != author_source_manifest["archive_sha256"]:
    raise ValueError("author archive changed")
  author_members = {row["member"]: row for row in author_source_manifest["episodes"] if row["cohort"] == "author"}
  source_hashes = {str(args.protocol.resolve()): sha(args.protocol), str(source_manifest_path.resolve()): sha(source_manifest_path),
    str(source_record_path.resolve()): sha(source_record_path), str(source_tokens_path): source_manifest["tokens_sha256"],
    str(args.archive): author_source_manifest["archive_sha256"], str(args.classifier_metadata): sha(args.classifier_metadata),
    str(Path(__file__).resolve()): sha(__file__), str(HERE / "early_time_cache_data.py"): sha(HERE / "early_time_cache_data.py"),
    str(HERE / "early_time_multiscale.py"): sha(HERE / "early_time_multiscale.py")}
  shadow = load_shadow(args.output_dir)
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.policy.offline.dataset import build_feature
  from katacr.constants.label_list import idx2unit
  from katacr.policy.offline.starformer import TransformerBlock
  runtime = shadow.PolicyRuntime(shadow.DEFAULT_CHECKPOINT_ROOT / shadow.DEFAULT_POLICY_RELATIVE, 3, 3.)
  base = runtime.train_state.params
  base_sha = hashlib.sha256(serialization.to_bytes(base)).hexdigest()
  expected_base = protocol.get("base_sha256", protocol.get("sources", {}).get("base_sha256"))
  if base_sha != expected_base or base_sha != source_manifest["base_sha256"]:
    raise ValueError("original parameters differ from registered protocol/source")
  if args.stage == "full" and pilot["base_sha256"] != base_sha:
    raise ValueError("pilot used a different original model")
  if runtime.config.cnn_mode != "cnn_blocks" or runtime.config.n_block != 6:
    raise ValueError("per-frame independence requires the audited no-BN CNN and six local/global blocks")
  position_key = position_embedding_key(base)
  position = base
  for part in position_key:
    position = position[part]
  position = np.asarray(position)
  template = {"blocks": tuple(base[f"StARBlock_{i}"]["TransformerBlock_1"] for i in range(6)),
    "norm": base["LayerNorm_0"], "heads": {key: base[key] for key in ("Dense_3", "Dense_4", "Dense_5", "Dense_6")},
    "position_embedding": jnp.asarray(position)}
  run = {"stage": args.stage, "base_sha256": base_sha, "source_hashes": source_hashes,
         "selected_source_record_indices": [index for index, _ in selected], "no_optimization": True}
  run_file = args.output_dir / "RUN.json"
  if run_file.exists():
    if json.loads(run_file.read_text()) != run:
      raise ValueError("cannot resume a different protocol/source/implementation")
  else:
    json_new(run_file, run)

  def make_capture(skip_globals):
    def capture(states, actions, rtgs, timesteps):
      found = {}
      def hook(next_fun, aa, kk, context):
        path = context.module.scope.path
        if (context.method_name == "__call__" and len(path) == 2 and path[0].startswith("StARBlock_") and
            path[1] == "TransformerBlock_1"):
          number = int(path[0].split("_")[-1])
          found[number] = aa[0]
          if skip_globals:
            return aa[0]  # Local path is independent; these packed heads are NOT predictions.
        return next_fun(*aa, **kk)
      with nn.intercept_methods(hook):
        heads = runtime.model.apply({"params": base}, states, actions, rtgs, timesteps, train=False)
      if set(found) != set(range(6)):
        raise ValueError("six global input captures are required")
      initial = found[0].reshape(-1, 50, 3, 192)[:, :, 1:] - jnp.asarray(position).reshape(1, 50, 2, 192)
      local = jnp.stack([found[i].reshape(-1, 50, 3, 192)[:, :, 0] for i in range(6)], axis=1)
      return (initial, local) if skip_globals else (initial, local, heads)
    return jax.jit(capture)
  packed_capture, true_capture = make_capture(True), make_capture(False)
  clean_replay = jax.jit(lambda initial, local, last: replay_clean(initial, local, last, template, runtime.config))
  recent_prepare = jax.jit(lambda initial, local, times, last, padding: prepare_recent_stream(initial, local, times, last, padding))
  mask = jnp.tri(150, dtype=jnp.float32)
  for left, right in ((0, 1), (0, 2), (1, 2)):
    mask = mask.at[jnp.arange(50) * 3 + left, jnp.arange(50) * 3 + right].set(1)
  original_last_block = TransformerBlock(n_embd=192, n_head=runtime.config.n_head_global, cfg=runtime.config)
  @jax.jit
  def original_heads(token, last):
    hidden = original_last_block.apply({"params": template["blocks"][5]}, token, mask=mask, train=False)
    hidden = hidden.reshape(-1, 50, 3, 192)[jnp.arange(token.shape[0]), last, 1:]
    hidden = nn.LayerNorm().apply({"params": template["norm"]}, hidden)
    return {name: hidden[:, 0 if i == 0 else 1] @ template["heads"][key]["kernel"]
      for i, (name, key) in enumerate(zip(("slot", "y", "x", "delay"), ("Dense_3", "Dense_4", "Dense_5", "Dense_6")))}
  def features_for(states, previous, indices):
    result = []
    for index in indices:
      state, _ = offline_filter_units(states[index], idx2unit=idx2unit)
      result.append(build_feature(state, previous[index]))
    return result
  def inputs_for(features, game_times, *, rtg=3.):
    n = len(features)
    return ({key: runtime._pad([s[key] for s, a in features], 50) for key in runtime.state_keys},
      {key: runtime._pad([a[key] for s, a in features], 50) for key in runtime.action_keys},
      runtime._pad([np.float32(rtg)] * n, 50),
      runtime._pad([np.int32(min(int(t), runtime.config.max_timestep)) for t in game_times], 50))
  def compare_heads(actual, expected, label):
    error = max(float(np.max(np.abs(np.asarray(actual[key]) - np.asarray(expected[key])))) for key in ("slot", "y", "x", "delay"))
    same = all(np.array_equal(np.argmax(actual[key], -1), np.argmax(expected[key], -1)) for key in ("slot", "y", "x", "delay"))
    if not np.isfinite(error) or error > 2e-4 or not same:
      raise ValueError(f"{label} replay parity failed: error={error}, decoded_same={same}")
    return error

  shared_file = args.cache_dir / "shared.npz"
  shared_receipt = args.output_dir / "shared_receipt.json"
  if shared_receipt.exists():
    item = json.loads(shared_receipt.read_text())
    if sha(shared_file) != item["sha256"]:
      raise ValueError("shared padding/position cache changed")
    with np.load(shared_file, allow_pickle=False) as stored:
      shared = {key: stored[key] for key in stored.files}
  else:
    if shared_file.exists():
      raise FileExistsError("unreceipted shared cache: preserve it and choose a fresh cache directory")
    # Dedicated original all-zero s/a/r/t padding, not a fake real observation.
    zero_state = {"arena": np.zeros((32, 18, 386), np.int32), "arena_mask": np.zeros((32, 18), np.bool_),
                  "cards": np.zeros(5, np.int32), "elixir": np.asarray(0, np.int32)}
    zero_action = {"select": np.asarray(0, np.int32), "pos": np.zeros(2, np.int32)}
    pad_initial, pad_local = jax.device_get(packed_capture(*inputs_for([(zero_state, zero_action)], [0], rtg=0.)))
    shared = {"position_embedding": position, "initial_global_posfree": pad_initial[0, 0], "local_projections": pad_local[0, :, 0]}
    if max(float(np.max(np.abs(pad_initial[0] - shared["initial_global_posfree"]))),
           float(np.max(np.abs(pad_local[0] - shared["local_projections"][:, None])))) > 2e-4:
      raise ValueError("padding local inputs are not independent across computational slots")
    np.savez_compressed(shared_file, **shared)
    json_new(shared_receipt, {"sha256": sha(shared_file), "position_embedding_key": list(position_key),
                             "padding_semantics": "original zero state/action/rtg/timestep, not a real frame"})
  bank_items, window_outputs, parity, coverage = [], {}, [], {}
  needed_author = {episode: group for (cohort, episode), group in groups.items() if cohort == "author"}

  def process_episode(cohort, episode, group, states, plan, source_sha):
    bank_key = hashlib.sha256((cohort + "|" + episode).encode()).hexdigest()[:20]
    receipt_file = args.output_dir / f"shard_{bank_key}.json"
    if receipt_file.exists():
      item = json.loads(receipt_file.read_text())
      if item["source_sha256"] != source_sha or sha(item["npz_file"]) != item["npz_sha256"] or sha(item["metadata_file"]) != item["metadata_sha256"]:
        raise ValueError("completed episode shard changed")
      with np.load(item["npz_file"], allow_pickle=False) as stored:
        bank = {key: stored[key] for key in stored.files}
      metadata = json.loads(Path(item["metadata_file"]).read_text())
    else:
      ids = group["frame_indices"]
      if any(index in plan.get("collision_successors", []) for index in ids):
        raise ValueError("ambiguous actual action collision in required source history")
      initial_parts, local_parts = [], []
      for start in range(0, len(ids), 50):
        batch = ids[start:start + 50]
        features = features_for(states, plan["previous_actions"], batch)
        initial, local = jax.device_get(packed_capture(*inputs_for(features, [states[i]["time"] for i in batch])))
        initial_parts.append(initial[0, :len(batch)])
        local_parts.append(local[0, :, :len(batch)].transpose(1, 0, 2))
      previous = [plan["previous_actions"][index] for index in ids]
      bank = {"frame_indices": np.asarray(ids, np.int32), "initial_global_posfree": np.concatenate(initial_parts),
        "local_projections": np.concatenate(local_parts), "source_times": np.asarray([plan["source_times"][i] for i in ids], np.float64),
        "cards": np.asarray([states[i]["cards"] for i in ids], np.int32),
        "previous_slot": np.asarray([a["card_id"] for a in previous], np.int32),
        "previous_xy": np.asarray([a["xy"] if a["xy"] is not None else [0., 0.] for a in previous], np.float32),
        "previous_xy_known": np.asarray([a["xy"] is not None for a in previous], np.bool_),
        "game_timesteps": np.asarray([states[i]["time"] for i in ids], np.float64)}
      if not np.isfinite(bank["initial_global_posfree"]).all() or not np.isfinite(bank["local_projections"]).all():
        raise ValueError("nonfinite per-frame frozen inputs")
      metadata = {"schema": "katacr.early_time_frame_bank/v1", "event_schema": EVENT_SCHEMA,
        "cohort": cohort, "episode": episode, "events_by_frame": {str(i): event for i, event in plan["events"].items() if i in set(ids)},
        "source_sha256": source_sha, "identity_policy": "pre-action author identity or independently verified BBD source label; never successor slot",
        "packed_inputs_are_compute_slots_not_a_recorded_trajectory": True,
        "packed_heads_discarded": True, "dropout": False, "global_compute_skipped_during_frame_encoding": True}
      # Unique output names preserve any orphan file after a crash; only a
      # complete per-episode receipt is reused on the explicit resume path.
      suffix = uuid.uuid4().hex[:10]
      npz_file = args.cache_dir / f"{bank_key}_{suffix}.npz"
      metadata_file = args.cache_dir / f"{bank_key}_{suffix}.json"
      np.savez_compressed(npz_file, **bank)
      json_new(metadata_file, metadata)
      item = {"bank_key": bank_key, "cohort": cohort, "episode": episode,
        "source_sha256": source_sha, "frame_count": len(ids), "npz_file": str(npz_file.resolve()),
        "npz_sha256": sha(npz_file), "metadata_file": str(metadata_file.resolve()), "metadata_sha256": sha(metadata_file)}
      json_new(receipt_file, item)
    if bank["frame_indices"].tolist() != group["frame_indices"]:
      raise ValueError("resumed frame coverage differs")
    bank_items.append(item)
    for source_index, original in group["windows"]:
      row = copy.deepcopy(original)
      row.update(bank_key=bank_key, source_record_index=source_index, event_schema=EVENT_SCHEMA)
      window = assemble_cached_window(row, bank, shared, metadata)
      initial = window["initial_global_posfree"][None]
      local = window["local_projections"][None]
      last = np.asarray([window["last_position"]], np.int32)
      replay = jax.device_get(clean_replay(initial, local, last))
      reference = jax.device_get(original_heads(last_block_tokens[source_index:source_index + 1], last))
      error = compare_heads(replay, reference, "all-window original cached-full")
      decoded = [int(np.argmax(reference[key])) for key in ("slot", "y", "x", "delay")]
      if decoded != original["original_prediction"]:
        raise ValueError("original cache prediction differs from pinned original logits")
      check = {"source_record_index": source_index, "full_replay_error": error,
               "decoded_identical": True, "actual_steps": row["actual_steps"]}
      if args.stage == "pilot":
        full_features = features_for(states, plan["previous_actions"], row["indices"])
        true_initial, true_local, true_heads = jax.device_get(true_capture(*inputs_for(full_features,
          [states[i]["time"] for i in row["indices"]])))
        full_true = {key: head[:, window["last_position"]] for key, head in zip(("slot", "y", "x", "delay"), true_heads)}
        check["true_full_model_error"] = compare_heads(replay, full_true, "pilot actual complete full")
        n = row["actual_steps"]
        local_error = float(np.max(np.abs(true_local[0, :, :n] - local[0, :, :n])))
        initial_error = float(np.max(np.abs(true_initial[0, :n] - initial[0, :n])))
        if max(local_error, initial_error) > 2e-4:
          raise ValueError("packed-frame independence failed against true complete full-window capture")
        check.update(local_independence_error=local_error, initial_independence_error=initial_error)
        recent = recent_indices(row["indices"], plan["source_times"], min_steps=1)
        recent_features = features_for(states, plan["previous_actions"], recent["indices"])
        _, _, recent_heads = jax.device_get(true_capture(*inputs_for(recent_features,
          [states[i]["time"] for i in recent["indices"]])))
        recent_last = len(recent["indices"]) - 1
        true_recent = {key: head[:, recent_last] for key, head in zip(("slot", "y", "x", "delay"), recent_heads)}
        rearranged = jax.device_get(recent_prepare(initial, local, window["source_times"][None], last,
          {key: jnp.asarray(shared[key]) for key in ("initial_global_posfree", "local_projections")}))
        replay_recent = jax.device_get(clean_replay(rearranged["initial_global_posfree"],
          rearranged["local_projections"], rearranged["last_positions"]))
        if int(rearranged["recent_count"][0]) != len(recent["indices"]):
          raise ValueError("recent rank count differs from actual source-time selection")
        check.update(true_recent_model_error=compare_heads(replay_recent, true_recent, "pilot true recent re-ranked"),
                     recent_actual_steps=len(recent["indices"]), recent_below_four=len(recent["indices"]) < 4)
      key = cohort + ":" + row["split"]
      count = coverage.setdefault(key, {"windows": 0, "actual_observations": 0, "non_native_windows": 0,
        "recent_below_four_windows": 0, "actual_events": 0, "unknown_card_events": 0,
        "confirmed_identity_events": 0, "old_memory_windows": 0, "old_verified_events": 0,
        "old_xy_verified_events": 0, "old_xy_unknown_events": 0})
      e = window["events"]
      anchor = window["source_times"][window["last_position"]]
      old = e["verified"] & (e["source_times"] < anchor - 10. - 1e-9)
      count["windows"] += 1
      count["actual_observations"] += row["actual_steps"]
      count["non_native_windows"] += window["non_native"]
      count["recent_below_four_windows"] += int(sum(bool(t >= anchor - 10. - 1e-9) for t in window["source_times"][:row["actual_steps"]]) < 4)
      count["actual_events"] += int(e["action_event_mask"].sum())
      count["unknown_card_events"] += int((e["action_event_mask"] & ~e["card_identity_known"]).sum())
      count["confirmed_identity_events"] += int(e["verified"].sum())
      count["old_memory_windows"] += bool(old.any())
      count["old_verified_events"] += int(old.sum())
      count["old_xy_verified_events"] += int((old & e["xy_verified"]).sum())
      count["old_xy_unknown_events"] += int((old & ~e["xy_verified"]).sum())
      row.update(action_event_mask=e["action_event_mask"].tolist(), original_prediction=decoded,
                 non_native=window["non_native"], clean_logits_reference="hash_checked_original_last_global_input_cache")
      window_outputs[source_index] = (row, {key: np.asarray(reference[key][0]) for key in ("slot", "y", "x", "delay")})
      parity.append(check)
    print(json.dumps({"episode_cached": episode, "cohort": cohort, "unique_frames": item["frame_count"],
                      "completed_windows": len(window_outputs), "total_windows": len(selected)}), flush=True)

  # One forward-only archive pass avoids repeatedly decompressing all of the
  # multi-gigabyte archive for separately named episodes.
  seen_author = set()
  with tarfile.open(args.archive, "r|gz") as archive:
    for member in archive:
      if member.name not in needed_author:
        continue
      if member.size > 64 * 1024 * 1024 or member.name not in author_members:
        raise ValueError("unexpected required author replay")
      blob = archive.extractfile(member).read()
      source_sha = hashlib.sha256(blob).hexdigest()
      if source_sha != author_members[member.name]["sha256"]:
        raise ValueError("author episode changed")
      data = np.load(io.BytesIO(lzma.decompress(blob)), allow_pickle=True).item()
      process_episode("author", member.name, needed_author[member.name], data["state"], author_source_plan(data, vocabulary), source_sha)
      seen_author.add(member.name)
  if seen_author != set(needed_author):
    raise ValueError("required author source was not found")
  for (cohort, episode), group in groups.items():
    if cohort != "bbd":
      continue
    matching = [(Path(path), digest) for path, digest in source_manifest["source_metadata"]["bbd"]["compiled_source_sha256"].items()
                if Path(path).name == episode + ".npy.xz"]
    if len(matching) != 1 or sha(matching[0][0]) != matching[0][1]:
      raise ValueError("pinned BBD episode differs")
    path, source_sha = matching[0]
    data = np.load(io.BytesIO(lzma.decompress(path.read_bytes())), allow_pickle=True).item()
    process_episode("bbd", episode, group, data["state"], bbd_source_plan(data, vocabulary), source_sha)
    source_hashes[str(path)] = source_sha
  if len(window_outputs) != len(selected):
    raise ValueError("cache omitted real input windows")
  rows = [window_outputs[index][0] for index, _ in selected]
  clean_file = args.cache_dir / "window_clean_outputs.npz"
  np.savez_compressed(clean_file, **{key: np.stack([window_outputs[index][1][key] for index, _ in selected])
                                  for key in ("slot", "y", "x", "delay")})
  records_file = args.output_dir / "records.json"
  json_new(records_file, rows)
  if hashlib.sha256(serialization.to_bytes(base)).hexdigest() != base_sha:
    raise ValueError("original model mutated")
  if any(sha(path) != expected for path, expected in source_hashes.items()):
    raise ValueError("source/protocol/implementation changed during encoding")
  report = {"stage": args.stage, "parity_passed": True, "phone_used": False, "optimization_started": False,
    "quality_metrics_computed": False, "sealed_test_quality_read": False, "base_sha256": base_sha,
    "windows": len(rows), "unique_source_frames": sum(item["frame_count"] for item in bank_items),
    "frame_latent_bytes_per_frame": 6144, "coverage": coverage, "checks": parity,
    "clock_rank_preflight": clock_report,
    "seconds_elapsed": time.monotonic() - started, "max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    "position_embedding_key": list(position_key), "source_hashes": source_hashes}
  report_file = args.output_dir / ("pilot_report.json" if args.stage == "pilot" else "cache_validation.json")
  json_new(report_file, report)
  manifest = {"schema": "katacr.early_time_frame_cache/v1", "stage": args.stage, "base_sha256": base_sha,
    "source_experiment": str(args.source_experiment.resolve()), "author_archive": str(args.archive.resolve()),
    "classifier_metadata": str(args.classifier_metadata.resolve()),
    "records_file": str(records_file.resolve()), "records_sha256": sha(records_file),
    "shared_file": str(shared_file.resolve()), "shared_sha256": sha(shared_file),
    "clean_outputs_file": str(clean_file.resolve()), "clean_outputs_sha256": sha(clean_file),
    "shards": bank_items, "source_hashes": source_hashes, "validation_report": str(report_file.resolve()),
    "validation_report_sha256": sha(report_file), "windows": len(rows),
    "unique_source_frames": report["unique_source_frames"], "optimization_authorized_by_this_builder": False}
  json_new(args.output_dir / "manifest.json", manifest)
  print(json.dumps({"completed": True, "stage": args.stage, "manifest": str(args.output_dir / "manifest.json"),
    "windows": len(rows), "unique_frames": report["unique_source_frames"], "parity_passed": True,
    "seconds_elapsed": report["seconds_elapsed"], "quality_metrics_computed": False}), flush=True)


if __name__ == "__main__":
  main()
