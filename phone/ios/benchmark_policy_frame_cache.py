#!/usr/bin/env python3
"""Offline complete-window frame-cache equivalence and latency evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from policy_frame_cache_adapter import PolicyFrameCache


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--source-root", type=Path, default=Path("/Users/leyanwang/tools/KataCR"))
  parser.add_argument("--checkpoints-root", type=Path, default=Path("/Users/leyanwang/tools/KataCR-mac-checkpoints"))
  parser.add_argument("--epoch", type=int, default=3)
  parser.add_argument("--seeds", type=int, nargs="+", default=[441, 117])
  parser.add_argument("--samples", type=int, default=10)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  if args.output.exists():
    raise FileExistsError(f"output already exists; choose a new evidence file: {args.output}")
  if not 1 <= args.samples <= 50:
    raise ValueError("samples must be between 1 and 50")
  os.environ["JAX_PLATFORMS"] = "cpu"
  os.environ["JAX_PLATFORM_NAME"] = "cpu"
  os.environ["CUDA_VISIBLE_DEVICES"] = ""
  sys.path.insert(0, str(args.source_root))
  import jax
  import numpy as np
  from training_camp_shadow import PolicyRuntime, DEFAULT_POLICY_RELATIVE
  runtime = PolicyRuntime(args.checkpoints_root / DEFAULT_POLICY_RELATIVE, args.epoch, 3.0)
  cfg = runtime.config
  cache = PolicyFrameCache(runtime.model, runtime.train_state.params)
  params = runtime.train_state.params

  def parameter_sha256():
    digest = hashlib.sha256()
    for path, leaf in jax.tree_util.tree_flatten_with_path(params)[0]:
      value = np.asarray(jax.device_get(leaf))
      digest.update(str(path).encode())
      digest.update(str(value.shape).encode())
      digest.update(value.dtype.str.encode())
      digest.update(value.tobytes())
    return digest.hexdigest()
  parameters_before = parameter_sha256()

  def evaluate(forward, inputs):
    started = time.perf_counter()
    heads = jax.device_get(forward(params, *inputs))
    return heads, (time.perf_counter()-started)*1000

  def clone(inputs):
    s, a, r, t = inputs
    return ({k: v.copy() for k, v in s.items()}, {k: v.copy() for k, v in a.items()}, r.copy(), t.copy())

  records = []
  for seed in args.seeds:
    rng = np.random.default_rng(seed)
    arena = rng.integers(0, 256, (1, runtime.n_step, 32, 18, 2+2*cfg.n_bar_size), dtype=np.int32)
    arena[..., 0] = rng.integers(0, cfg.n_unit+1, arena.shape[:-1])
    arena[..., 1] = rng.choice([-1, 1], arena.shape[:-1])
    mask = rng.random(arena.shape[:-1]) < .025
    arena[~mask] = 0
    inputs = (
      {"arena": arena, "arena_mask": mask,
       "cards": rng.integers(0, cfg.n_cards, (1, runtime.n_step, 5), dtype=np.int32),
       "elixir": rng.integers(0, cfg.n_elixir+1, (1, runtime.n_step), dtype=np.int32)},
      {"select": rng.integers(0, 5, (1, runtime.n_step), dtype=np.int32),
       "pos": np.stack((rng.integers(0, 32, (1, runtime.n_step)), rng.integers(0, 18, (1, runtime.n_step))), axis=-1).astype(np.int32)},
      rng.uniform(1, 5, (1, runtime.n_step)).astype(np.float32),
      np.arange(runtime.n_step, dtype=np.int32).reshape(1, -1))
    cache.reset()
    prewarm = cache.prewarm(params, *inputs)
    # Evaluate full rich history first, then changes that must invalidate
    # individual entries rather than wrongly reusing previous observations.
    cases = [("full_rich_window", clone(inputs))]
    repaired = clone(inputs)
    repaired[1]["select"][:, 17] = (repaired[1]["select"][:, 17]+1) % 5
    cases.append(("previous_action_repaired", repaired))
    updated = clone(repaired)
    updated[2][:, -1] += .5
    updated[0]["elixir"][:, -1] = (updated[0]["elixir"][:, -1]+1) % 11
    cases.append(("latest_state_and_rtg_changed", updated))
    shifted = tuple({k: np.roll(v, -1, axis=1) for k, v in group.items()} for group in updated[:2]) + tuple(np.roll(v, -1, axis=1) for v in updated[2:])
    shifted[0]["cards"][:, -1, 0] = (shifted[0]["cards"][:, -1, 0]+1) % cfg.n_cards
    shifted[3][:, -1] = 50
    cases.append(("window_shifted_with_new_frame", shifted))
    for case_name, case_inputs in cases:
      full, first_full_ms = evaluate(runtime._forward, case_inputs)
      cached, first_cached_ms = evaluate(cache.forward, case_inputs)
      first_metadata = dict(cache.last_metadata)
      heads = {}
      for name, left, right in zip(("select", "y", "x", "delay"), full, cached):
        heads[name] = {"max_abs_error_all_steps": float(np.abs(left-right).max()),
          "allclose_atol_0_0002_rtol_0_00002": bool(np.allclose(left, right, atol=2e-4, rtol=2e-5)),
          "all_step_argmax_equal": bool(np.array_equal(left.argmax(-1), right.argmax(-1))),
          "last_step_full_argmax": int(left[0, -1].argmax()),
          "last_step_cached_argmax": int(right[0, -1].argmax())}
      samples = {"full": [], "cached": []}
      for sample in range(args.samples):
        order = (("full", runtime._forward), ("cached", cache.forward))
        if sample % 2:
          order = order[::-1]
        for name, forward in order:
          _, elapsed = evaluate(forward, case_inputs)
          samples[name].append(elapsed)
      timing = {name: {"p50_ms": float(np.median(values)), "p95_ms": float(np.percentile(values, 95)),
                       "max_ms": max(values), "samples_ms": values} for name, values in samples.items()}
      record = {"seed": seed, "case": case_name, "history_steps": runtime.n_step,
                "prewarm": prewarm, "first_full_ms": first_full_ms, "first_cached_ms": first_cached_ms,
                "first_cache_metadata": first_metadata, "heads": heads, "warm_timing": timing,
                "speedup_p50": timing["full"]["p50_ms"]/timing["cached"]["p50_ms"]}
      records.append(record)
      print(json.dumps({"seed": seed, "case": case_name, "first_cache": first_metadata,
        "p50_ms": {k: v["p50_ms"] for k, v in timing.items()},
        "max_errors": {k: v["max_abs_error_all_steps"] for k, v in heads.items()}}, sort_keys=True), flush=True)

    # Exercise repeated streaming decisions: every sample changes the latest
    # complete frame, so the measured cache path has 49 hits and one miss.
    streaming = clone(shifted)
    samples = {"full": [], "cached": []}
    stream_heads = []
    stream_metadata = []
    for sample in range(args.samples):
      streaming[2][:, -1] += .03125
      outputs = {}
      order = (("full", runtime._forward), ("cached", cache.forward))
      if sample % 2:
        order = order[::-1]
      for name, forward in order:
        outputs[name], elapsed = evaluate(forward, streaming)
        samples[name].append(elapsed)
      stream_metadata.append(dict(cache.last_metadata))
      stream_heads.append({name: {"max_abs_error_all_steps": float(np.abs(left-right).max()),
        "allclose_atol_0_0002_rtol_0_00002": bool(np.allclose(left, right, atol=2e-4, rtol=2e-5)),
        "all_step_argmax_equal": bool(np.array_equal(left.argmax(-1), right.argmax(-1)))}
        for name, left, right in zip(("select", "y", "x", "delay"), outputs["full"], outputs["cached"])})
    timing = {name: {"p50_ms": float(np.median(values)), "p95_ms": float(np.percentile(values, 95)),
                     "max_ms": max(values), "samples_ms": values} for name, values in samples.items()}
    records.append({"seed": seed, "case": "streaming_latest_frame_changes_every_sample", "history_steps": runtime.n_step,
      "heads": {name: {"max_abs_error_all_steps": max(row[name]["max_abs_error_all_steps"] for row in stream_heads),
        "allclose_atol_0_0002_rtol_0_00002": all(row[name]["allclose_atol_0_0002_rtol_0_00002"] for row in stream_heads),
        "all_step_argmax_equal": all(row[name]["all_step_argmax_equal"] for row in stream_heads)}
        for name in ("select", "y", "x", "delay")}, "cache_samples": stream_metadata,
      "warm_timing": timing, "speedup_p50": timing["full"]["p50_ms"]/timing["cached"]["p50_ms"]})
    print(json.dumps({"seed": seed, "case": "streaming_latest_frame_changes_every_sample",
      "p50_ms": {k: v["p50_ms"] for k, v in timing.items()},
      "all_samples_one_new_encoded_frame": all(v["cache_misses"] == 1 for v in stream_metadata)}, sort_keys=True), flush=True)

    # Match runtime padding semantics without discarding any observed frame.
    # Comparisons include padded-head logits too, not only the decision step.
    for real_steps in (1, 2, 3, 8, 16, 32, 49):
      padded = clone(inputs)
      for value in [*padded[0].values(), *padded[1].values(), padded[2], padded[3]]:
        value[:, real_steps:] = 0
      full, full_ms = evaluate(runtime._forward, padded)
      cached, cached_ms = evaluate(cache.forward, padded)
      heads = {name: {"max_abs_error_all_steps": float(np.abs(left-right).max()),
        "allclose_atol_0_0002_rtol_0_00002": bool(np.allclose(left, right, atol=2e-4, rtol=2e-5)),
        "all_step_argmax_equal": bool(np.array_equal(left.argmax(-1), right.argmax(-1)))}
        for name, left, right in zip(("select", "y", "x", "delay"), full, cached)}
      records.append({"seed": seed, "case": "padded_real_history", "history_steps": real_steps,
        "forward_steps": runtime.n_step, "heads": heads, "full_ms": full_ms,
        "cached_ms": cached_ms, "cache_metadata": dict(cache.last_metadata)})
      print(json.dumps({"seed": seed, "case": "padded_real_history", "history_steps": real_steps,
        "max_errors": {k: v["max_abs_error_all_steps"] for k, v in heads.items()}}, sort_keys=True), flush=True)

  result = {"schema": "katacr.policy_frame_cache_equivalence/v1", "offline_only": True,
    "author_source_sha256": hashlib.sha256((args.source_root / "katacr/policy/offline/starformer.py").read_bytes()).hexdigest(),
    "checkpoint": str(args.checkpoints_root / DEFAULT_POLICY_RELATIVE / f"{args.epoch:03d}"),
    "jax_version": jax.__version__, "devices": [str(v) for v in jax.devices()],
    "original_history_steps": runtime.n_step, "original_local_blocks": cfg.n_block,
    "original_dtype": "float32", "records": records,
    "parameters_before_sha256": parameters_before,
    "parameters_after_sha256": parameter_sha256(),
    "all_heads_equivalent": all(v["allclose_atol_0_0002_rtol_0_00002"] and v["all_step_argmax_equal"] for r in records for v in r["heads"].values()),
    "limitations": ["Offline synthetic inputs do not prove live tactical quality.",
                    "Complete input hashing and canonical global inference remain in timed path.",
                    "Initial rich-history encoding is expensive and therefore completed in prewarm before live capture.",
                    "No unchanged float32 weight or real history is removed; exact bitwise logits are not asserted."]}
  result["parameters_unchanged"] = result["parameters_before_sha256"] == result["parameters_after_sha256"]
  args.output.parent.mkdir(parents=True, exist_ok=True)
  with args.output.open("x", encoding="utf-8") as output:
    output.write(json.dumps(result, indent=2)+"\n")
  print(json.dumps({"all_heads_equivalent": result["all_heads_equivalent"], "output": str(args.output)}), flush=True)
  if not result["all_heads_equivalent"] or not result["parameters_unchanged"]:
    raise SystemExit(2)


if __name__ == "__main__":
  main()
