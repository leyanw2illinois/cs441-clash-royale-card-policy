#!/usr/bin/env python3
"""Offline equivalence/latency benchmark; never imports a device controller."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from policy_prefix_adapter import clone_prefix_model, prefix_bucket, slice_prefix_inputs


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--source-root", type=Path, default=Path("/Users/leyanwang/tools/KataCR"))
  parser.add_argument("--checkpoints-root", type=Path,
                      default=Path("/Users/leyanwang/tools/KataCR-mac-checkpoints"))
  parser.add_argument("--epoch", type=int, default=3)
  parser.add_argument("--histories", type=int, nargs="+", default=[2, 4, 8])
  parser.add_argument("--samples", type=int, default=10)
  parser.add_argument("--seeds", type=int, nargs="+", default=[441])
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  if not 1 <= args.samples <= 50:
    raise ValueError("samples must be in [1, 50]")
  os.environ["JAX_PLATFORMS"] = "cpu"
  os.environ["JAX_PLATFORM_NAME"] = "cpu"
  os.environ["CUDA_VISIBLE_DEVICES"] = ""
  sys.path.insert(0, str(args.source_root))

  import jax
  import flax.linen as nn
  import numpy as np
  from training_camp_shadow import DEFAULT_POLICY_RELATIVE, PolicyRuntime, enforce_shadow_environment

  enforce_shadow_environment()
  runtime = PolicyRuntime(args.checkpoints_root / DEFAULT_POLICY_RELATIVE, args.epoch, 3.0)
  original_embed = nn.Embed
  cfg = runtime.config
  prefix_model = clone_prefix_model(runtime.model)
  assert nn.Embed is original_embed

  @jax.jit
  def prefix_forward(params, states, actions, rtgs, timesteps):
    return prefix_model.apply({"params": params}, states, actions, rtgs, timesteps, train=False)

  def evaluate(fn, inputs):
    started = time.perf_counter()
    heads = jax.device_get(fn(runtime.train_state.params, *inputs))
    return heads, (time.perf_counter() - started) * 1000

  records = []
  for seed in args.seeds:
    rng = np.random.default_rng(seed)
    # Rich, finite input with sparse units, varied sides, bar crops, cards,
    # previous actions, rewards, and time.  No future real step is removed.
    arena = rng.integers(0, 256,
      (1, runtime.n_step, 32, 18, 2 + 2*cfg.n_bar_size), dtype=np.int32)
    arena[..., 0] = rng.integers(0, cfg.n_unit+1, arena.shape[:-1])
    arena[..., 1] = rng.choice([-1, 1], arena.shape[:-1])
    mask = rng.random(arena.shape[:-1]) < 0.025
    arena[~mask] = 0
    original = (
      {"arena": arena, "arena_mask": mask,
       "cards": rng.integers(0, cfg.n_cards, (1, runtime.n_step, 5), dtype=np.int32),
       "elixir": rng.integers(0, cfg.n_elixir+1, (1, runtime.n_step), dtype=np.int32)},
      {"select": rng.integers(0, 5, (1, runtime.n_step), dtype=np.int32),
       "pos": np.stack((rng.integers(0, 32, (1, runtime.n_step)),
                        rng.integers(0, 18, (1, runtime.n_step))), axis=-1).astype(np.int32)},
      rng.uniform(1, 5, (1, runtime.n_step)).astype(np.float32),
      np.arange(runtime.n_step, dtype=np.int32).reshape(1, -1),
    )
    for history in args.histories:
      bucket = prefix_bucket(history, runtime.n_step)
      states, actions, rtgs, timesteps = original
      full_inputs = ({key: value.copy() for key, value in states.items()},
                     {key: value.copy() for key, value in actions.items()},
                     rtgs.copy(), timesteps.copy())
      for value in [*full_inputs[0].values(), *full_inputs[1].values(),
                    full_inputs[2], full_inputs[3]]:
        value[:, history:] = 0
      short_inputs = slice_prefix_inputs(*full_inputs, bucket)
      full, full_first_ms = evaluate(runtime._forward, full_inputs)
      short, short_first_ms = evaluate(prefix_forward, short_inputs)
      heads = {}
      for name, long_head, short_head in zip(("select", "y", "x", "delay"), full, short):
        left, right = long_head[:, :history], short_head[:, :history]
        delta = np.abs(left - right)
        heads[name] = {
          "max_abs_error_all_real_steps": float(delta.max()),
          "allclose_atol_0_0002_rtol_0_00002": bool(np.allclose(left, right, atol=2e-4, rtol=2e-5)),
          "all_real_step_argmax_equal": bool(np.array_equal(left.argmax(-1), right.argmax(-1))),
          "last_real_step_full_argmax": int(left[0, -1].argmax()),
          "last_real_step_prefix_argmax": int(right[0, -1].argmax()),
          "last_real_step_full_logits": left[0, -1].tolist(),
          "last_real_step_prefix_logits": right[0, -1].tolist(),
        }
      durations = {"full": [], "prefix": []}
      # Interleave to reduce unfair thermal/load ordering.
      for index in range(args.samples):
        order = (("full", runtime._forward, full_inputs), ("prefix", prefix_forward, short_inputs))
        if index % 2:
          order = order[::-1]
        for name, fn, inputs in order:
          _, ms = evaluate(fn, inputs)
          durations[name].append(ms)
      timing = {name: {"p50_ms": float(np.median(values)),
                       "p95_ms": float(np.percentile(values, 95)),
                       "max_ms": max(values), "samples_ms": values}
                for name, values in durations.items()}
      record = {"seed": seed, "history_steps": history, "bucket_steps": bucket,
                "first_full_call_ms": full_first_ms, "first_prefix_call_ms": short_first_ms,
                "heads": heads, "warm_timing": timing,
                "speedup_p50": timing["full"]["p50_ms"] / timing["prefix"]["p50_ms"]}
      records.append(record)
      print(json.dumps({key: record[key] for key in ("seed", "history_steps", "bucket_steps", "speedup_p50")} |
                       {"warm_p50_ms": {name: value["p50_ms"] for name, value in timing.items()},
                        "head_max_errors": {name: value["max_abs_error_all_real_steps"] for name, value in heads.items()}},
                       sort_keys=True), flush=True)
  source_file = args.source_root / "katacr/policy/offline/starformer.py"
  result = {
    "schema": "katacr.policy_prefix_equivalence/v1", "offline_only": True,
    "original_n_step": runtime.n_step, "positional_embedding_rows": 2*runtime.n_step,
    "author_source_sha256": hashlib.sha256(source_file.read_bytes()).hexdigest(),
    "checkpoint": str(args.checkpoints_root / DEFAULT_POLICY_RELATIVE / f"{args.epoch:03d}"),
    "jax_version": jax.__version__, "devices": [str(value) for value in jax.devices()],
    "flax_embed_unmodified": nn.Embed is original_embed,
    "all_heads_equivalent": all(head["allclose_atol_0_0002_rtol_0_00002"] and
                                head["all_real_step_argmax_equal"]
                                for record in records for head in record["heads"].values()),
    "records": records,
    "limitations": ["Synthetic offline inputs, not a live tactical-quality test.",
                    "Bucket-specific JIT compilation must finish before live capture.",
                    "No speed benefit once history reaches the original 50 steps.",
                    "Float32 reduction order may differ slightly; bitwise equivalence is not asserted."],
  }
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(result, indent=2) + "\n")
  print(json.dumps({"all_heads_equivalent": result["all_heads_equivalent"],
                    "output": str(args.output)}), flush=True)


if __name__ == "__main__":
  main()
