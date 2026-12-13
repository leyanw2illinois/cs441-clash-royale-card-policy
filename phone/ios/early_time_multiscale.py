"""Frozen six-global-block replay with timing-only, zero-output adaptation.

No CNN/local backward graph, phone I/O, threshold forcing or invented events.
The clean stream retains original slot/x/y/delay.  Only a zero-initialized new
delay head consumes the early-time auxiliary stream.  Split memory reads real
recent frames (re-ranked with original positional embeddings) and explicit old
verified played-card events, NEVER old arena/local/rotation-hand summaries.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import flax.linen as nn
import jax
import jax.numpy as jnp


WIDTH, STEPS, BLOCKS = 192, 50, 6
ARMS = ("early_time", "early_time_split_memory")
CLOCK_EPS = 1e-9


def _require_double_clocks():
  # Caller sets JAX_ENABLE_X64=1 before importing JAX; do not silently mutate
  # process-global precision settings inside a reusable model module.
  if not jax.config.jax_enable_x64:
    raise ValueError("real source/event clocks require JAX_ENABLE_X64=1 before importing JAX")


def initialize_early_time(seed: int = 20261015, *, arm: str = "early_time") -> dict[str, Any]:
  if arm not in ARMS or type(seed) is not int or not 0 <= seed < 2**32:
    raise ValueError("known arm and uint32 seed required")
  params = {"time_projection": jnp.zeros((3, WIDTH), jnp.float32),
            "delay_projection": jnp.zeros((WIDTH, 21), jnp.float32)}
  if arm == "early_time_split_memory":
    keys = jax.random.split(jax.random.PRNGKey(seed), 4)
    for key, name, shape in zip(keys,
      ("event_card_embedding", "event_key", "event_value", "event_query"),
      ((11, 16), (20, 32), (20, WIDTH), (WIDTH, 32))):
      params[name] = jax.random.normal(key, shape, jnp.float32) * .02
  return params


def _shape(value, expected, name):
  if tuple(value.shape) != tuple(expected):
    raise ValueError(f"{name} must have shape {expected}, got {value.shape}")


def _mask():
  mask = jnp.tri(STEPS * 3, dtype=jnp.float32)
  start = jnp.arange(STEPS) * 3
  mask = mask.at[start, start + 1].set(1)
  mask = mask.at[start, start + 2].set(1)
  return mask.at[start + 1, start + 2].set(1)


def _validate_latents(initial, local, last):
  if initial.ndim != 4:
    raise ValueError("initial_global_posfree must be rank four")
  batch = initial.shape[0]
  _shape(initial, (batch, STEPS, 2, WIDTH), "initial_global_posfree")
  _shape(local, (batch, BLOCKS, STEPS, WIDTH), "local_projections")
  _shape(last, (batch,), "last_positions")
  if not jnp.issubdtype(last.dtype, jnp.integer):
    raise ValueError("last_positions must be integer")
  if initial.dtype != jnp.float32 or local.dtype != jnp.float32:
    raise ValueError("neural frame caches must remain float32; clocks alone use float64")
  valid = (last >= 0) & (last < STEPS)
  valid &= jnp.all(jnp.isfinite(initial), axis=(1, 2, 3))
  valid &= jnp.all(jnp.isfinite(local), axis=(1, 2, 3))
  return batch, valid


def _replay(base_template, initial, local, cfg, first_time_delta=None):
  from katacr.policy.offline.starformer import TransformerBlock
  if cfg.n_embd_global != WIDTH or len(base_template["blocks"]) != BLOCKS:
    raise ValueError("original six 192-wide global blocks required")
  frozen = jax.tree_util.tree_map(jax.lax.stop_gradient, base_template)
  position = jnp.asarray(frozen["position_embedding"])
  _shape(position, (STEPS * 2, WIDTH), "position_embedding")
  if position.dtype != jnp.float32:
    raise ValueError("original neural position embeddings must remain float32")
  xg = initial + position.reshape(1, STEPS, 2, WIDTH)
  module = TransformerBlock(n_embd=WIDTH, n_head=cfg.n_head_global, cfg=cfg)
  for index in range(BLOCKS):
    tokens = jnp.concatenate((local[:, index, :, None, :], xg), axis=2)
    if index == 0 and first_time_delta is not None:
      tokens = tokens + first_time_delta[:, :, None, :]
    out = module.apply({"params": frozen["blocks"][index]},
                       tokens.reshape(-1, STEPS * 3, WIDTH), mask=_mask(), train=False)
    xg = out.reshape(-1, STEPS, 3, WIDTH)[:, :, 1:, :]
  return nn.LayerNorm().apply({"params": frozen["norm"]}, xg)


def replay_clean(initial_global_posfree, local_projections, last_positions, base_template, cfg):
  """Replay the original global stream; cache arrays contain no global rank.

  base_template={blocks: sequence6, norm, heads:{Dense_3..6},
  position_embedding:(100,192)}.  Inputs are B×50×2×192, B×6×50×192,
  last(B).  Outputs include original slot/y/x/delay and the two current hiddens.
  Dedicated original zero-input padding must already be present in these arrays.
  """
  initial, local, last = map(jnp.asarray, (initial_global_posfree, local_projections, last_positions))
  batch, valid = _validate_latents(initial, local, last)
  features = _replay(base_template, initial, local, cfg)
  current = features[jnp.arange(batch), jnp.clip(last, 0, STEPS - 1)]
  current = jnp.where(valid[:, None, None], current, jnp.nan)
  frozen_heads = jax.tree_util.tree_map(jax.lax.stop_gradient, base_template["heads"])
  result = {}
  for name, key, size, token in (("slot", "Dense_3", 4, 0), ("y", "Dense_4", 32, 1),
                               ("x", "Dense_5", 18, 1), ("delay", "Dense_6", 21, 1)):
    _shape(frozen_heads[key]["kernel"], (WIDTH, size), key)
    result[name] = current[:, token] @ frozen_heads[key]["kernel"]
  result.update(card_hidden=current[:, 0], arena_hidden=current[:, 1])
  return result


def _timing(source_times, last):
  _require_double_clocks()
  source_times = jnp.asarray(source_times, jnp.float64)
  batch = source_times.shape[0]
  _shape(source_times, (batch, STEPS), "source_times")
  real = jnp.arange(STEPS)[None] <= last[:, None]
  delta = jnp.concatenate((jnp.zeros((batch, 1), source_times.dtype), jnp.diff(source_times, axis=1)), axis=1)
  current = source_times[jnp.arange(batch), jnp.clip(last, 0, STEPS - 1)]
  valid = jnp.all(~real | (jnp.isfinite(source_times) & (source_times >= 0)), axis=1)
  valid &= jnp.all(~(real & (jnp.arange(STEPS)[None] > 0)) | (delta > 0), axis=1)
  age = current[:, None] - source_times
  features = jnp.stack((jnp.log1p(jnp.maximum(delta, 0) / .2),
                        jnp.log1p(jnp.maximum(age, 0)), jnp.ones_like(source_times)), axis=-1)
  features = jnp.where(real[:, :, None], features, 0)
  non_native = jnp.any(real & (jnp.arange(STEPS)[None] > 0) & (delta > .21), axis=1)
  return features, real, current, valid, non_native


def prepare_recent_stream(initial_global_posfree, local_projections, source_times, last_positions, padding):
  """Gather true <=10s rows into new ranks, with dedicated original pad latents.

  Returned latents remain POS-FREE; replay_clean/_replay adds the original
  positional rows at their NEW ranks.  Old contextual global tokens may not be
  supplied here: only independent pre-first-global/per-layer-local caches.
  """
  _require_double_clocks()
  initial, local, last = map(jnp.asarray, (initial_global_posfree, local_projections, last_positions))
  times = jnp.asarray(source_times, jnp.float64)
  batch, latent_valid = _validate_latents(initial, local, last)
  _, real, current, clock_valid, _ = _timing(times, last)
  pad_initial = jnp.asarray(padding["initial_global_posfree"])
  pad_local = jnp.asarray(padding["local_projections"])
  _shape(pad_initial, (2, WIDTH), "padding.initial_global_posfree")
  _shape(pad_local, (BLOCKS, WIDTH), "padding.local_projections")
  if pad_initial.dtype != jnp.float32 or pad_local.dtype != jnp.float32:
    raise ValueError("dedicated neural padding must remain float32")
  keep = real & (times >= current[:, None] - 10. - CLOCK_EPS)
  count = jnp.sum(keep, axis=1).astype(jnp.int32)
  ranks = jnp.arange(STEPS)[None]
  order = jnp.argsort(jnp.where(keep, ranks, ranks + STEPS), axis=1, stable=True)
  output_real = ranks < count[:, None]
  selected_initial = jnp.take_along_axis(initial, order[:, :, None, None], axis=1)
  selected_local = jnp.take_along_axis(local, order[:, None, :, None], axis=2)
  selected_times = jnp.take_along_axis(times, order, axis=1)
  selected_initial = jnp.where(output_real[:, :, None, None], selected_initial, pad_initial[None, None])
  selected_local = jnp.where(output_real[:, None, :, None], selected_local, pad_local[None, :, None])
  selected_times = jnp.where(output_real, selected_times, 0)
  new_last = jnp.maximum(count - 1, 0)
  timing, _, _, _, _ = _timing(selected_times, new_last)
  valid = latent_valid & clock_valid & jnp.all(jnp.isfinite(pad_initial)) & jnp.all(jnp.isfinite(pad_local))
  return {"initial_global_posfree": selected_initial, "local_projections": selected_local,
          "source_times": selected_times, "last_positions": new_last,
          "time_features": timing, "recent_count": count,
          "recent_indices": jnp.where(output_real, order, -1), "input_valid": valid}


def _old_event_memory(params, arena, current, events):
  _require_double_clocks()
  current = jnp.asarray(current, jnp.float64)
  batch = arena.shape[0]
  required = ("card_ids", "xy", "xy_verified", "source_times", "confirmation_times", "verified")
  if events is None or any(key not in events for key in required):
    raise ValueError("explicit played-card/time/corroboration/XY-mask event fields required")
  ids, xy, xy_valid, times, confirmed, verified = (jnp.asarray(events[key]) for key in required)
  times, confirmed = jnp.asarray(times, jnp.float64), jnp.asarray(confirmed, jnp.float64)
  if ids.ndim != 2 or not jnp.issubdtype(ids.dtype, jnp.integer):
    raise ValueError("event card_ids must be integer BxE")
  count = ids.shape[1]
  for name, value, shape in (("card_ids", ids, (batch, count)), ("xy", xy, (batch, count, 2)),
      ("xy_verified", xy_valid, (batch, count)), ("source_times", times, (batch, count)),
      ("confirmation_times", confirmed, (batch, count)), ("verified", verified, (batch, count))):
    _shape(value, shape, "events." + name)
  if count == 0:
    return jnp.zeros_like(arena), jnp.zeros((batch, 0), arena.dtype), jnp.zeros((batch, 0), bool), jnp.ones((batch,), bool)
  verified, xy_valid = verified.astype(bool), xy_valid.astype(bool)
  finite_time = jnp.isfinite(times) & jnp.isfinite(confirmed)
  available = verified & finite_time & (times < current[:, None]) & (confirmed <= current[:, None] + CLOCK_EPS)
  bad_time = verified & (~finite_time | (times < 0) | (confirmed < 0) |
                         ((confirmed <= current[:, None] + CLOCK_EPS) & (confirmed < times - CLOCK_EPS)))
  known_id = (ids >= 0) & (ids < 11) & (ids != 1)  # Original vocabulary ID1 is empty, never a played card.
  known_xy = jnp.all(jnp.isfinite(xy), axis=-1) & (xy[..., 0] >= 0) & (xy[..., 0] < 18) & (xy[..., 1] >= 0) & (xy[..., 1] < 32)
  valid = ~jnp.any(bad_time | (available & ~known_id) | (available & xy_valid & ~known_xy), axis=1)
  age = current[:, None] - times
  old = available & known_id & (age > 10. + CLOCK_EPS)
  embedding = params["event_card_embedding"][jnp.clip(ids, 0, 10)]
  safe_xy = jnp.where((old & xy_valid)[:, :, None], xy / jnp.array([17., 31.]), 0)
  safe_age = jnp.where(old, jnp.log1p(jnp.maximum(age, 0)), 0)
  features = jnp.concatenate((embedding, safe_xy, safe_age[:, :, None], (old & xy_valid)[:, :, None]), axis=-1)
  features = jnp.where(old[:, :, None], features, 0).astype(embedding.dtype)
  key, value = features @ params["event_key"], jnp.tanh(features @ params["event_value"])
  query = arena @ params["event_query"]
  score = jnp.einsum("bd,bed->be", query, key) / math.sqrt(32)
  attention = jax.nn.softmax(jnp.where(old, score, -1e9), axis=-1)
  attention = jnp.where(old, attention, 0)
  attention /= jnp.maximum(attention.sum(axis=-1, keepdims=True), 1.)
  return jnp.sum(attention[:, :, None] * value, axis=1), attention, old, valid


def forward_early_time(
  params: Mapping[str, Any], base_template, initial_global_posfree, local_projections,
  last_positions, source_times, events, padding, non_native_mask, cfg, *,
  arm: str = "early_time", clean_outputs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
  """Timing-only adaptation; event XY is x/y, source clocks are episode-relative.

  The optional clean_outputs(slot/y/x/delay) is a TRAINING-ONLY externally
  SHA-pinned original-output cache, not an alternate baseline or permission to
  pass adapted heads.  Full integration must independently call replay_clean.
  """
  if arm not in ARMS:
    raise ValueError("unknown arm")
  _require_double_clocks()
  expected = {"time_projection": (3, WIDTH), "delay_projection": (WIDTH, 21)}
  if arm == "early_time_split_memory":
    expected.update(event_card_embedding=(11, 16), event_key=(20, 32),
                    event_value=(20, WIDTH), event_query=(WIDTH, 32))
  if set(params) != set(expected):
    raise ValueError("new parameter tree does not match arm")
  for name, shape in expected.items():
    _shape(params[name], shape, name)
    if params[name].dtype != jnp.float32:
      raise ValueError("new neural parameters must remain float32")
  initial, local, last, requested = map(jnp.asarray,
    (initial_global_posfree, local_projections, last_positions, non_native_mask))
  times = jnp.asarray(source_times, jnp.float64)
  batch, valid = _validate_latents(initial, local, last)
  _shape(requested, (batch,), "non_native_mask")
  full_timing, _, current, clock_valid, actual_non_native = _timing(times, last)
  valid &= clock_valid
  clean = replay_clean(initial, local, last, base_template, cfg) if clean_outputs is None else {
    key: jax.lax.stop_gradient(jnp.asarray(clean_outputs[key])) for key in ("slot", "y", "x", "delay")}
  for name, width in (("slot", 4), ("y", 32), ("x", 18), ("delay", 21)):
    _shape(clean[name], (batch, width), "clean_outputs." + name)
    valid &= jnp.all(jnp.isfinite(clean[name]), axis=1)
  recent = prepare_recent_stream(initial, local, times, last, padding)
  valid &= recent["input_valid"]
  if arm == "early_time_split_memory":
    aux_initial, aux_local, aux_last = (recent[key] for key in ("initial_global_posfree", "local_projections", "last_positions"))
    time_features = recent["time_features"]
  else:
    aux_initial, aux_local, aux_last, time_features = initial, local, last, full_timing
  delta = time_features.astype(params["time_projection"].dtype) @ params["time_projection"]
  aux = _replay(base_template, aux_initial, aux_local, cfg, first_time_delta=delta)
  arena = aux[jnp.arange(batch), jnp.clip(aux_last, 0, STEPS - 1), 1]
  if arm == "early_time_split_memory":
    memory, attention, old_mask, event_valid = _old_event_memory(params, arena, current, events)
    valid &= event_valid
  else:
    memory, attention, old_mask = jnp.zeros_like(arena), jnp.zeros((batch, 0), arena.dtype), jnp.zeros((batch, 0), bool)
  # Matched safety/coverage across BOTH arms.  These keys also stay excluded
  # from both optimization arms, rather than being silently dropped at eval.
  enabled = requested.astype(bool) & actual_non_native & valid & (recent["recent_count"] >= 4)
  residual = (arena + memory) @ params["delay_projection"]
  residual = jnp.where(enabled[:, None], residual, 0)
  result = {key: jnp.where(valid[:, None], clean[key], jnp.nan) for key in ("slot", "y", "x")}
  result["delay"] = jnp.where(valid[:, None], clean["delay"] + residual, jnp.nan)
  result.update(clean_delay=clean["delay"], delay_residual=residual,
    auxiliary_arena_hidden=arena, old_event_attention=attention, old_event_mask=old_mask,
    old_event_count=jnp.sum(old_mask, axis=-1), recent_count=recent["recent_count"], recent_indices=recent["recent_indices"],
    residual_enabled=enabled, fallback_to_clean=recent["recent_count"] < 4,
    fallback_reason_code=jnp.where(recent["recent_count"] < 4, 1, 0),  # 1=fewer than4 recent real rows.
    input_valid=valid, actual_non_native=actual_non_native,
    clean_outputs_external=jnp.asarray(clean_outputs is not None))
  return result


def decode_early_time(outputs):
  """Always original independent slot/x/y decode; nonfinite rows become -1."""
  decoded = {key: jnp.argmax(outputs[key], axis=-1) for key in ("slot", "y", "x", "delay")}
  valid = jnp.ones_like(decoded["slot"], bool)
  for key in decoded:
    valid &= jnp.all(jnp.isfinite(outputs[key]), axis=-1)
  return {key: jnp.where(valid, value, -1) for key, value in decoded.items()}
