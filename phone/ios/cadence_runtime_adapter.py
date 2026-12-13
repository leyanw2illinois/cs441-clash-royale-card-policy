"""Explicit offline wrapper of an existing full PolicyRuntime; no phone I/O.

Only the caller's real capture clock is accepted.  Existing runtime history,
RTGs, integer game timesteps and verified previous-action positions are never
rewritten.  This is not a live deployment or a claim of faster perception.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np


class CadenceRuntimeAdapter:
  """Choose a real <=10-second suffix, then optionally apply trained residuals.

  The runtime may already contain history for low-level ``predict_inputs``
  verification.  ``suggest`` requires an explicit capture clock for every row
  of its original last-50 window; missing clocks never fall back to game time.
  Passing ``adapter_params=None`` enables context-only inference, not training.
  """

  def __init__(self, runtime: Any, adapter_params: Mapping[str, Any] | None = None):
    if int(runtime.n_step) != 50 or int(runtime.max_delay) != 20:
      raise ValueError("cadence adapter requires original n_step=50, max_delay=20")
    self.runtime = runtime
    self.adapter_params = adapter_params
    self._expected_count = len(runtime.timesteps)
    self._capture_clocks: dict[int, float] = {}
    self._invalid_reason: str | None = None
    self._capture_forward = None
    self._adapter_forward = None
    self._check_histories()

  def _reject(self, reason: str) -> None:
    self._invalid_reason = self._invalid_reason or reason
    raise ValueError(self._invalid_reason)

  def _check_histories(self) -> int:
    if self._invalid_reason is not None:
      raise ValueError(self._invalid_reason)
    count = len(self.runtime.timesteps)
    lengths = [len(self.runtime.rtgs)]
    lengths += [len(self.runtime.states[key]) for key in self.runtime.state_keys]
    lengths += [len(self.runtime.actions[key]) for key in self.runtime.action_keys]
    if count != self._expected_count or any(length != count for length in lengths):
      self._reject("runtime_history_mutated_outside_wrapper_or_unaligned")
    return count

  def reset_episode(self) -> None:
    self.runtime.reset_episode()
    self._expected_count = 0
    self._capture_clocks.clear()
    self._invalid_reason = None
    self._check_histories()

  def add_observation(
    self, state: Mapping[str, Any], observed_action: Mapping[str, Any], reward: Any,
    captured_monotonic_s: float,
  ) -> int:
    """Delegate actual observation/action/reward unchanged; attach real clock.

    ``observed_action`` must already be independently confirmed by the caller.
    A suggestion or successful HTTP acknowledgement is not an observed action.
    """
    count = self._check_histories()
    if (isinstance(captured_monotonic_s, (bool, np.bool_)) or
        not isinstance(captured_monotonic_s, (int, float, np.number))):
      self._reject("capture_clock_unknown_or_non_numeric")
    captured = float(captured_monotonic_s)
    if not math.isfinite(captured) or captured < 0:
      self._reject("capture_clock_unknown_or_non_finite")
    if self._capture_clocks and captured <= self._capture_clocks[max(self._capture_clocks)]:
      self._reject("capture_clock_not_strictly_increasing")
    try:
      index = self.runtime.add_observation(state, observed_action, reward)
    except Exception:
      if len(self.runtime.timesteps) != count:
        self._invalid_reason = "runtime_partially_appended_failed_observation"
      raise
    self._expected_count = count + 1
    self._check_histories()
    if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)) or int(index) != count:
      self._reject("runtime_returned_non_absolute_observation_index")
    self._capture_clocks[count] = captured
    return count

  def _inputs_for(self, indices: list[int]) -> tuple[Any, Any, Any, Any]:
    runtime = self.runtime
    return (
      {key: runtime._pad([runtime.states[key][index] for index in indices], 50)
       for key in runtime.state_keys},
      {key: runtime._pad([runtime.actions[key][index] for index in indices], 50)
       for key in runtime.action_keys},
      runtime._pad([runtime.rtgs[index] for index in indices], 50),
      runtime._pad([runtime.timesteps[index] for index in indices], 50),
    )

  def suggest(self) -> dict[str, Any]:
    count = self._check_histories()
    if count == 0:
      raise ValueError("policy history is empty")
    full = list(range(max(0, count - 50), count))
    if any(index not in self._capture_clocks for index in full):
      self._reject("capture_clock_missing_for_original_history")
    anchor_time = self._capture_clocks[full[-1]]
    recent = [index for index in full if self._capture_clocks[index] >= anchor_time - 10.0 - 1e-9]
    fallback = len(recent) < 4
    indices = full if fallback else recent
    times = np.asarray([self._capture_clocks[index] for index in indices], np.float64)
    delta = np.r_[0., np.diff(times)]
    age = times[-1] - times
    time_features = np.zeros((1, 50, 3), np.float32)
    time_features[0, :len(indices)] = np.stack((np.log1p(delta / .2), np.log1p(age), np.ones(len(times))), -1)
    non_native = bool(np.any(delta[1:] > .21))
    inputs = self._inputs_for(indices)
    cards = np.asarray(inputs[0]["cards"])
    if cards.shape != (1, 50, 5):
      self._reject("current_real_card_feature_has_wrong_shape")
    prediction = self.predict_inputs(
      *inputs, last_position=len(indices) - 1, time_features=time_features,
      hand_cards=cards[:, len(indices) - 1, 1:], non_native=non_native,
      enable_residual=not fallback,
    )
    metadata = {
      **prediction["metadata"], "input_window_indices": indices,
      "original_last50_indices": full, "actual_steps": len(indices),
      "span_seconds": float(age[0]), "delta_seconds": delta.tolist(),
      "age_seconds": age.tolist(), "capture_monotonic_s": times.tolist(),
      "clock": "caller_supplied_real_capture_monotonic_not_integer_game_time",
      "fallback_to_original_full_history": fallback,
      "fallback_reason": "fewer_than_four_real_observations_in_recent_10s" if fallback else None,
      "non_native": non_native, "histories_modified": False,
    }
    return {key: int(np.asarray(value)[0]) for key, value in prediction["decoded"].items()} | {"metadata": metadata}

  def _template(self) -> dict[str, Any]:
    base = self.runtime.train_state.params
    return {"block": base["StARBlock_5"]["TransformerBlock_1"], "norm": base["LayerNorm_0"],
            "heads": {key: base[key] for key in ("Dense_3", "Dense_4", "Dense_5", "Dense_6")}}

  def _compiled_capture(self):
    if self._capture_forward is None:
      import flax.linen as nn
      import jax
      model = self.runtime.model

      def capture(params, states, actions, rtgs, timesteps):
        captured = []

        def intercept(next_fun, args, kwargs, context):
          if context.method_name == "__call__" and context.module.scope.path == ("StARBlock_5", "TransformerBlock_1"):
            captured.append(args[0])
          return next_fun(*args, **kwargs)

        with nn.intercept_methods(intercept):
          heads = model.apply({"params": params}, states, actions, rtgs, timesteps, train=False)
        if len(captured) != 1:
          raise ValueError("full_model_last_global_block_capture_ambiguous_or_missing")
        return captured[0], heads

      self._capture_forward = jax.jit(capture)
    return self._capture_forward

  def predict_inputs(
    self, states: Mapping[str, Any], actions: Mapping[str, Any], rtgs: Any, timesteps: Any,
    *, last_position: Any, time_features: Any, hand_cards: Any, non_native: Any,
    enable_residual: bool = True,
  ) -> dict[str, Any]:
    """Low-level full-model verification on explicitly supplied real inputs.

    Batch input shape is B×50.  This bypasses capture-clock/window construction;
    its caller is responsible for causal, correctly aligned arrays.  Time
    features are explicit array arguments to JIT, never closed Python history.
    Returned ``outputs`` are numpy logits and ``decoded`` contains zero-based
    slot/x/y/delay arrays.  Invalid/unknown inputs fail, not best-guess fallback.
    """
    if self._invalid_reason is not None:
      raise ValueError(self._invalid_reason)
    import jax
    import jax.numpy as jnp
    try:
      from cadence_action_adapter import decode_heads, forward_adapter
    except ModuleNotFoundError as exc:
      if exc.name != "cadence_action_adapter":
        raise
      from ios.cadence_action_adapter import decode_heads, forward_adapter

    timestep_array = np.asarray(timesteps)
    if timestep_array.ndim != 2 or timestep_array.shape[1] != 50:
      raise ValueError("timesteps must be Bx50")
    batch = timestep_array.shape[0]
    last = np.asarray(last_position)
    if last.ndim == 0:
      last = np.full((batch,), last, dtype=last.dtype)
    mask = np.asarray(non_native, np.bool_)
    if mask.ndim == 0:
      mask = np.full((batch,), mask, np.bool_)
    tf, hand = np.asarray(time_features), np.asarray(hand_cards)
    if (last.shape != (batch,) or not np.issubdtype(last.dtype, np.integer) or
        np.any(last < 0) or np.any(last >= 50) or mask.shape != (batch,) or
        tf.shape != (batch, 50, 3) or not np.isfinite(tf).all() or
        hand.shape != (batch, 4) or not np.issubdtype(hand.dtype, np.integer) or
        np.any(hand < 0) or np.any(hand >= 11)):
      raise ValueError("invalid last position, time features, hand cards or cadence mask")
    for group in (states, actions):
      if any(np.asarray(value).shape[:2] != (batch, 50) for value in group.values()):
        raise ValueError("state/action features must share Bx50 leading dimensions")
    if np.asarray(rtgs).shape != (batch, 50):
      raise ValueError("RTGs must share Bx50 dimensions")
    residual = bool(enable_residual and self.adapter_params is not None and np.any(mask))
    if residual:
      tokens, _ = self._compiled_capture()(self.runtime.train_state.params, states, actions, rtgs, timesteps)
      if self._adapter_forward is None:
        # Only immutable cfg/template are closed; time features and clock-derived
        # mask are explicit arguments on every inference, including after JIT.
        template, cfg = self._template(), self.runtime.config
        self._adapter_forward = jax.jit(lambda adapter, token, lp, timing, cards, gate:
          forward_adapter(adapter, template, token, lp, timing, cards, gate, cfg))
      outputs = self._adapter_forward(self.adapter_params, tokens, last, tf, hand, mask)
      decode_mask = mask
      mode = "trained_cadence_residual"
    else:
      heads = jax.device_get(self.runtime._forward(self.runtime.train_state.params, states, actions, rtgs, timesteps))
      if not isinstance(heads, (list, tuple)) or len(heads) != 4:
        raise ValueError("original full model must return four heads")
      selected = []
      for value, width in zip(heads, (4, 32, 18, 21)):
        array = np.asarray(value)
        if array.shape != (batch, 50, width):
          raise ValueError("original full model head shape mismatch")
        selected.append(array[np.arange(batch), last])
      slot, y, x, delay = selected
      joint = y[:, None, :, None] + x[:, None, None, :]
      outputs = {"slot": slot, "legacy_y": y, "legacy_x": x, "delay": delay,
                 "joint": np.broadcast_to(joint, (batch, 4, 32, 18))}
      decode_mask = np.zeros((batch,), np.bool_)
      mode = "original_native" if not np.any(mask) else "context_only_original_heads"
    outputs = jax.device_get(outputs)
    if any(not np.isfinite(np.asarray(value)).all() for value in outputs.values()):
      raise ValueError("non_finite_full_model_or_adapter_output")
    decoded = jax.device_get(decode_heads(outputs, jnp.asarray(decode_mask)))
    if any(np.any(np.asarray(value) < 0) for value in decoded.values()):
      raise ValueError("adapter_decode_rejected_input")
    return {"outputs": outputs, "decoded": decoded,
            "metadata": {"mode": mode, "residual_enabled": residual,
                         "adapter_supplied": self.adapter_params is not None,
                         "full_original_model_used": True, "forward_steps": 50,
                         "last_positions": last.tolist(), "phone_used": False}}
