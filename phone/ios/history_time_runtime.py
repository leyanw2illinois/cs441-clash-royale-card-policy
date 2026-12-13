"""Explicit offline history/time ablation wrapper; never connects to a phone.

The two independent switches are the history context policy and ADDED physical
time features.  ``neutral`` removes only delta/age columns: the actual valid /
padding column remains, as do the original backbone's game-timestep inputs.
Therefore neutral does NOT mean "a model with no time information" or a wholly
disabled time projection.  Identical adapter weights across cells do not make
any cell quality-eligible; validation and full-model consistency remain external.

All original, sealed runtime/adapter modules are reused without modification.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

try:
  from cadence_runtime_adapter import CadenceRuntimeAdapter
except ModuleNotFoundError as exc:
  if exc.name != "cadence_runtime_adapter":
    raise
  from ios.cadence_runtime_adapter import CadenceRuntimeAdapter


CONTEXT_POLICIES = ("full50", "10s_preferred")
TIME_ENCODINGS = ("real", "neutral")


class HistoryTimeRuntime(CadenceRuntimeAdapter):
  """Original last-50 or preferred 10s, with real or validity-only new timing.

  The inherited add_observation requires caller-supplied, finite, strictly
  increasing real capture clocks, and delegates observed actions unchanged.
  Game seconds never substitute for unknown capture times.  History arrays
  and action-feedback absolute indices are neither removed nor rewritten.
  """

  def __init__(
    self, runtime: Any, adapter_params: Mapping[str, Any] | None = None, *,
    context_policy: str = "full50", time_encoding: str = "real",
  ):
    if context_policy not in CONTEXT_POLICIES or time_encoding not in TIME_ENCODINGS:
      raise ValueError("explicit context_policy full50/10s_preferred and time_encoding real/neutral required")
    self.context_policy = context_policy
    self.time_encoding = time_encoding
    super().__init__(runtime, adapter_params)

  def _encoding_metadata(self) -> dict[str, Any]:
    real = self.time_encoding == "real"
    return {
      "context_policy": self.context_policy, "time_encoding": self.time_encoding,
      "added_physical_time_features": real,
      "disabled_time_features": [] if real else ["log1p_delta_over_0.2s", "log1p_observation_age_s"],
      "validity_feature_preserved": True,
      "original_backbone_timestep_retained": True,
      "time_projection_wholly_disabled": False,
      "quality_eligibility": "not_determined_by_runtime_wrapper",
      "same_adapter_weights_do_not_establish_quality_eligibility": True,
    }

  def predict_inputs(
    self, states: Mapping[str, Any], actions: Mapping[str, Any], rtgs: Any, timesteps: Any,
    *, last_position: Any, time_features: Any, hand_cards: Any, non_native: Any,
    enable_residual: bool = True,
  ) -> dict[str, Any]:
    """Reuse the full-original-model verifier with explicit timing arrays.

    The caller chooses the low-level input window; context_policy is only a
    recorded label here.  Use suggest() to apply it to actual runtime history.
    non_native remains the REAL clock gate even when new physical features are
    neutralized.  The caller's input array is never modified in-place.
    """
    supplied = np.asarray(time_features)
    if supplied.ndim != 3 or supplied.shape[-2:] != (50, 3) or not np.isfinite(supplied).all():
      raise ValueError("time_features must be finite with shape (B,50,3)")
    timing = supplied.copy()
    if self.time_encoding == "neutral":
      timing[..., :2] = 0
    result = super().predict_inputs(
      states, actions, rtgs, timesteps, last_position=last_position,
      time_features=timing, hand_cards=hand_cards, non_native=non_native,
      enable_residual=enable_residual,
    )
    result["metadata"] = {
      **result["metadata"], **self._encoding_metadata(),
      "context_policy_applied_by_wrapper": False,
      "delta_seconds": None, "age_seconds": None,
      "clock": "low_level_explicit_arrays_caller_responsible_for_causal_real_clock",
    }
    return result

  def suggest(self) -> dict[str, Any]:
    count = self._check_histories()
    if count == 0:
      raise ValueError("policy history is empty")
    full = list(range(max(0, count - 50), count))
    if any(index not in self._capture_clocks for index in full):
      self._reject("capture_clock_missing_for_original_history")
    anchor = self._capture_clocks[full[-1]]
    recent = [index for index in full if self._capture_clocks[index] >= anchor - 10.0 - 1e-9]
    trim_fallback = self.context_policy == "10s_preferred" and len(recent) < 4
    indices = full if self.context_policy == "full50" or trim_fallback else recent
    short_history = len(indices) < 4
    # Keep actual real time even in neutral metadata; only added model input
    # columns are neutralized.  Native exact-gating is independent of the switch.
    clocks = np.asarray([self._capture_clocks[index] for index in indices], np.float64)
    delta = np.r_[0., np.diff(clocks)]
    age = clocks[-1] - clocks
    tf = np.zeros((1, 50, 3), np.float32)
    tf[0, :len(indices)] = np.stack((np.log1p(delta / .2), np.log1p(age), np.ones(len(indices))), -1)
    if self.time_encoding == "neutral":
      tf[..., :2] = 0
    non_native = bool(np.any(delta[1:] > .21))
    inputs = self._inputs_for(indices)
    cards = np.asarray(inputs[0]["cards"])
    if cards.shape != (1, 50, 5):
      self._reject("current_real_card_feature_has_wrong_shape")
    prediction = self.predict_inputs(
      *inputs, last_position=len(indices) - 1, time_features=tf,
      hand_cards=cards[:, len(indices) - 1, 1:], non_native=non_native,
      enable_residual=not trim_fallback and not short_history,
    )
    fallback_reason = ("fewer_than_four_real_observations_in_recent_10s" if trim_fallback else
                       "fewer_than_four_total_real_observations" if short_history else None)
    metadata = {
      **prediction["metadata"], "context_policy_applied_by_wrapper": True,
      "input_window_indices": indices, "original_last50_indices": full,
      "actual_steps": len(indices), "span_seconds": float(age[0]),
      "delta_seconds": delta.tolist(), "age_seconds": age.tolist(),
      "capture_monotonic_s": clocks.tolist(), "time_features": tf[0].tolist(),
      "clock": "caller_supplied_real_capture_monotonic_not_integer_game_time",
      "non_native": non_native,
      "fallback_to_original_full_history": trim_fallback,
      "residual_disabled_for_short_history": short_history,
      "fallback_reason": fallback_reason, "histories_modified": False,
    }
    return {key: int(np.asarray(value)[0]) for key, value in prediction["decoded"].items()} | {"metadata": metadata}
