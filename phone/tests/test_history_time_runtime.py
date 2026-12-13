import copy
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ios"))
import jax
import jax.numpy as jnp
import numpy as np

from cadence_runtime_adapter import CadenceRuntimeAdapter
from history_time_runtime import HistoryTimeRuntime
from tests.test_cadence_runtime_adapter import MockFullModel, MockRuntime


class TestHistoryTimeRuntime(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.model = MockFullModel()
    states = {"arena": jnp.zeros((1, 50, 3, 192)), "cards": jnp.zeros((1, 50, 5), jnp.int32),
              "elixir": jnp.zeros((1, 50), jnp.int32)}
    actions = {"select": jnp.zeros((1, 50), jnp.int32), "pos": jnp.zeros((1, 50, 2), jnp.int32)}
    cls.params = cls.model.init(jax.random.PRNGKey(1), states, actions, jnp.zeros((1, 50)),
                                jnp.zeros((1, 50), jnp.int32), train=False)["params"]

  def runtime(self, policy="full50", encoding="real", *, interval=.7, count=55, adapter=None):
    runtime = MockRuntime(self.model, self.params)
    wrapped = HistoryTimeRuntime(runtime, adapter, context_policy=policy, time_encoding=encoding)
    for index in range(count):
      state = {"value": index + 1., "cards": [0, 1, 2, 3, 4], "elixir": 9, "time": 0}
      action = {"card_id": 2, "xy": [9, 23]} if index == 42 else {"card_id": 0, "xy": None}
      wrapped.add_observation(state, action, 0., 100 + index * interval)
    return runtime, wrapped

  def test_all_four_cells_separate_context_from_added_physical_time(self):
    rows = {}
    for policy in ("full50", "10s_preferred"):
      for encoding in ("real", "neutral"):
        with self.subTest(policy=policy, encoding=encoding):
          runtime, wrapped = self.runtime(policy, encoding)
          before = copy.deepcopy((runtime.states, runtime.actions, runtime.rtgs, runtime.timesteps))
          result = wrapped.suggest()
          meta = result["metadata"]
          rows[policy, encoding] = meta
          self.assertEqual(meta["context_policy"], policy)
          self.assertEqual(meta["time_encoding"], encoding)
          self.assertEqual(meta["input_window_indices"], list(range(5 if policy == "full50" else 40, 55)))
          self.assertAlmostEqual(meta["span_seconds"], 34.3 if policy == "full50" else 9.8)
          self.assertTrue(meta["non_native"])
          self.assertEqual(meta["added_physical_time_features"], encoding == "real")
          self.assertTrue(meta["validity_feature_preserved"])
          self.assertTrue(meta["original_backbone_timestep_retained"])
          self.assertTrue(meta["same_adapter_weights_do_not_establish_quality_eligibility"])
          self.assertFalse(meta["histories_modified"])
          for original, actual in zip(before[:2], (runtime.states, runtime.actions)):
            for key in original:
              np.testing.assert_array_equal(original[key], actual[key])
          np.testing.assert_array_equal(before[2], runtime.rtgs)
          np.testing.assert_array_equal(before[3], runtime.timesteps)
          self.assertEqual(len(runtime.timesteps), 55)
    for policy in ("full50", "10s_preferred"):
      real = np.asarray(rows[policy, "real"]["time_features"])
      neutral = np.asarray(rows[policy, "neutral"]["time_features"])
      np.testing.assert_array_equal(real[:, 2], neutral[:, 2])
      self.assertTrue(np.any(real[:, :2] > 0))
      self.assertEqual(np.count_nonzero(neutral[:, :2]), 0)
      n = rows[policy, "neutral"]["actual_steps"]
      np.testing.assert_array_equal(neutral[:n, 2], np.ones(n))
      np.testing.assert_array_equal(neutral[n:, 2], np.zeros(50-n))
      self.assertEqual(rows[policy, "real"]["delta_seconds"], rows[policy, "neutral"]["delta_seconds"])
      self.assertEqual(rows[policy, "real"]["age_seconds"], rows[policy, "neutral"]["age_seconds"])

  def test_neutral_still_sends_real_non_native_gate_and_keeps_valid_column(self):
    _, wrapped = self.runtime(encoding="neutral", count=4, adapter={"same_weights": 1})
    captured = {}
    def base_predict(self, *args, **kwargs):
      captured.update(kwargs)
      return {"decoded": {key: np.array([0]) for key in ("slot", "x", "y", "delay")}, "metadata": {}}
    with patch.object(CadenceRuntimeAdapter, "predict_inputs", base_predict):
      result = wrapped.suggest()
    self.assertTrue(captured["non_native"])
    self.assertTrue(captured["enable_residual"])
    self.assertEqual(np.count_nonzero(captured["time_features"][..., :2]), 0)
    np.testing.assert_array_equal(captured["time_features"][0, :4, 2], np.ones(4))
    self.assertFalse(result["metadata"]["time_projection_wholly_disabled"])

  def test_native_exact_gate_uses_original_model_in_both_time_modes(self):
    results = []
    for encoding in ("real", "neutral"):
      runtime, wrapped = self.runtime(encoding=encoding, interval=.2, count=6, adapter={"same_weights": 1})
      result = wrapped.suggest()
      results.append([result[key] for key in ("slot", "y", "x", "delay")])
      self.assertFalse(result["metadata"]["non_native"])
      self.assertFalse(result["metadata"]["residual_enabled"])
      self.assertEqual(result["metadata"]["mode"], "original_native")
      self.assertIsNone(wrapped._capture_forward)
      self.assertIs(runtime.train_state.params, self.params)
    self.assertEqual(results[0], results[1])

  def test_ten_second_fallback_and_short_full_history_disable_residual(self):
    for policy in ("full50", "10s_preferred"):
      _, wrapped = self.runtime(policy, "neutral", interval=7, count=3, adapter={"same_weights": 1})
      result = wrapped.suggest()
      meta = result["metadata"]
      self.assertEqual(meta["input_window_indices"], [0, 1, 2])
      self.assertEqual(meta["span_seconds"], 14)
      self.assertFalse(meta["residual_enabled"])
      self.assertEqual(meta["fallback_to_original_full_history"], policy == "10s_preferred")
      self.assertTrue(meta["residual_disabled_for_short_history"])
      self.assertIsNotNone(meta["fallback_reason"])

  def test_unknown_or_replayed_capture_clock_never_uses_integer_game_time(self):
    runtime, wrapped = self.runtime(count=1)
    args = ({"value": 1., "cards": [0, 1, 2, 3, 4], "elixir": 9, "time": 999},
            {"card_id": 0, "xy": None}, 0.)
    with self.assertRaisesRegex(ValueError, "increasing"):
      wrapped.add_observation(*args, 100.)
    self.assertEqual(len(runtime.timesteps), 1)
    with self.assertRaises(ValueError):
      wrapped.suggest()
    wrapped.reset_episode()
    with self.assertRaisesRegex(ValueError, "unknown"):
      wrapped.add_observation(*args, None)
    self.assertEqual(len(runtime.timesteps), 0)

  def test_low_level_neutralization_does_not_modify_caller_features(self):
    _, wrapped = self.runtime(encoding="neutral", count=4)
    inputs = wrapped._inputs_for([0, 1, 2, 3])
    source = np.ones((1, 50, 3), np.float32)
    source[:, 4:] = 0
    original = source.copy()
    seen = {}
    def base_predict(self, *args, **kwargs):
      seen.update(kwargs)
      return {"outputs": {}, "decoded": {}, "metadata": {}}
    with patch.object(CadenceRuntimeAdapter, "predict_inputs", base_predict):
      result = wrapped.predict_inputs(*inputs, last_position=3, time_features=source,
          hand_cards=np.array([[1, 2, 3, 4]]), non_native=True)
    np.testing.assert_array_equal(source, original)
    np.testing.assert_array_equal(seen["time_features"][..., 2], original[..., 2])
    self.assertEqual(np.count_nonzero(seen["time_features"][..., :2]), 0)
    self.assertFalse(result["metadata"]["context_policy_applied_by_wrapper"])
    self.assertIsNone(result["metadata"]["delta_seconds"])

  def test_configuration_must_be_explicit_known_values(self):
    runtime, _ = self.runtime(count=0)
    for policy, encoding in (("bad", "real"), ("full50", "zero_all")):
      with self.subTest(policy=policy, encoding=encoding), self.assertRaises(ValueError):
        HistoryTimeRuntime(runtime, context_policy=policy, time_encoding=encoding)
    self.assertEqual(len(runtime.timesteps), 0)

  def test_neutral_does_not_sanitize_unknown_physical_features_before_validation(self):
    runtime, wrapped = self.runtime(encoding="neutral", count=4)
    inputs = wrapped._inputs_for([0, 1, 2, 3])
    features = np.zeros((1, 50, 3), np.float32)
    features[0, 3, 0] = np.nan
    with self.assertRaisesRegex(ValueError, "finite"):
      wrapped.predict_inputs(*inputs, last_position=3, time_features=features,
                            hand_cards=np.array([[1, 2, 3, 4]]), non_native=True)
    self.assertEqual(runtime.forward_calls, [])


if __name__ == "__main__":
  unittest.main()
