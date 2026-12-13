import copy
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ios"))
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from cadence_runtime_adapter import CadenceRuntimeAdapter


class MockGlobalBlock(nn.Module):
  @nn.compact
  def __call__(self, tokens):
    return tokens * self.param("scale", nn.initializers.ones, ())


class MockStarBlock(nn.Module):
  @nn.compact
  def __call__(self, tokens):
    return MockGlobalBlock(name="TransformerBlock_1")(tokens)


class MockFullModel(nn.Module):
  @nn.compact
  def __call__(self, states, actions, rtgs, timesteps, train=False):
    batch = states["arena"].shape[0]
    tokens = states["arena"].reshape(batch, 150, 192)
    output = MockStarBlock(name="StARBlock_5")(tokens).reshape(batch, 50, 3, 192)[:, :, 1:, :]
    output = nn.LayerNorm(name="LayerNorm_0")(output)
    return tuple(nn.Dense(width, use_bias=False, name=name)(output[:, :, 0 if index == 0 else 1])
                 for index, (name, width) in enumerate(zip(("Dense_3", "Dense_4", "Dense_5", "Dense_6"), (4, 32, 18, 21))))


class MockRuntime:
  state_keys = ("arena", "cards", "elixir")
  action_keys = ("select", "pos")
  n_step, max_delay = 50, 20

  def __init__(self, model, params):
    self.model = model
    self.train_state = types.SimpleNamespace(params=params)
    self.config = types.SimpleNamespace(n_embd_global=192, n_head_global=8)
    self.forward_calls = []
    self.delegated = []
    self.reset_episode()

  def reset_episode(self):
    self.states = {key: [] for key in self.state_keys}
    self.actions = {key: [] for key in self.action_keys}
    self.rtgs, self.timesteps = [], []

  @staticmethod
  def _pad(values, target):
    array = np.stack(values[-target:])[None]
    padding = [(0, 0)] * array.ndim
    padding[1] = (0, target - array.shape[1])
    return np.pad(array, padding)

  def add_observation(self, state, action, reward):
    self.delegated.append((state, action, reward))
    self.states["arena"].append(np.full((3, 192), state["value"], np.float32))
    self.states["cards"].append(np.asarray(state["cards"], np.int32))
    self.states["elixir"].append(np.int32(state["elixir"]))
    self.actions["select"].append(np.int32(action["card_id"]))
    self.actions["pos"].append(np.asarray(action["xy"] if action["xy"] is not None else [0, -1], np.int32))
    self.rtgs.append(np.float32(reward))
    self.timesteps.append(np.int32(state["time"]))
    return len(self.timesteps) - 1

  def _forward(self, params, *inputs):
    self.forward_calls.append(copy.deepcopy(inputs))
    return self.model.apply({"params": params}, *inputs, train=False)


def mock_adapter(adapter, template, tokens, last, timing, hand, gate, cfg):
  """A timed residual stand-in: verifies wrapper capture/JIT argument plumbing."""
  batch = tokens.shape[0]
  marker = timing[jnp.arange(batch), last, 0] + jnp.mean(tokens, (1, 2))
  return {"slot": jnp.zeros((batch, 4)), "legacy_y": jnp.zeros((batch, 32)),
          "legacy_x": jnp.zeros((batch, 18)), "joint": jnp.zeros((batch, 4, 32, 18)),
          "delay": jnp.zeros((batch, 21)).at[:, 5].set(marker)}


class TestCadenceRuntimeAdapter(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.model = MockFullModel()
    states = {"arena": jnp.zeros((1, 50, 3, 192)), "cards": jnp.zeros((1, 50, 5), jnp.int32),
              "elixir": jnp.zeros((1, 50), jnp.int32)}
    actions = {"select": jnp.zeros((1, 50), jnp.int32), "pos": jnp.zeros((1, 50, 2), jnp.int32)}
    cls.params = cls.model.init(jax.random.PRNGKey(1), states, actions, jnp.zeros((1, 50)),
                                jnp.zeros((1, 50), jnp.int32), train=False)["params"]

  def setUp(self):
    self.runtime = MockRuntime(self.model, self.params)
    self.wrapper = CadenceRuntimeAdapter(self.runtime)

  def add(self, clock, *, value=1., action=None, reward=0.):
    state = {"value": value, "cards": [0, 1, 2, 3, 4], "elixir": 9, "time": 0}
    action = {"card_id": 0, "xy": None} if action is None else action
    self.wrapper.add_observation(state, action, reward, clock)
    return state, action

  def test_context_window_keeps_real_action_indices_and_does_not_rewrite_history(self):
    for index in range(55):
      self.add(100 + index * .7, value=index,
               action={"card_id": 2, "xy": [9, 23]} if index == 42 else None)
    before = copy.deepcopy((self.runtime.states, self.runtime.actions, self.runtime.rtgs, self.runtime.timesteps))
    result = self.wrapper.suggest()
    metadata = result["metadata"]
    self.assertEqual(metadata["original_last50_indices"], list(range(5, 55)))
    self.assertEqual(metadata["input_window_indices"], list(range(40, 55)))
    self.assertAlmostEqual(metadata["span_seconds"], 9.8)
    self.assertEqual(metadata["mode"], "context_only_original_heads")
    inputs = self.runtime.forward_calls[-1]
    np.testing.assert_array_equal(inputs[1]["select"][0, :15], [0, 0, 2] + [0] * 12)
    self.assertEqual(len(self.runtime.timesteps), 55)
    for old_group, group in zip(before[:2], (self.runtime.states, self.runtime.actions)):
      for key in group:
        np.testing.assert_array_equal(old_group[key], group[key])
    np.testing.assert_array_equal(before[2], self.runtime.rtgs)
    np.testing.assert_array_equal(before[3], self.runtime.timesteps)

  def test_native_uses_original_full_forward_even_with_adapter_supplied(self):
    self.wrapper = CadenceRuntimeAdapter(self.runtime, {"mock_weight": 1})
    for index in range(6):
      self.add(100 + index * .2)
    result = self.wrapper.suggest()
    self.assertEqual(result["metadata"]["mode"], "original_native")
    self.assertFalse(result["metadata"]["residual_enabled"])
    self.assertIsNone(self.wrapper._capture_forward)
    self.assertEqual(len(self.runtime.forward_calls), 1)

  def test_short_physical_history_falls_back_full_and_disables_residual(self):
    self.wrapper = CadenceRuntimeAdapter(self.runtime, {"mock_weight": 1})
    for clock in (100, 107, 114):
      self.add(clock)
    result = self.wrapper.suggest()
    meta = result["metadata"]
    self.assertTrue(meta["fallback_to_original_full_history"])
    self.assertEqual(meta["input_window_indices"], [0, 1, 2])
    self.assertFalse(meta["residual_enabled"])
    self.assertIsNotNone(meta["fallback_reason"])
    self.assertEqual(meta["span_seconds"], 14)

  def test_capture_clock_unknown_replayed_or_external_reset_fails_closed(self):
    for bad in (None, True, np.nan, np.inf, -1):
      with self.subTest(bad=bad):
        self.setUp()
        with self.assertRaises(ValueError):
          self.add(bad)
        self.assertEqual(len(self.runtime.timesteps), 0)
        with self.assertRaises(ValueError):
          self.add(100)
    self.setUp()
    self.add(100)
    with self.assertRaisesRegex(ValueError, "increasing"):
      self.add(100)
    self.wrapper.reset_episode()
    self.add(100)
    self.runtime.reset_episode()
    with self.assertRaisesRegex(ValueError, "outside_wrapper"):
      self.wrapper.suggest()

  def test_existing_integer_game_time_cannot_substitute_missing_capture_clock(self):
    self.runtime.add_observation({"value": 1, "cards": [0, 1, 2, 3, 4], "elixir": 9, "time": 20},
                                 {"card_id": 0, "xy": None}, 0)
    wrapped = CadenceRuntimeAdapter(self.runtime)
    with self.assertRaisesRegex(ValueError, "capture_clock_missing"):
      wrapped.suggest()

  def test_observation_reward_and_action_delegate_without_invention(self):
    state, action = self.add(100, action={"card_id": 3, "xy": [4, 25]}, reward=-2.)
    seen = self.runtime.delegated[-1]
    self.assertIs(seen[0], state)
    self.assertIs(seen[1], action)
    self.assertEqual(seen[2], -2.)

  def test_full_model_intercept_and_explicit_time_features_survive_repeated_jit(self):
    self.wrapper = CadenceRuntimeAdapter(self.runtime, {"mock_weight": jnp.array(1.)})
    for index in range(4):
      self.add(100 + index * .6)
    with patch("cadence_action_adapter.forward_adapter", mock_adapter):
      first = self.wrapper.suggest()
      inputs = self.wrapper._inputs_for([0, 1, 2, 3])
      time1 = np.zeros((1, 50, 3), np.float32)
      time2 = time1.copy()
      time2[0, 3, 0] = 7.
      one = self.wrapper.predict_inputs(*inputs, last_position=3, time_features=time1,
                                        hand_cards=np.array([[1, 2, 3, 4]]), non_native=True)
      two = self.wrapper.predict_inputs(*inputs, last_position=3, time_features=time2,
                                        hand_cards=np.array([[1, 2, 3, 4]]), non_native=True)
    self.assertEqual(first["metadata"]["mode"], "trained_cadence_residual")
    self.assertEqual(first["delay"], 5)
    self.assertEqual(len(self.runtime.forward_calls), 0)
    self.assertAlmostEqual(float(two["outputs"]["delay"][0, 5] - one["outputs"]["delay"][0, 5]), 7.)
    self.assertIsNotNone(self.wrapper._capture_forward)

  def test_unknown_hand_or_nonfinite_timing_fails_before_forward(self):
    for index in range(4):
      self.add(100 + index * .6)
    inputs = self.wrapper._inputs_for([0, 1, 2, 3])
    for hand, timing in (([[-1, 2, 3, 4]], np.zeros((1, 50, 3))),
                         ([[1, 2, 3, 4]], np.full((1, 50, 3), np.nan))):
      with self.subTest(hand=hand), self.assertRaises(ValueError):
        self.wrapper.predict_inputs(*inputs, last_position=3, time_features=timing,
                                    hand_cards=np.asarray(hand), non_native=True)
    self.assertEqual(self.runtime.forward_calls, [])

  def test_missing_full_model_capture_path_cannot_fall_back_to_fake_tokens(self):
    class WrongModel:
      @staticmethod
      def apply(*args, **kwargs):
        return tuple(jnp.zeros((1, 50, width)) for width in (4, 32, 18, 21))

    self.runtime.model = WrongModel()
    self.wrapper = CadenceRuntimeAdapter(self.runtime, {"mock_weight": jnp.array(1.)})
    for index in range(4):
      self.add(100 + index * .6)
    with self.assertRaisesRegex(ValueError, "capture_ambiguous_or_missing"):
      self.wrapper.suggest()


if __name__ == "__main__":
  unittest.main()
