import ast
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "ios/policy_frame_cache_adapter.py"
SPEC = importlib.util.spec_from_file_location("policy_frame_cache_adapter", SCRIPT)
adapter = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = adapter
SPEC.loader.exec_module(adapter)


def sample_inputs(steps=3):
  return ({"arena": np.arange(steps*4, dtype=np.int32).reshape(1, steps, 2, 2),
           "arena_mask": np.ones((1, steps, 2), bool),
           "cards": np.arange(steps*5, dtype=np.int32).reshape(1, steps, 5),
           "elixir": np.arange(steps, dtype=np.int32).reshape(1, steps)},
          {"select": np.zeros((1, steps), np.int32),
           "pos": np.zeros((1, steps, 2), np.int32)},
          np.ones((1, steps), np.float32),
          np.arange(steps, dtype=np.int32).reshape(1, steps))


class EncoderSplitTests(unittest.TestCase):
  source = """class StARformer(nn.Module):
  cfg: StARConfig
  @nn.compact
  def __call__(self, s, a, r, timestep, train=True):
    cfg = self.cfg
    pos_embd = nn.Embed(2*N, ng)(jnp.arange(2*N))
    xg = jnp.concatenate([z1, z2], -1).reshape(B, 2*N, ng) + pos_embd
    xl = xl + time_embd
    for _ in range(cfg.n_block):
      xl, xg = StARBlock(cfg=self.cfg)(xl, xg, train)
    xg = nn.LayerNorm()(xg)
    return Dense(4)(xg)
  def unrelated(self):
    return 42
"""

  def test_encoder_does_not_cache_time_window_positions(self):
    rendered = ast.unparse(adapter._encoder_ast(self.source))
    self.assertIn("nn.Embed(2 * cfg.n_step, ng)", rendered)
    self.assertIn("xg = jnp.concatenate([z1, z2], -1).reshape(B, 2 * N, ng)", rendered)
    self.assertNotIn("+ pos_embd", rendered)
    self.assertIn("name=f'StARBlock_{index}'", rendered)
    self.assertNotIn("nn.LayerNorm", rendered)
    self.assertNotIn("def unrelated", rendered)
    self.assertIn("return (xg, jnp.stack(local_tokens, axis=0))", rendered)

  def test_new_global_local_coupling_fails_closed(self):
    bad = self.source.replace("(xl, xg, train)", "(xl + xg, xg, train)")
    with self.assertRaises(ValueError):
      adapter._encoder_ast(bad)

  def test_unknown_missing_or_duplicate_patterns_fail_closed(self):
    for bad in ("class Other: pass", self.source.replace("+ pos_embd", ""),
                self.source.replace("range(cfg.n_block)", "range(4)")):
      with self.assertRaises(ValueError):
        adapter._encoder_ast(bad)


class FingerprintTests(unittest.TestCase):
  def test_every_complete_input_is_bound(self):
    original = adapter.frame_fingerprint(*sample_inputs(), 1)
    for key in (*adapter.STATE_KEYS, *adapter.ACTION_KEYS, "rtg", "timestep"):
      inputs = sample_inputs()
      values = inputs[0].get(key, inputs[1].get(key))
      if key == "rtg":
        values = inputs[2]
      elif key == "timestep":
        values = inputs[3]
      values[:, 1:2] += 1 if values.dtype != bool else False
      if values.dtype == bool:
        values[:, 1:2] = False
      self.assertNotEqual(original, adapter.frame_fingerprint(*inputs, 1), key)

  def test_unchanged_frame_hash_survives_history_shift(self):
    inputs = sample_inputs()
    expected = adapter.frame_fingerprint(*inputs, 1)
    shifted = tuple({k: np.roll(v, -1, axis=1) for k, v in group.items()} for group in inputs[:2]) + tuple(np.roll(v, -1, axis=1) for v in inputs[2:])
    self.assertEqual(expected, adapter.frame_fingerprint(*shifted, 0))

  def test_dtype_is_bound_not_only_values(self):
    inputs = sample_inputs()
    expected = adapter.frame_fingerprint(*inputs, 1)
    inputs[0]["arena"] = inputs[0]["arena"].astype(np.float32)
    self.assertNotEqual(expected, adapter.frame_fingerprint(*inputs, 1))


class CacheDispatchTests(unittest.TestCase):
  def setUp(self):
    self.params = object()
    self.cache = adapter.PolicyFrameCache.__new__(adapter.PolicyFrameCache)
    self.cache.n_step = 3
    self.cache.n_block = 2
    self.cache.params = self.params
    from collections import OrderedDict
    self.cache._cache = OrderedDict()
    self.cache._warmed = {3}
    self.cache.last_metadata = {}
    self.calls = []

    def encode(params, states, actions, rtg, timestep):
      self.calls.append(int(timestep[0, 0]))
      value = float(states["elixir"].sum()+actions["select"].sum()+rtg.sum()+timestep.sum())
      return np.full((1, 2, 4), value), np.full((2, 1, 1, 1, 4), value)
    self.cache._encode = encode
    self.cache._decode = lambda params, global_tokens, local_tokens: (global_tokens, local_tokens)
    fake_numpy = types.ModuleType("jax.numpy")
    fake_numpy.concatenate = np.concatenate
    fake_jax = types.ModuleType("jax")
    fake_jax.device_get = lambda value: value
    fake_jax.numpy = fake_numpy
    self.patch = mock.patch.dict(sys.modules, {"jax": fake_jax, "jax.numpy": fake_numpy})
    self.patch.start()
    self.addCleanup(self.patch.stop)

  def test_repeated_full_history_reuses_only_identical_frames(self):
    inputs = sample_inputs()
    first = self.cache.forward(self.params, *inputs)
    self.assertEqual(self.cache.last_metadata["cache_misses"], 3)
    self.assertEqual(first[0].shape, (1, 6, 4))
    self.assertEqual(first[1].shape, (2, 1, 3, 1, 4))
    second = self.cache.forward(self.params, *inputs)
    self.assertEqual(self.calls, [0, 1, 2])
    self.assertEqual(self.cache.last_metadata["cache_hits"], 3)
    np.testing.assert_array_equal(first[0], second[0])

  def test_previous_action_repair_reencodes_one_frame(self):
    inputs = sample_inputs()
    self.cache.forward(self.params, *inputs)
    inputs[1]["select"][:, 1] = 4
    self.cache.forward(self.params, *inputs)
    self.assertEqual(self.calls, [0, 1, 2, 1])
    self.assertEqual(self.cache.last_metadata["cache_misses"], 1)

  def test_reset_discards_encoded_history_but_not_jit_shapes(self):
    inputs = sample_inputs()
    self.cache.forward(self.params, *inputs)
    self.cache.reset()
    self.assertEqual(len(self.cache._cache), 0)
    self.assertEqual(self.cache._warmed, {3})
    self.cache.forward(self.params, *inputs)
    self.assertEqual(len(self.calls), 6)

  def test_unwarmed_never_compiles_during_decision(self):
    self.cache._warmed.clear()
    with self.assertRaises(RuntimeError):
      self.cache.forward(self.params, *sample_inputs())
    self.assertEqual(self.calls, [])

  def test_changed_parameters_clear_history_and_warmed_shapes(self):
    self.cache.forward(self.params, *sample_inputs())
    with self.assertRaises(ValueError):
      self.cache.forward(object(), *sample_inputs())
    self.assertEqual(len(self.cache._cache), 0)
    self.assertEqual(self.cache._warmed, set())

  def test_partial_or_nonfinite_inputs_fail_closed(self):
    inputs = sample_inputs()
    del inputs[0]["arena_mask"]
    with self.assertRaises(ValueError):
      self.cache.forward(self.params, *inputs)
    inputs = sample_inputs()
    inputs[2][:, 1] = np.nan
    with self.assertRaises(ValueError):
      self.cache.forward(self.params, *inputs)
    with self.assertRaises(ValueError):
      self.cache.forward(self.params, *sample_inputs(2))

  def test_encoded_values_remain_bounded(self):
    inputs = sample_inputs()
    for _ in range(8):
      inputs[2][:, -1] += 1
      self.cache.forward(self.params, *inputs)
    self.assertLessEqual(len(self.cache._cache), 2*self.cache.n_step)


if __name__ == "__main__":
  unittest.main()
