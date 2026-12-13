"""PolicyRuntime cache integration: no weights, device, or live controller."""
import sys
import types
import unittest
from unittest import mock

import numpy as np

from tests.test_training_camp_shadow import shadow


def logits(steps=50):
  heads = tuple(np.zeros((1, steps, size), np.float32) for size in (4, 32, 18, 21))
  for head, choice in zip(heads, (0, 20, 8, 0)):
    head[:, :, choice] = 3
  return heads


class FakeFrameCache:
  def __init__(self, calls):
    self.calls = calls
    self.outputs = logits()
    self.error = None
    self.prewarm_error = None
    self.reset_count = 0
    self.last_metadata = {"cache_hits": 49, "cache_misses": 1, "host_dispatch_ms": 55}

  def prewarm(self, params, *inputs):
    self.calls.append(("cache_prewarm", inputs[3].shape[1]))
    if self.prewarm_error:
      raise self.prewarm_error
    return {"ready": True, "initial_history_fully_encoded": True}

  def forward(self, params, *inputs):
    self.calls.append(("cache", inputs[3].shape[1]))
    if self.error:
      raise self.error
    return self.outputs

  def reset(self):
    self.reset_count += 1
    self.last_metadata = {}


class CacheIntegrationTests(unittest.TestCase):
  def setUp(self):
    self.runtime = shadow.PolicyRuntime.__new__(shadow.PolicyRuntime)
    self.runtime.n_step = 50
    self.runtime.max_delay = 20
    self.runtime.initial_rtg = 3.0
    self.runtime.states = {key: [np.array(index, np.int32) for index in range(3)]
                           for key in shadow.PolicyRuntime.state_keys}
    self.runtime.actions = {key: [np.array(0, np.int32) for _ in range(3)]
                            for key in shadow.PolicyRuntime.action_keys}
    self.runtime.rtgs = [np.array(3, np.float32) for _ in range(3)]
    self.runtime.timesteps = [np.array(index, np.int32) for index in range(3)]
    self.runtime.train_state = types.SimpleNamespace(params={})
    self.runtime.frame_cache_enabled = True
    self.runtime._frame_cache_ready = False
    self.runtime._frame_cache_error = None
    self.runtime.prefix_buckets_enabled = False
    self.runtime._prefix_forward = None
    self.runtime._prefix_warmed = set()
    self.runtime._prefix_error = None
    self.calls = []
    self.cache = FakeFrameCache(self.calls)
    self.runtime._frame_cache = self.cache
    self.canonical_outputs = logits()

    def canonical(params, *inputs):
      self.calls.append(("canonical", inputs[3].shape[1]))
      return self.canonical_outputs
    self.runtime._forward = canonical
    fake_jax = types.ModuleType("jax")
    fake_jax.device_get = lambda value: value
    self.patch = mock.patch.dict(sys.modules, {"jax": fake_jax})
    self.patch.start()
    self.addCleanup(self.patch.stop)

  def test_actual_input_prewarm_checks_every_head_without_changing_history(self):
    before = [item.copy() for item in self.runtime.timesteps]
    metadata = self.runtime.prewarm_frame_cache()
    self.assertTrue(metadata["ready"])
    self.assertTrue(self.runtime._frame_cache_ready)
    self.assertEqual(self.calls, [("cache_prewarm", 50), ("canonical", 50), ("cache", 50)])
    self.assertEqual([item["head"] for item in metadata["equivalence"]], ["select", "y", "x", "delay"])
    self.assertTrue(all(item["allclose"] and item["argmax_equal"] for item in metadata["equivalence"]))
    np.testing.assert_array_equal(before, self.runtime.timesteps)

  def test_prewarm_accepts_small_float32_rounding_not_weight_changes(self):
    self.cache.outputs = tuple(head+1e-6 for head in logits())
    metadata = self.runtime.prewarm_frame_cache()
    self.assertTrue(metadata["ready"])
    self.assertGreater(max(item["max_abs_error"] for item in metadata["equivalence"]), 0)

  def test_prewarm_rejects_any_non_equivalent_head(self):
    for index in range(4):
      with self.subTest(head=index):
        self.cache.outputs = logits()
        self.cache.outputs[index][0, 17, 0] += .1
        self.runtime._frame_cache_ready = True
        metadata = self.runtime.prewarm_frame_cache()
        self.assertFalse(metadata["ready"])
        self.assertFalse(self.runtime._frame_cache_ready)
        self.assertIn("differs from canonical", metadata["error"])

  def test_prewarm_rejects_argmax_flip_even_when_logits_are_close(self):
    self.canonical_outputs = tuple(np.zeros_like(head) for head in logits())
    self.cache.outputs = tuple(np.zeros_like(head) for head in logits())
    self.cache.outputs[0][0, 0, 1] = 1e-6
    metadata = self.runtime.prewarm_frame_cache()
    self.assertFalse(metadata["ready"])
    self.assertTrue(metadata["equivalence"][0]["allclose"])
    self.assertFalse(metadata["equivalence"][0]["argmax_equal"])

  def test_prewarm_rejects_nonfinite_or_shape_mismatched_outputs(self):
    for bad in ("nan", "shape"):
      with self.subTest(case=bad):
        self.cache.outputs = list(logits())
        if bad == "nan":
          self.cache.outputs[1][0, 49, 2] = np.nan
        else:
          self.cache.outputs[1] = self.cache.outputs[1][:, :49]
        metadata = self.runtime.prewarm_frame_cache()
        self.assertFalse(metadata["ready"])
        self.assertFalse(self.runtime._frame_cache_ready)

  def test_prewarm_rejects_missing_or_additional_heads(self):
    for outputs in (logits()[:3], (*logits(), np.zeros((1, 50, 2)))):
      self.cache.outputs = outputs
      metadata = self.runtime.prewarm_frame_cache()
      self.assertFalse(metadata["ready"])
      self.assertIn("all four", metadata["error"])

  def test_prewarm_runtime_failure_disables_cache(self):
    self.cache.prewarm_error = RuntimeError("compile failed")
    self.runtime._frame_cache_ready = True
    metadata = self.runtime.prewarm_frame_cache()
    self.assertFalse(metadata["ready"])
    self.assertIn("compile failed", metadata["error"])
    self.assertEqual(self.calls, [("cache_prewarm", 50)])

  def test_disabled_cache_does_not_prewarm(self):
    self.runtime.frame_cache_enabled = False
    metadata = self.runtime.prewarm_frame_cache()
    self.assertFalse(metadata["enabled"])
    self.assertEqual(self.calls, [])

  def test_missing_adapter_does_not_prewarm_or_enable(self):
    self.runtime._frame_cache = None
    metadata = self.runtime.prewarm_frame_cache()
    self.assertFalse(metadata["ready"])
    self.assertEqual(self.calls, [])

  def test_unready_cache_cannot_execute_or_compile_in_suggest(self):
    suggestion = self.runtime.suggest()
    self.assertEqual(self.calls, [("canonical", 50)])
    self.assertEqual(suggestion["policy_frame_cache"]["status"], "canonical_fallback_unready")

  def test_ready_cache_keeps_full_window_and_supersedes_warmed_prefix(self):
    self.runtime._frame_cache_ready = True
    self.runtime.prefix_buckets_enabled = True
    self.runtime._prefix_warmed = {4}
    def prefix(params, *inputs):
      self.calls.append(("prefix", inputs[3].shape[1]))
      return logits(4)
    self.runtime._prefix_forward = prefix
    suggestion = self.runtime.suggest()
    self.assertEqual(self.calls, [("cache", 50)])
    self.assertEqual(suggestion["forward_steps"], 50)
    self.assertEqual(suggestion["history_steps"], 3)
    self.assertEqual(suggestion["policy_prefix"]["status"], "superseded_by_full_window_cache")
    self.assertEqual(suggestion["policy_frame_cache"]["cache_hits"], 49)

  def test_cache_exception_uses_original_canonical_then_stays_disabled(self):
    self.runtime._frame_cache_ready = True
    self.cache.error = RuntimeError("new encoder failed")
    first = self.runtime.suggest()
    self.assertEqual(self.calls, [("cache", 50), ("canonical", 50)])
    self.assertFalse(self.runtime._frame_cache_ready)
    self.assertEqual(first["policy_frame_cache"]["status"], "canonical_fallback_error")
    self.assertEqual(first["forward_steps"], 50)
    self.assertIn("new encoder failed", first["policy_frame_cache"]["error"])
    self.runtime.suggest()
    self.assertEqual(self.calls[-1], ("canonical", 50))
    self.assertEqual(sum(kind == "cache" for kind, _ in self.calls), 1)

  def test_reset_clears_game_history_and_encoded_history_not_approved_shapes(self):
    self.runtime._frame_cache_ready = True
    self.runtime._prefix_warmed = {4, 50}
    self.runtime.reset_episode()
    self.assertEqual(self.runtime.timesteps, [])
    self.assertTrue(all(not values for values in self.runtime.states.values()))
    self.assertTrue(all(not values for values in self.runtime.actions.values()))
    self.assertEqual(self.runtime.rtgs, [])
    self.assertEqual(self.cache.reset_count, 1)
    self.assertTrue(self.runtime._frame_cache_ready)
    self.assertEqual(self.runtime._prefix_warmed, {4, 50})
    with self.assertRaises(RuntimeError):
      self.runtime.suggest()

  def test_successful_retry_has_no_stale_failure_error(self):
    self.cache.prewarm_error = RuntimeError("temporary compile failure")
    self.runtime.prewarm_frame_cache()
    self.cache.prewarm_error = None
    metadata = self.runtime.prewarm_frame_cache()
    self.assertTrue(metadata["ready"])
    self.assertIsNone(self.runtime._frame_cache_error)
    self.assertIsNone(metadata["error"])

  def test_canonical_fallback_does_not_report_old_cache_hit_timing(self):
    self.runtime._frame_cache_ready = True
    self.cache.error = RuntimeError("cache failed before metrics update")
    suggestion = self.runtime.suggest()
    self.assertNotIn("cache_hits", suggestion["policy_frame_cache"])
    self.assertNotIn("cache_misses", suggestion["policy_frame_cache"])
    self.assertNotIn("host_dispatch_ms", suggestion["policy_frame_cache"])


if __name__ == "__main__":
  unittest.main()
