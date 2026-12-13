import ast
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[1] / "ios/policy_prefix_adapter.py"
SPEC = importlib.util.spec_from_file_location("policy_prefix_adapter", SCRIPT)
adapter = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = adapter
SPEC.loader.exec_module(adapter)


class PrefixAdapterTests(unittest.TestCase):
  def test_ceil_bucket_never_discards_real_history(self):
    expected = {1: 2, 2: 2, 3: 4, 4: 4, 5: 8, 8: 8, 9: 16,
                17: 32, 33: 50, 50: 50}
    for history, bucket in expected.items():
      self.assertEqual(adapter.prefix_bucket(history, 50), bucket)
    self.assertEqual(adapter.prefix_bucket(7, 7), 7)

  def test_invalid_history_fails_closed(self):
    for history, total in ((0, 50), (51, 50), (True, 50), (2, 1), (1, False)):
      with self.assertRaises(ValueError):
        adapter.prefix_bucket(history, total)

  def test_only_audited_embed_row_count_is_rewritten(self):
    original = """class StARformer(nn.Module):
  def __call__(self, s):
    pos = nn.Embed(2*N, ng)(jnp.arange(2*N))
    card = Embed(cfg.n_cards, nl)(s)
    time = nn.Embed(cfg.max_timestep+1, nl)(s)
    return pos, card, time
"""
    changed = adapter._fixed_position_class_ast(original)
    rendered = ast.unparse(changed)
    self.assertIn("nn.Embed(2 * cfg.n_step, ng)(jnp.arange(2 * N))", rendered)
    self.assertIn("Embed(cfg.n_cards, nl)(s)", rendered)
    self.assertIn("nn.Embed(cfg.max_timestep + 1, nl)(s)", rendered)

  def test_unknown_or_duplicate_author_patterns_fail_closed(self):
    for source in (
      "class Other: pass",
      "class StARformer:\n  def __call__(self): return nn.Embed(100, ng)",
      "class StARformer:\n  def __call__(self): return nn.Embed(2*N, ng), nn.Embed(2*N, ng)",
    ):
      with self.assertRaises(ValueError):
        adapter._fixed_position_class_ast(source)

  def test_inputs_keep_prefix_and_validate_length(self):
    import numpy as np
    states = {"cards": np.arange(50).reshape(1, 50)}
    actions = {"select": np.zeros((1, 50), np.int32)}
    rtgs = np.ones((1, 50))
    times = np.arange(50).reshape(1, 50)
    short = adapter.slice_prefix_inputs(states, actions, rtgs, times, 4)
    self.assertEqual(short[0]["cards"].tolist(), [[0, 1, 2, 3]])
    self.assertEqual(states["cards"].shape, (1, 50))
    with self.assertRaises(ValueError):
      adapter.slice_prefix_inputs(states, actions, rtgs, times, 51)


class PrefixRuntimeDispatchTests(unittest.TestCase):
  def setUp(self):
    import numpy as np
    from tests.test_training_camp_shadow import shadow
    self.runtime = shadow.PolicyRuntime.__new__(shadow.PolicyRuntime)
    self.runtime.n_step = 50
    self.runtime.max_delay = 20
    self.runtime.states = {"cards": [np.arange(5) for _ in range(3)]}
    self.runtime.actions = {"select": [np.array(0) for _ in range(3)]}
    self.runtime.rtgs = [np.array(3.0) for _ in range(3)]
    self.runtime.timesteps = [np.array(value) for value in range(3)]
    self.runtime.train_state = types.SimpleNamespace(params={})
    self.runtime.prefix_buckets_enabled = True
    self.runtime._prefix_warmed = set()
    self.runtime._prefix_error = None
    self.calls = []

    def forward(kind):
      def run(params, states, actions, rtgs, timesteps):
        steps = timesteps.shape[1]
        self.calls.append((kind, steps))
        return tuple(np.zeros((1, steps, size)) for size in (4, 32, 18, 21))
      return run
    self.runtime._forward = forward("canonical")
    self.runtime._prefix_forward = forward("prefix")
    self.fake_jax = types.SimpleNamespace(device_get=lambda value: value)
    self.patch = mock.patch.dict(sys.modules, {"jax": self.fake_jax})
    self.patch.start()
    self.addCleanup(self.patch.stop)

  def test_unwarmed_prefix_never_runs_or_compiles_in_suggest(self):
    suggestion = self.runtime.suggest()
    self.assertEqual(self.calls, [("canonical", 50)])
    self.assertEqual(suggestion["forward_steps"], 50)
    self.assertEqual(suggestion["policy_prefix"]["status"], "canonical_fallback_unwarmed")

  def test_warmed_ceil_bucket_keeps_complete_real_history(self):
    self.runtime._prefix_warmed.add(4)
    suggestion = self.runtime.suggest()
    self.assertEqual(self.calls, [("prefix", 4)])
    self.assertEqual(suggestion["history_steps"], 3)
    self.assertEqual(suggestion["forward_steps"], 4)
    self.assertEqual(len(self.runtime.timesteps), 3)

  def test_prefix_error_disables_bad_bucket_and_falls_back(self):
    self.runtime._prefix_warmed.add(4)
    def fail(*args):
      raise RuntimeError("bad prefix")
    self.runtime._prefix_forward = fail
    suggestion = self.runtime.suggest()
    self.assertEqual(self.calls, [("canonical", 50)])
    self.assertEqual(suggestion["forward_steps"], 50)
    self.assertEqual(suggestion["policy_prefix"]["status"], "canonical_fallback_error")
    self.assertNotIn(4, self.runtime._prefix_warmed)
    self.assertIn("bad prefix", suggestion["policy_prefix"]["error"])

  def test_prewarm_all_shapes_canonical_first_without_history_mutation(self):
    metadata = self.runtime.prewarm_prefix_buckets()
    self.assertEqual(self.calls, [("canonical", 50), ("prefix", 2), ("prefix", 4),
                                  ("prefix", 8), ("prefix", 16), ("prefix", 32)])
    self.assertTrue(metadata["all_ready"])
    self.assertEqual(metadata["position_rows"], 100)
    self.assertEqual(len(self.runtime.timesteps), 3)
    self.assertEqual(self.runtime._prefix_warmed, {2, 4, 8, 16, 32, 50})

  def test_50_step_bucket_uses_original_canonical(self):
    import numpy as np
    for container in (self.runtime.states, self.runtime.actions):
      for key, values in container.items():
        container[key] = [values[0].copy() for _ in range(50)]
    self.runtime.rtgs = [np.array(3.0) for _ in range(50)]
    self.runtime.timesteps = [np.array(value) for value in range(50)]
    suggestion = self.runtime.suggest()
    self.assertEqual(self.calls, [("canonical", 50)])
    self.assertEqual(suggestion["policy_prefix"]["status"], "canonical_full_history")


if __name__ == "__main__":
  unittest.main()
