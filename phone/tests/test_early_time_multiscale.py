import ast
import os
import sys
import types
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import patch


os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ios"))
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from einops import rearrange

from early_time_multiscale import (ARMS, decode_early_time, forward_early_time,
                                   initialize_early_time, prepare_recent_stream, replay_clean,
                                   CLOCK_EPS, _old_event_memory)


class TestEarlyTimeMultiscale(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    source = Path("/Users/leyanwang/tools/KataCR/katacr/policy/offline/starformer.py")
    if not source.is_file():
      raise unittest.SkipTest("real author global-block equations required")
    nodes = [node for node in ast.parse(source.read_text()).body if isinstance(node, ast.ClassDef)
             and node.name in ("CausalSelfAttention", "TransformerBlock")]
    if len(nodes) != 2:
      raise AssertionError("author block definitions changed")
    cls.module = types.ModuleType("katacr.policy.offline.starformer")
    cls.module.__dict__.update(jax=jax, jnp=jnp, nn=nn, rearrange=rearrange,
      Dense=partial(nn.Dense, kernel_init=nn.initializers.normal(stddev=.02)), StARConfig=object)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), cls.module.__dict__)
    cls.cfg = types.SimpleNamespace(n_embd_global=192, n_head_global=8, p_drop_attn=0., p_drop_resid=0.)
    cls.initial = jax.random.normal(jax.random.PRNGKey(1), (1, 50, 2, 192), jnp.float32)
    cls.local = jax.random.normal(jax.random.PRNGKey(2), (1, 6, 50, 192), jnp.float32)
    cls.last = jnp.array([49], jnp.int32)
    cls.times = jnp.arange(50, dtype=jnp.float64)[None] * .8
    cls.padding = {"initial_global_posfree": jnp.ones((2, 192), jnp.float32) * .123,
                   "local_projections": jnp.ones((6, 192), jnp.float32) * -.456}
    cls.block = cls.module.TransformerBlock(n_embd=192, n_head=8, cfg=cls.cfg)
    cls.mask = jnp.tri(150, dtype=jnp.float32)
    for left, right in ((0, 1), (0, 2), (1, 2)):
      cls.mask = cls.mask.at[jnp.arange(50)*3+left, jnp.arange(50)*3+right].set(1)
    block_params = cls.block.init(jax.random.PRNGKey(3), jnp.zeros((1, 150, 192), jnp.float32), mask=cls.mask, train=False)["params"]
    cls.base = {"blocks": tuple(block_params for _ in range(6)),
      "norm": nn.LayerNorm().init(jax.random.PRNGKey(4), jnp.zeros((1, 50, 2, 192), jnp.float32))["params"],
      "position_embedding": jax.random.normal(jax.random.PRNGKey(5), (100, 192), jnp.float32) * .1,
      "heads": {name: {"kernel": jax.random.normal(jax.random.PRNGKey(10+i), (192, width), jnp.float32) * .02}
        for i, (name, width) in enumerate(zip(("Dense_3", "Dense_4", "Dense_5", "Dense_6"), (4, 32, 18, 21)))}}

  def events(self):
    return {"card_ids": jnp.array([[0, 2, 3, 4]], jnp.int32),
      "xy": jnp.array([[[3., 20.], [12., 24.], [5., 23.], [10., 26.]]], jnp.float32),
      "xy_verified": jnp.array([[True, True, True, True]]),
      "source_times": jnp.array([[5., 15., 35., 45.]]),
      "confirmation_times": jnp.array([[5.2, 15.2, 35.2, 45.2]]),
      "verified": jnp.array([[True, True, True, True]])}

  def clean(self, initial=None, local=None, last=None):
    with patch.dict(sys.modules, {"katacr.policy.offline.starformer": self.module}):
      return replay_clean(self.initial if initial is None else initial,
                          self.local if local is None else local,
                          self.last if last is None else last, self.base, self.cfg)

  def forward(self, arm="early_time", params=None, **kwargs):
    values = dict(initial_global_posfree=self.initial, local_projections=self.local,
      last_positions=self.last, source_times=self.times, events=self.events(), padding=self.padding,
      non_native_mask=jnp.array([True]), cfg=self.cfg)
    values.update(kwargs)
    with patch.dict(sys.modules, {"katacr.policy.offline.starformer": self.module}):
      return forward_early_time(initialize_early_time(arm=arm) if params is None else params,
                                self.base, **values, arm=arm)

  def nonzero(self, arm):
    params = initialize_early_time(arm=arm)
    params["time_projection"] = jax.random.normal(jax.random.PRNGKey(31), (3, 192), jnp.float32) * .03
    params["delay_projection"] = jax.random.normal(jax.random.PRNGKey(32), (192, 21), jnp.float32) * .02
    return params

  def test_parameter_budget_and_zero_output_initialization(self):
    for arm, count in zip(ARMS, (4608, 15408)):
      params = initialize_early_time(arm=arm)
      self.assertEqual(sum(value.size for value in params.values()), count)
      self.assertEqual(np.count_nonzero(params["time_projection"]), 0)
      self.assertEqual(np.count_nonzero(params["delay_projection"]), 0)

  def test_clean_replay_matches_original_six_global_equations(self):
    xg = self.initial + self.base["position_embedding"].reshape(1, 50, 2, 192)
    for i in range(6):
      tokens = jnp.concatenate((self.local[:, i, :, None], xg), axis=2).reshape(1, 150, 192)
      xg = self.block.apply({"params": self.base["blocks"][i]}, tokens, mask=self.mask, train=False).reshape(1, 50, 3, 192)[:, :, 1:]
    current = nn.LayerNorm().apply({"params": self.base["norm"]}, xg)[:, 49]
    result = self.clean()
    for key, head, token in (("slot", "Dense_3", 0), ("y", "Dense_4", 1), ("x", "Dense_5", 1), ("delay", "Dense_6", 1)):
      np.testing.assert_array_equal(result[key], current[:, token] @ self.base["heads"][head]["kernel"])

  def test_zero_output_initialization_preserves_all_original_heads_in_both_arms(self):
    clean = self.clean()
    for arm in ARMS:
      output = self.forward(arm)
      for key in ("slot", "y", "x", "delay"):
        np.testing.assert_array_equal(output[key], clean[key])
      self.assertEqual(np.count_nonzero(output["delay_residual"]), 0)

  def test_trained_timing_cannot_change_slot_xy_or_native_delay(self):
    clean = self.clean()
    for arm in ARMS:
      params = self.nonzero(arm)
      output = self.forward(arm, params)
      for key in ("slot", "x", "y"):
        np.testing.assert_array_equal(output[key], clean[key])
      self.assertGreater(float(jnp.linalg.norm(output["delay"] - clean["delay"])), 0)
      native = self.forward(arm, params, source_times=jnp.arange(50, dtype=jnp.float64)[None] * .2)
      self.assertFalse(bool(native["residual_enabled"][0]))
      for key in ("slot", "x", "y", "delay"):
        np.testing.assert_array_equal(native[key], clean[key])
        self.assertEqual(native[key].dtype, jnp.float32)
      self.assertEqual(output["auxiliary_arena_hidden"].dtype, jnp.float32)
      self.assertEqual(output["delay_residual"].dtype, jnp.float32)

  def test_recent_stream_reranks_re_pads_and_replays_nontrivially(self):
    recent = prepare_recent_stream(self.initial, self.local, self.times, self.last, self.padding)
    self.assertEqual(int(recent["recent_count"][0]), 13)
    np.testing.assert_array_equal(recent["recent_indices"][0, :13], np.arange(37, 50))
    np.testing.assert_array_equal(recent["initial_global_posfree"][0, :13], self.initial[0, 37:])
    np.testing.assert_array_equal(recent["local_projections"][0, :, :13], self.local[0, :, 37:])
    np.testing.assert_array_equal(recent["initial_global_posfree"][0, 13], self.padding["initial_global_posfree"])
    np.testing.assert_array_equal(recent["local_projections"][0, :, 13], self.padding["local_projections"])
    correct = self.clean(recent["initial_global_posfree"], recent["local_projections"], recent["last_positions"])
    wrong_initial = recent["initial_global_posfree"].at[0, :13].add(
      self.base["position_embedding"].reshape(50, 2, 192)[37:] - self.base["position_embedding"].reshape(50, 2, 192)[:13])
    wrong = self.clean(wrong_initial, recent["local_projections"], recent["last_positions"])
    self.assertGreater(float(jnp.max(jnp.abs(correct["delay"] - wrong["delay"]))), 1e-5)

  def test_split_auxiliary_never_reads_old_arena_or_local_hidden(self):
    params = self.nonzero("early_time_split_memory")
    original = self.forward("early_time_split_memory", params)
    modified = self.forward("early_time_split_memory", params,
      initial_global_posfree=self.initial.at[:, :37].add(1000),
      local_projections=self.local.at[:, :, :37].add(1000))
    np.testing.assert_array_equal(original["auxiliary_arena_hidden"], modified["auxiliary_arena_hidden"])
    np.testing.assert_array_equal(original["delay_residual"], modified["delay_residual"])

  def test_unknown_xy_keeps_card_time_but_future_confirmation_is_not_visible(self):
    events = self.events()
    events["xy_verified"] = events["xy_verified"].at[0, 0].set(False)
    events["xy"] = events["xy"].at[0, 0].set(jnp.nan)
    events["confirmation_times"] = events["confirmation_times"].at[0, 1].set(50.)
    output = self.forward("early_time_split_memory", self.nonzero("early_time_split_memory"), events=events)
    np.testing.assert_array_equal(output["old_event_mask"], [[True, False, False, False]])
    self.assertTrue(bool(output["input_valid"][0]))
    self.assertEqual(int(output["old_event_count"][0]), 1)
    changed = {key: value for key, value in events.items()}
    changed["card_ids"] = changed["card_ids"].at[0, 3].set(1)
    changed["xy"] = changed["xy"].at[0, 3].set(jnp.nan)
    future = self.forward("early_time_split_memory", self.nonzero("early_time_split_memory"), events=changed)
    np.testing.assert_array_equal(output["delay_residual"], future["delay_residual"])

  def test_empty_play_identity_invalid_clock_and_short_recent_fail_closed(self):
    events = self.events()
    events["card_ids"] = events["card_ids"].at[0, 0].set(1)
    invalid = self.forward("early_time_split_memory", events=events)
    self.assertFalse(bool(invalid["input_valid"][0]))
    for value in decode_early_time(invalid).values():
      self.assertEqual(int(value[0]), -1)
    invalid = self.forward(source_times=self.times.at[0, 15].set(self.times[0, 14]))
    self.assertFalse(bool(invalid["input_valid"][0]))
    for arm in ARMS:
      fallback = self.forward(arm, self.nonzero(arm), source_times=jnp.arange(50)[None] * 5.)
      self.assertEqual(int(fallback["recent_count"][0]), 3)
      self.assertTrue(bool(fallback["fallback_to_clean"][0]))
      self.assertEqual(int(fallback["fallback_reason_code"][0]), 1)
      self.assertFalse(bool(fallback["residual_enabled"][0]))
      np.testing.assert_array_equal(fallback["delay"], fallback["clean_delay"])

  def test_cached_clean_is_stopgradient_and_time_event_gradients_are_not_dead(self):
    arm = "early_time_split_memory"
    params = self.nonzero(arm)
    clean = {key: value for key, value in self.clean().items() if key in ("slot", "y", "x", "delay")}
    with patch.dict(sys.modules, {"katacr.policy.offline.starformer": self.module}):
      def objective(p, frozen):
        output = forward_early_time(p, frozen, self.initial, self.local, self.last, self.times,
          self.events(), self.padding, jnp.array([True]), self.cfg, arm=arm, clean_outputs=clean)
        return output["delay"][0, 0]
      gradient, base_gradient = jax.jit(jax.grad(objective, argnums=(0, 1)))(params, self.base)
    for key in params:
      self.assertGreater(float(jnp.linalg.norm(gradient[key])), 0, key)
    for leaf in jax.tree_util.tree_leaves(base_gradient):
      self.assertEqual(np.count_nonzero(leaf), 0)

  def test_double_clock_boundaries_256_1024_and_old_confirmation_epsilon(self):
    self.assertEqual(CLOCK_EPS, 1e-9)
    for anchor in (256.2, 1024.2):
      times = jnp.asarray(anchor - 19.6 + np.arange(50, dtype=np.float64) * .4)[None]
      recent = prepare_recent_stream(self.initial, self.local, times, self.last, self.padding)
      self.assertEqual(recent["source_times"].dtype, jnp.float64)
      np.testing.assert_array_equal(recent["recent_indices"][0, :26], np.arange(24, 50))
      self.assertEqual(int(recent["recent_count"][0]), 26)
      params = self.nonzero("early_time_split_memory")
      events = self.events()
      events["source_times"] = jnp.array([[anchor-10., anchor-10.-2*CLOCK_EPS, anchor-20., anchor-20.]], jnp.float64)
      events["confirmation_times"] = jnp.array([[anchor-9., anchor-9., anchor+.5*CLOCK_EPS, anchor+2*CLOCK_EPS]], jnp.float64)
      memory, attention, mask, valid = _old_event_memory(params, jnp.ones((1, 192), jnp.float32), jnp.array([anchor]), events)
      np.testing.assert_array_equal(mask, [[False, True, True, False]])
      self.assertTrue(bool(valid[0]))
      self.assertEqual(memory.dtype, jnp.float32)
      self.assertEqual(attention.dtype, jnp.float32)

  def test_missing_double_clock_mode_is_explicitly_rejected(self):
    from jax.experimental import disable_x64
    with disable_x64():
      with self.assertRaisesRegex(ValueError, "JAX_ENABLE_X64"):
        prepare_recent_stream(self.initial, self.local, self.times, self.last, self.padding)


if __name__ == "__main__":
  unittest.main()
