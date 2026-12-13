"""Real author-block equations, without importing phone/detector runtime."""
import ast
import copy
import hashlib
import os
import sys
import types
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import patch


os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ios"))
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from einops import rearrange
from flax import serialization

from cadence_action_adapter import decode_heads, forward_adapter, initialize_adapter


class TestCadenceActionAdapter(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    # Extract the exact author class definitions.  Importing the entire author
    # package from this project's unittest path would shadow its namespace and
    # unnecessarily load the vision runtime.  No source code is modified.
    source = Path("/Users/leyanwang/tools/KataCR/katacr/policy/offline/starformer.py")
    if not source.is_file():
      raise unittest.SkipTest("author checkout is required for real-block tests")
    tree = ast.parse(source.read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.ClassDef) and
             node.name in ("CausalSelfAttention", "TransformerBlock")]
    if len(nodes) != 2:
      raise AssertionError("author block definitions changed")
    module = types.ModuleType("katacr.policy.offline.starformer")
    module.__dict__.update(jax=jax, jnp=jnp, nn=nn, rearrange=rearrange,
                           Dense=partial(nn.Dense, kernel_init=nn.initializers.normal(stddev=.02)),
                           StARConfig=object)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), module.__dict__)
    cls.module = module
    cls.cfg = types.SimpleNamespace(n_embd_global=192, n_head_global=8,
                                    p_drop_attn=.1, p_drop_resid=.1)
    cls.block = module.TransformerBlock(n_embd=192, n_head=8, cfg=cls.cfg)
    cls.tokens = jax.random.normal(jax.random.PRNGKey(2), (2, 150, 192))
    cls.last = jnp.array([15, 49], jnp.int32)
    cls.time = jax.random.normal(jax.random.PRNGKey(3), (2, 50, 3))
    cls.hand = jnp.array([[1, 2, 3, 4], [5, 6, 7, 8]], jnp.int32)
    cls.mask = jnp.array([False, True])
    attention = jnp.tri(150)
    for offset1, offset2 in ((0, 1), (0, 2), (1, 2)):
      attention = attention.at[jnp.arange(50)*3+offset1, jnp.arange(50)*3+offset2].set(1)
    cls.attention = attention
    block_params = cls.block.init(jax.random.PRNGKey(4), cls.tokens, mask=attention, train=False)["params"]
    norm = nn.LayerNorm().init(jax.random.PRNGKey(5), jnp.zeros((2, 2, 192)))["params"]
    cls.base = {"block": block_params, "norm": norm, "heads": {
      name: {"kernel": jax.random.normal(jax.random.PRNGKey(10+i), (192, size)) * .02}
      for i, (name, size) in enumerate(zip(("Dense_3", "Dense_4", "Dense_5", "Dense_6"), (4, 32, 18, 21)))}}
    cls.base_hash = hashlib.sha256(serialization.to_bytes(cls.base)).hexdigest()

  def forward(self, params=None, **kwargs):
    values = dict(tokens=self.tokens, last_positions=self.last, time_features=self.time,
                  hand_cards=self.hand, non_native_mask=self.mask, cfg=self.cfg)
    values.update(kwargs)
    with patch.dict(sys.modules, {"katacr.policy.offline.starformer": self.module}):
      return forward_adapter(initialize_adapter() if params is None else params, self.base, **values)

  def baseline(self):
    features = self.block.apply({"params": self.base["block"]}, self.tokens,
                                mask=self.attention, train=False).reshape(2, 50, 3, 192)
    features = features[jnp.arange(2), self.last, 1:, :]
    features = nn.LayerNorm().apply({"params": self.base["norm"]}, features)
    return {name: features[:, 0 if index == 0 else 1] @ self.base["heads"][key]["kernel"]
            for index, (name, key) in enumerate(zip(("slot", "legacy_y", "legacy_x", "delay"),
                                                  ("Dense_3", "Dense_4", "Dense_5", "Dense_6")))}

  def test_seed_and_only_new_arrays_zero_residuals(self):
    left, right = initialize_adapter(), initialize_adapter()
    self.assertEqual(sum(value.size for value in left.values()), 118080)
    self.assertEqual(set(left), {"time_projection", "slot_residual", "delay_residual", "card_embedding", "joint_residual"})
    for key in left:
      np.testing.assert_array_equal(left[key], right[key])
      if key != "card_embedding":
        self.assertEqual(np.count_nonzero(left[key]), 0)
    self.assertGreater(float(jnp.std(left["card_embedding"])), 0)
    with self.assertRaises(ValueError):
      initialize_adapter(True)

  def test_zero_initialization_preserves_logits_and_decisions(self):
    baseline = self.baseline()
    outputs = self.forward()
    for name, values in baseline.items():
      np.testing.assert_array_equal(outputs[name], values)
    expected_joint = baseline["legacy_y"][:, None, :, None] + baseline["legacy_x"][:, None, None, :]
    np.testing.assert_array_equal(outputs["joint"], jnp.broadcast_to(expected_joint, (2, 4, 32, 18)))
    decoded = decode_heads(outputs, self.mask)
    for key, source in (("slot", "slot"), ("delay", "delay"), ("x", "legacy_x"), ("y", "legacy_y")):
      np.testing.assert_array_equal(decoded[key], jnp.argmax(baseline[source], -1))
    self.assertEqual(hashlib.sha256(serialization.to_bytes(self.base)).hexdigest(), self.base_hash)

  def test_nonzero_adapter_cannot_modify_native_sample(self):
    params = initialize_adapter()
    for key in ("time_projection", "slot_residual", "delay_residual", "joint_residual"):
      params[key] = jax.random.normal(jax.random.PRNGKey(len(key)), params[key].shape) * .03
    outputs = self.forward(params)
    original = self.baseline()
    for key in original:
      np.testing.assert_array_equal(outputs[key][0], original[key][0])
    self.assertGreater(float(jnp.max(jnp.abs(outputs["delay"][1] - original["delay"][1]))), 0)

  def test_decode_joint_is_conditioned_on_selected_slot_and_native_ties_stay_legacy(self):
    outputs = {"slot": jnp.array([[0., 2., 1., 0.], [0., 0., 3., 0.]]),
               "delay": jnp.zeros((2, 21)), "legacy_x": jnp.zeros((2, 18)),
               "legacy_y": jnp.zeros((2, 32)), "joint": jnp.zeros((2, 4, 32, 18))}
    outputs["joint"] = outputs["joint"].at[0, 1, 5, 7].set(100).at[1, 2, 10, 3].set(100)
    decoded = decode_heads(outputs, jnp.array([False, True]))
    np.testing.assert_array_equal(decoded["x"], [0, 3])
    np.testing.assert_array_equal(decoded["y"], [0, 10])
    np.testing.assert_array_equal(decoded["slot"], [1, 2])

  def test_future_token_or_feature_never_changes_earlier_anchor(self):
    params = initialize_adapter()
    params["time_projection"] = jnp.ones((3, 192)) * .01
    first = self.forward(params, non_native_mask=jnp.ones((2,), jnp.bool_))
    changed_tokens = self.tokens.at[0, 48:, :].add(500)
    changed_time = self.time.at[0, 16:, :].add(500)
    second = self.forward(params, tokens=changed_tokens, time_features=changed_time,
                          non_native_mask=jnp.ones((2,), jnp.bool_))
    for key in first:
      np.testing.assert_array_equal(first[key][0], second[key][0])

  def test_invalid_hand_or_anchor_never_silently_wraps_into_an_action(self):
    for row, bad_card in ((0, -1), (0, 11), (1, -1), (1, 11)):
      with self.subTest(row=row, bad_card=bad_card):
        invalid_hand = self.hand.at[row, 0].set(bad_card)
        output = self.forward(hand_cards=invalid_hand)
        decoded = decode_heads(output, self.mask)
        for values in decoded.values():
          self.assertEqual(int(values[row]), -1)
        for values in output.values():
          self.assertTrue(bool(jnp.all(jnp.isnan(values[row]))))
    invalid_last = self.last.at[0].set(50)
    output = self.forward(last_positions=invalid_last)
    decoded = decode_heads(output, self.mask)
    for values in decoded.values():
      self.assertEqual(int(values[0]), -1)

  def test_adapter_only_gradient_tree_and_frozen_base_gradient(self):
    params = initialize_adapter()
    with patch.dict(sys.modules, {"katacr.policy.offline.starformer": self.module}):
      def objective(adapter, base):
        out = forward_adapter(adapter, base, self.tokens, self.last, self.time, self.hand, self.mask, self.cfg)
        return out["slot"].sum() + out["delay"].sum() + out["joint"].sum()
      adapter_grad, base_grad = jax.grad(objective, argnums=(0, 1))(params, self.base)
    self.assertEqual(set(adapter_grad), set(params))
    for leaf in jax.tree_util.tree_leaves(base_grad):
      self.assertEqual(np.count_nonzero(leaf), 0)
    self.assertGreater(float(jnp.linalg.norm(adapter_grad["time_projection"])), 0)
    self.assertGreater(float(jnp.linalg.norm(adapter_grad["joint_residual"])), 0)
    self.assertEqual(hashlib.sha256(serialization.to_bytes(self.base)).hexdigest(), self.base_hash)

  def test_jit_is_supported_and_bad_shapes_rejected(self):
    with patch.dict(sys.modules, {"katacr.policy.offline.starformer": self.module}):
      compiled = jax.jit(lambda params: forward_adapter(params, self.base, self.tokens, self.last,
                                                       self.time, self.hand, self.mask, self.cfg))
      result = compiled(initialize_adapter())
      self.assertEqual(result["joint"].shape, (2, 4, 32, 18))
    with self.assertRaises(ValueError):
      self.forward(tokens=jnp.zeros((2, 149, 192)))
    with self.assertRaises(ValueError):
      self.forward(hand_cards=self.hand.astype(jnp.float32))
    with self.assertRaises(ValueError):
      self.forward(time_features=jnp.zeros((2, 50, 2)))


if __name__ == "__main__":
  unittest.main()
