"""Pure offline cadence/conditional-position adapter around a frozen block.

The optimizer tree is ONLY ``initialize_adapter()``'s five new arrays.  The
caller supplies the original ``{block, norm, heads}`` template and owns feature
construction, split selection and validation.  Inputs are real cached upstream
tokens; this module does not resample observations, send input or load weights.
Time features must be past-only and finite; hand IDs use the original 11-card
policy vocabulary.  Mask zero means native cadence and preserves legacy decode.
"""

from __future__ import annotations

from typing import Any, Mapping

import flax.linen as nn
import jax
import jax.numpy as jnp


WIDTH = 192
STEPS = 50
HEAD_KEYS = ("Dense_3", "Dense_4", "Dense_5", "Dense_6")


def initialize_adapter(seed: int = 20261015) -> dict[str, Any]:
  """Zero residuals preserve all base logits; only the card embedding is random."""
  if type(seed) is not int or not 0 <= seed < 2**32:
    raise ValueError("seed must be an integer in [0, 2**32)")
  return {
    "time_projection": jnp.zeros((3, WIDTH), jnp.float32),
    "slot_residual": jnp.zeros((WIDTH, 4), jnp.float32),
    "delay_residual": jnp.zeros((WIDTH, 21), jnp.float32),
    "card_embedding": jax.random.normal(jax.random.PRNGKey(seed), (11, WIDTH), jnp.float32) * .02,
    "joint_residual": jnp.zeros((WIDTH, 32 * 18), jnp.float32),
  }


def _shape(value: Any, expected: tuple[int, ...], name: str) -> None:
  if tuple(value.shape) != expected:
    raise ValueError(f"{name} must have shape {expected}, got {value.shape}")


def _causal_mask() -> Any:
  # Match the author's last global block: causal across states, all three
  # same-state tokens visible to one another.  Never attend to a future state.
  mask = jnp.tri(STEPS * 3)
  starts = jnp.arange(STEPS) * 3
  mask = mask.at[starts, starts + 1].set(1)
  mask = mask.at[starts, starts + 2].set(1)
  return mask.at[starts + 1, starts + 2].set(1)


def forward_adapter(
  adapter_params: Mapping[str, Any], base_template: Mapping[str, Any],
  tokens: Any, last_positions: Any, time_features: Any, hand_cards: Any,
  non_native_mask: Any, cfg: Any,
) -> dict[str, Any]:
  """Apply frozen original global block plus cadence-gated new residuals.

  Shapes: tokens B×150×192, last B, time B×50×3, hand B×4, mask B.
  Outputs are logits (slot B×4; delay B×21; joint B×4×32×18;
  legacy_x B×18; legacy_y B×32).  No softmax, legal-mask renormalization,
  action forcing or threshold changes occur here.  ``cfg`` is the original
  StARConfig, with n_embd_global=192 and pred_card_idx=True / four-slot heads.
  The author checkout must be importable when this function is first called.
  """
  # Lazy import avoids loading author detector/runtime dependencies at import.
  from katacr.policy.offline.starformer import TransformerBlock

  tokens = jnp.asarray(tokens)
  last_positions = jnp.asarray(last_positions)
  time_features = jnp.asarray(time_features)
  hand_cards = jnp.asarray(hand_cards)
  non_native_mask = jnp.asarray(non_native_mask)
  if tokens.ndim != 3:
    raise ValueError("tokens must be a rank-three batch")
  batch = tokens.shape[0]
  _shape(tokens, (batch, STEPS * 3, WIDTH), "tokens")
  _shape(last_positions, (batch,), "last_positions")
  _shape(time_features, (batch, STEPS, 3), "time_features")
  _shape(hand_cards, (batch, 4), "hand_cards")
  _shape(non_native_mask, (batch,), "non_native_mask")
  if not jnp.issubdtype(last_positions.dtype, jnp.integer) or not jnp.issubdtype(hand_cards.dtype, jnp.integer):
    raise ValueError("last_positions and hand_cards must be integer arrays")
  if cfg.n_embd_global != WIDTH:
    raise ValueError("adapter requires the original 192-wide global block")
  expected = {"time_projection": (3, WIDTH), "slot_residual": (WIDTH, 4),
              "delay_residual": (WIDTH, 21), "card_embedding": (11, WIDTH),
              "joint_residual": (WIDTH, 32 * 18)}
  if set(adapter_params) != set(expected):
    raise ValueError("adapter tree must contain only the five declared new arrays")
  for name, shape in expected.items():
    _shape(adapter_params[name], shape, name)
  for name, size in zip(HEAD_KEYS, (4, 32, 18, 21)):
    _shape(base_template["heads"][name]["kernel"], (WIDTH, size), name)

  # stop_gradient is additional defense, not permission to place the base tree
  # in an optimizer: only adapter_params is the trainable model artifact.
  frozen = jax.tree_util.tree_map(jax.lax.stop_gradient, base_template)
  gate = non_native_mask.astype(jnp.bool_)
  time_delta = time_features @ adapter_params["time_projection"]
  time_delta = jnp.where(gate[:, None, None], time_delta, 0)
  adapted_tokens = tokens + jnp.repeat(time_delta, 3, axis=1)
  block = TransformerBlock(n_embd=WIDTH, n_head=cfg.n_head_global, cfg=cfg)
  features = block.apply({"params": frozen["block"]}, adapted_tokens, mask=_causal_mask(), train=False)
  features = features.reshape(batch, STEPS, 3, WIDTH)
  valid_last = (last_positions >= 0) & (last_positions < STEPS)
  features = features[jnp.arange(batch), jnp.clip(last_positions, 0, STEPS - 1), 1:, :]
  # JAX indexing otherwise silently clips/wraps invalid indices.  Invalid
  # anchors must fail the caller's finite check, not impersonate a real state.
  features = jnp.where(valid_last[:, None, None], features, jnp.nan)
  features = nn.LayerNorm().apply({"params": frozen["norm"]}, features)
  card_hidden, arena_hidden = features[:, 0], features[:, 1]
  base_slot = card_hidden @ frozen["heads"]["Dense_3"]["kernel"]
  legacy_y = arena_hidden @ frozen["heads"]["Dense_4"]["kernel"]
  legacy_x = arena_hidden @ frozen["heads"]["Dense_5"]["kernel"]
  base_delay = arena_hidden @ frozen["heads"]["Dense_6"]["kernel"]
  slot = base_slot + jnp.where(gate[:, None], card_hidden @ adapter_params["slot_residual"], 0)
  delay = base_delay + jnp.where(gate[:, None], arena_hidden @ adapter_params["delay_residual"], 0)
  base_joint = legacy_y[:, None, :, None] + legacy_x[:, None, None, :]
  valid_hand = jnp.all((hand_cards >= 0) & (hand_cards < 11), axis=-1)
  embeddings = jnp.take(adapter_params["card_embedding"], jnp.clip(hand_cards, 0, 10), axis=0)
  conditional = jnp.tanh(arena_hidden[:, None, :] + embeddings)
  residual = (conditional @ adapter_params["joint_residual"]).reshape(batch, 4, 32, 18)
  residual = jnp.where(valid_hand[:, None, None, None], residual, jnp.nan)
  joint = base_joint + jnp.where(gate[:, None, None, None], residual, 0)
  outputs = {"slot": slot, "delay": delay, "joint": joint,
             "legacy_x": legacy_x, "legacy_y": legacy_y}
  # Invalid card IDs are not permission to fall back to native legacy decode.
  # Reject the complete input row for either cadence, while retaining exact
  # legacy outputs for every native row with valid input.
  input_valid = valid_last & valid_hand
  return {key: jnp.where(input_valid.reshape((batch,) + (1,) * (value.ndim - 1)), value, jnp.nan)
          for key, value in outputs.items()}


def decode_heads(outputs: Mapping[str, Any], non_native_mask: Any) -> dict[str, Any]:
  """Decode zero-based slot and x/y/delay, retaining exact native tie behavior.

  Non-native positions use the chosen slot's joint distribution.  Native
  positions always use the original independent x/y argmax; flattened joint
  arithmetic is not allowed to change their ties by roundoff.  Nonfinite model
  outputs produce -1 in every decoded field, never a seemingly valid action.
  """
  slot_logits = jnp.asarray(outputs["slot"])
  if slot_logits.ndim != 2 or slot_logits.shape[-1] != 4:
    raise ValueError("slot logits must have shape (B,4)")
  batch = slot_logits.shape[0]
  _shape(outputs["delay"], (batch, 21), "delay")
  _shape(outputs["joint"], (batch, 4, 32, 18), "joint")
  _shape(outputs["legacy_x"], (batch, 18), "legacy_x")
  _shape(outputs["legacy_y"], (batch, 32), "legacy_y")
  mask = jnp.asarray(non_native_mask, dtype=jnp.bool_)
  _shape(mask, (batch,), "non_native_mask")
  slot = jnp.argmax(slot_logits, axis=-1)
  chosen = outputs["joint"][jnp.arange(batch), slot].reshape(batch, 32 * 18)
  location = jnp.argmax(chosen, axis=-1)
  valid = (jnp.all(jnp.isfinite(slot_logits), -1) &
           jnp.all(jnp.isfinite(outputs["delay"]), -1) &
           jnp.all(jnp.isfinite(outputs["legacy_x"]), -1) &
           jnp.all(jnp.isfinite(outputs["legacy_y"]), -1) &
           (~mask | jnp.all(jnp.isfinite(outputs["joint"]), axis=(1, 2, 3))))
  decoded = {"slot": slot,
             "x": jnp.where(mask, location % 18, jnp.argmax(outputs["legacy_x"], axis=-1)),
             "y": jnp.where(mask, location // 18, jnp.argmax(outputs["legacy_y"], axis=-1)),
             "delay": jnp.argmax(outputs["delay"], axis=-1)}
  return {key: jnp.where(valid, value, -1) for key, value in decoded.items()}
