"""Exact-weight, opt-in per-frame encoder cache for the author StARformer.

The author's local transformers never read other time steps or the global
branch.  Their CNN embeddings and all local projections can therefore be
reused for an unchanged complete (state, previous action, RTG, timestep).
The global transformers are still recomputed over the entire original
50-step window, including original position embeddings and causal masks.
No attention KV state, policy history, weight, dtype, or author file changes.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import sys
import textwrap
import time
import types
from collections import OrderedDict
from typing import Any


AUDITED_SOURCE_SHA256 = "ca2ce3d8ba9ec44a5d7c944e8ffd51898545eae75beb19b190b90184429f5674"
STATE_KEYS = ("arena", "arena_mask", "cards", "elixir")
ACTION_KEYS = ("select", "pos")


def _encoder_ast(source: str) -> ast.Module:
  tree = ast.parse(textwrap.dedent(source))
  if len(tree.body) != 1 or not isinstance(tree.body[0], ast.ClassDef) or tree.body[0].name != "StARformer":
    raise ValueError("expected exactly the audited StARformer class")
  cls = tree.body[0]
  methods = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__call__"]
  if len(methods) != 1:
    raise ValueError("expected one StARformer forward")
  method = methods[0]
  new_body = []
  found_global = found_loop = 0
  for node in method.body:
    # Retain creation of the positional Embed so following automatic Embed
    # scopes remain exactly the author's.  Do not add it to cached features;
    # the full-window decoder adds fresh positions on every call.
    if (isinstance(node, ast.Assign) and len(node.targets) == 1 and
        isinstance(node.targets[0], ast.Name) and node.targets[0].id == "xg" and
        isinstance(node.value, ast.BinOp) and isinstance(node.value.op, ast.Add) and
        isinstance(node.value.right, ast.Name) and node.value.right.id == "pos_embd"):
      node = copy.deepcopy(node)
      node.value = node.value.left
      found_global += 1
    if (isinstance(node, ast.For) and isinstance(node.iter, ast.Call) and
        isinstance(node.iter.func, ast.Name) and node.iter.func.id == "range" and
        ast.unparse(node.iter) == "range(cfg.n_block)"):
      if ast.unparse(node.body[0]) != "xl, xg = StARBlock(cfg=self.cfg)(xl, xg, train)":
        raise ValueError("unexpected coupling in author local/global loop")
      new_body.extend(ast.parse("""local_tokens = []
for index in range(cfg.n_block):
  xl, projection = LocalOnlyStARBlock(cfg=self.cfg, name=f"StARBlock_{index}")(xl, train=train)
  local_tokens.append(projection)
return xg, jnp.stack(local_tokens, axis=0)
""").body)
      found_loop += 1
      break
    new_body.append(node)
  if found_global != 1 or found_loop != 1:
    raise ValueError("audited encoder split patterns were not found exactly once")
  method.body = new_body
  cls.body = [node for node in cls.body if not isinstance(node, ast.FunctionDef) or node is method]
  # A one-frame encoder still reads the original 100-row position table;
  # this value is only instantiated for naming, not added to its return.
  for node in ast.walk(method):
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and
        isinstance(node.func.value, ast.Name) and node.func.value.id == "nn" and
        node.func.attr == "Embed" and node.args and
        ast.unparse(node.args[0]) == "2 * N"):
      node.args[0] = ast.parse("2 * cfg.n_step", mode="eval").body
  return ast.fix_missing_locations(tree)


HELPER_SOURCE = """
class LocalOnlyStARBlock(nn.Module):
  cfg: StARConfig
  @nn.compact
  def __call__(self, xl, train=False):
    B, N, M, nl = xl.shape
    xl = TransformerBlock(n_embd=self.cfg.n_embd_local,
      n_head=self.cfg.n_head_local, cfg=self.cfg,
      name="TransformerBlock_0")(xl.reshape(B*N, M, nl), train=train).reshape(B, N, M, nl)
    zg = Dense(self.cfg.n_embd_global, name="Dense_0")(xl.reshape(B, N, 1, M*nl))
    return xl, zg

class GlobalOnlyStARBlock(nn.Module):
  cfg: StARConfig
  @nn.compact
  def __call__(self, projection, xg, train=False):
    B, N, _, ng = projection.shape
    N2 = xg.shape[1]
    zg = jnp.concatenate([projection, xg.reshape(B, N, 2, ng)], -2).reshape(B, 3*N, ng)
    mask = jnp.tri(N+N2)
    mask = mask.at[jnp.arange(N)*3, jnp.arange(N)*3+1].set(1)
    mask = mask.at[jnp.arange(N)*3, jnp.arange(N)*3+2].set(1)
    mask = mask.at[jnp.arange(N)*3+1, jnp.arange(N)*3+2].set(1)
    zg = TransformerBlock(n_embd=ng, n_head=self.cfg.n_head_global,
      cfg=self.cfg, name="TransformerBlock_1")(zg, mask=mask, train=train)
    return zg.reshape(B, N, 3, ng)[..., 1:, :].reshape(B, N2, ng)

class CachedGlobalStARformer(nn.Module):
  cfg: StARConfig
  @nn.compact
  def __call__(self, xg, local_tokens, train=False):
    cfg = self.cfg
    B, N2, ng = xg.shape
    N = N2 // 2
    pos_embd = nn.Embed(2*cfg.n_step, ng,
      embedding_init=nn.initializers.zeros, name="Embed_1")(jnp.arange(2*N))[None, ...]
    xg = xg + pos_embd
    xg = nn.Dropout(cfg.p_drop_embd)(xg, deterministic=not train)
    for index in range(cfg.n_block):
      xg = GlobalOnlyStARBlock(cfg=cfg, name=f"StARBlock_{index}")(local_tokens[index], xg, train)
    xg = nn.LayerNorm(name="LayerNorm_0")(xg).reshape(B, N, 2, ng)
    card, arena = xg[..., 0, :], xg[..., 1, :]
    select = Dense(4 if cfg.pred_card_idx else cfg.n_cards,
      use_bias=False, name="Dense_3")(card)
    y = Dense(32, use_bias=False, name="Dense_4")(arena)
    x = Dense(18, use_bias=False, name="Dense_5")(arena)
    delay = Dense(cfg.max_delay+1, use_bias=False, name="Dense_6")(arena)
    return select, y, x, delay
"""


def clone_cached_models(author_model: Any) -> tuple:
  """Fail closed on source changes and instantiate isolated original scopes."""
  author_class = type(author_model)
  author_module = sys.modules.get(author_class.__module__)
  if author_module is None or author_class.__name__ != "StARformer":
    raise ValueError("expected the imported author StARformer")
  source_path = inspect.getsourcefile(author_class)
  from pathlib import Path
  if not source_path or hashlib.sha256(Path(source_path).read_bytes()).hexdigest() != AUDITED_SOURCE_SHA256:
    raise ValueError("author StARformer source differs from the independently audited implementation")
  if author_model.cfg.cnn_mode != "cnn_blocks" or not author_model.cfg.pred_card_idx:
    raise ValueError("cache adapter only supports the audited cnn_blocks slot-index checkpoint")
  source = inspect.getsource(author_class)
  module_name = "_katacr_frame_cache_" + hashlib.sha256(source.encode()).hexdigest()[:16]
  isolated = types.ModuleType(module_name)
  isolated.__dict__.update(author_module.__dict__)
  isolated.__name__ = module_name
  isolated.__file__ = __file__
  sys.modules[module_name] = isolated
  exec(compile(HELPER_SOURCE, __file__, "exec"), isolated.__dict__)
  exec(compile(_encoder_ast(source), __file__, "exec"), isolated.__dict__)
  return isolated.StARformer(author_model.cfg), isolated.CachedGlobalStARformer(author_model.cfg)


def frame_fingerprint(states: dict, actions: dict, rtgs: Any, timesteps: Any, index: int) -> str:
  """Bind all encoder inputs, including action repairs, dtype, and shape."""
  import numpy as np
  digest = hashlib.sha256()
  for key, value in [*(("state/"+key, states[key]) for key in STATE_KEYS),
                     *(("action/"+key, actions[key]) for key in ACTION_KEYS),
                     ("rtg", rtgs), ("timestep", timesteps)]:
    frame = np.ascontiguousarray(value[:, index:index+1])
    digest.update(key.encode())
    digest.update(str(frame.shape).encode())
    digest.update(frame.dtype.str.encode())
    digest.update(frame.tobytes())
  return digest.hexdigest()


class PolicyFrameCache:
  """Full-window callable compatible with PolicyRuntime._forward.

  Construct after immutable checkpoint restoration.  ``prewarm`` must be
  called before live capture; ``forward`` refuses an unwarmed decoder shape.
  Complete-input hashes tolerate history shifts and previous-action repairs.
  Cache values are bounded and are invalidated when parameter identity changes.
  """
  def __init__(self, author_model: Any, params: Any):
    import jax
    encoder, decoder = clone_cached_models(author_model)
    self._encode = jax.jit(lambda parameters, states, actions, rtgs, times:
      encoder.apply({"params": parameters}, states, actions, rtgs, times, train=False))
    self._decode = jax.jit(lambda parameters, global_tokens, local_tokens:
      decoder.apply({"params": parameters}, global_tokens, local_tokens, train=False))
    self.n_step = int(author_model.cfg.n_step)
    self.n_block = int(author_model.cfg.n_block)
    self.params = params
    self._cache = OrderedDict()
    self._warmed = set()
    self.last_metadata = {}

  def reset(self) -> None:
    self._cache.clear()
    self.last_metadata = {}

  def _validate(self, params, states, actions, rtgs, timesteps):
    import numpy as np
    if params is not self.params:
      self.reset()
      self._warmed.clear()
      raise ValueError("cache parameters changed; recreate and prewarm the adapter")
    if set(states) != set(STATE_KEYS) or set(actions) != set(ACTION_KEYS):
      raise ValueError("cache requires the complete original state and action inputs")
    values = [*states.values(), *actions.values(), rtgs, timesteps]
    if any(not isinstance(value, np.ndarray) or value.ndim < 2 or
           value.shape[:2] != (1, self.n_step) for value in values):
      raise ValueError("cache only accepts one complete original-length CPU input window")
    if any(not np.isfinite(value).all() for value in values):
      raise ValueError("cache input must be finite")

  @staticmethod
  def _one_frame(states, actions, rtgs, timesteps, index):
    return ({key: value[:, index:index+1] for key, value in states.items()},
            {key: value[:, index:index+1] for key, value in actions.items()},
            rtgs[:, index:index+1], timesteps[:, index:index+1])

  def prewarm(self, params, states, actions, rtgs, timesteps) -> dict:
    import jax
    import jax.numpy as jnp
    self._validate(params, states, actions, rtgs, timesteps)
    started = time.perf_counter()
    encoded = self._encode(params, *self._one_frame(states, actions, rtgs, timesteps, 0))
    global_tokens, local_tokens = encoded
    example_global = jnp.concatenate([global_tokens]*self.n_step, axis=1)
    example_local = jnp.concatenate([local_tokens]*self.n_step, axis=2)
    jax.device_get(self._decode(params, example_global, example_local))
    self._cache[frame_fingerprint(states, actions, rtgs, timesteps, 0)] = encoded
    self._warmed.add(self.n_step)
    # Populate the caller's actual initial history before capture begins,
    # not merely a repeated compile-only example.  Even enabling on a rich
    # full window cannot cause a cold 50-frame cache fill during battle.
    jax.device_get(self.forward(params, states, actions, rtgs, timesteps))
    return {"ready": True, "window_steps": self.n_step, "encoder_steps": 1,
            "cache_entries": len(self._cache),
            "initial_history_fully_encoded": True,
            "elapsed_ms": (time.perf_counter()-started)*1000}

  def forward(self, params, states, actions, rtgs, timesteps):
    import jax.numpy as jnp
    self._validate(params, states, actions, rtgs, timesteps)
    if self.n_step not in self._warmed:
      raise RuntimeError("frame cache must be prewarmed before inference")
    started = time.perf_counter()
    global_frames, local_frames = [], []
    hits = misses = 0
    for index in range(self.n_step):
      key = frame_fingerprint(states, actions, rtgs, timesteps, index)
      if key in self._cache:
        encoded = self._cache.pop(key)
        hits += 1
      else:
        encoded = self._encode(params, *self._one_frame(states, actions, rtgs, timesteps, index))
        misses += 1
      self._cache[key] = encoded
      global_frames.append(encoded[0])
      local_frames.append(encoded[1])
      while len(self._cache) > 2*self.n_step:
        self._cache.popitem(last=False)
    logits = self._decode(params, jnp.concatenate(global_frames, axis=1),
                          jnp.concatenate(local_frames, axis=2))
    self.last_metadata = {"status": "warmed_full_window", "window_steps": self.n_step,
      "cache_hits": hits, "cache_misses": misses, "cache_entries": len(self._cache),
      "host_dispatch_ms": (time.perf_counter()-started)*1000}
    return logits
