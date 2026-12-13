"""StARformer + static unit/card attributes (warm-startable).

Identical to katacr.policy.offline.starformer.StARformer.__call__ except two
additions, both through explicitly named, zero-initialised projections:
* unit class embedding (8-d per arena cell) += Dense(attr(cls));
* hand card embeddings (global ng/6 and local n_embd_local) += Dense(attr(card)).
With zero kernels and biases the model computes exactly the base function,
so base checkpoints load into it unchanged (merge_params) and training only
learns how much to use the attributes.  Explicit names keep every auto-named
base submodule (Embed_0, Dense_3, ...) unchanged.
"""
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
from einops import rearrange

from katacr.policy.offline.starformer import Dense, Embed, StARBlock, StARConfig, StARformer  # noqa: F401
from katacr.constants.label_list import unit_list
from unit_attributes import card_table, unit_table

IDX2CARD = {"0": "cannon", "1": "empty", "2": "fireball", "3": "hog-rider", "4": "ice-golem", "5": "ice-spirit",
            "6": "ice-spirit-evolution", "7": "musketeer", "8": "skeletons", "9": "skeletons-evolution", "10": "the-log"}
UNIT_ATTR = unit_table(unit_list)      # (n_unit + 1, D); index -1 wraps to the zero row
CARD_ATTR = card_table(IDX2CARD)       # (n_cards, D)
ZDense = lambda n, name: nn.Dense(n, kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros, name=name)


class StARformerAttr(StARformer):

  @nn.compact
  def __call__(self, s, a, r, timestep, train=True):
    cfg = self.cfg
    nl, ng = cfg.n_embd_local, cfg.n_embd_global
    arena, arena_mask, cards, elixir = s['arena'], s['arena_mask'], s['cards'], s['elixir']
    B, N, H, W = arena.shape[:-1]
    cls_idx, bel = arena[..., 0], arena[..., 1]
    cls = Embed(cfg.n_unit + 1, 8)(cls_idx)
    cls = cls + ZDense(8, "unit_attr_proj")(jnp.asarray(UNIT_ATTR)[cls_idx])
    bel = bel[..., None]
    bar1 = arena[..., -2 * cfg.n_bar_size:-cfg.n_bar_size].reshape(B, N, H, W, cfg.bar_size[1], cfg.bar_size[0], -1)
    bar1 = jnp.array(bar1, np.float32) / 255.
    bar2 = arena[..., -cfg.n_bar_size:].reshape(B, N, H, W, cfg.bar_size[1], cfg.bar_size[0], -1)
    bar2 = jnp.array(bar2, np.float32) / 255.
    bar1 = cfg.CNN(cfg.bar_cfg)(bar1).mean(-1)[..., 0, :]
    bar2 = cfg.CNN(cfg.bar_cfg)(bar2).mean(-1)[..., 0, :]
    arena = jnp.concatenate([cls, bel, bar1, bar2], -1)
    arena = arena * arena_mask[..., None]
    pos_embd = nn.Embed(2 * N, ng, embedding_init=nn.initializers.zeros)(jnp.arange(2 * N))[None, ...]
    ng6 = ng // 6
    card_attr = jnp.asarray(CARD_ATTR)[cards]                                   # (B, N, 5, D)
    cards_g = Embed(cfg.n_cards, ng6)(cards) + ZDense(ng6, "card_attr_proj_g")(card_attr)
    cards_g = cards_g.reshape(B, N, -1)
    elixir_g = Embed(cfg.n_elixir + 1, ng6)(elixir)
    z1 = jnp.concatenate([cards_g, elixir_g], -1)
    z2 = nn.Sequential([
      cfg.CNN(cfg.arena_cfg),
      lambda x: x.reshape(B, N, -1),
      Dense(ng)
    ])(arena)
    xg = jnp.concatenate([z1, z2], -1).reshape(B, 2 * N, ng) + pos_embd
    select, pos = a['select'], a['pos']
    card_embd_local = Embed(cfg.n_cards, nl)
    if cfg.pred_card_idx:
      select = Embed(5, nl)(select).reshape(B, N, 1, nl)
    else:
      select = card_embd_local(select).reshape(B, N, 1, nl)
    pos = Embed(32 * 18 + 1, nl)(pos[..., 0] * 18 + pos[..., 1]).reshape(B, N, 1, nl)
    a = jnp.concatenate([select, pos], -2)
    cards = card_embd_local(cards) + ZDense(nl, "card_attr_proj_l")(card_attr)
    elixir = Embed(cfg.n_elixir + 1, nl)(elixir).reshape(B, N, 1, nl)
    p1, p2 = self.cfg.patch_size
    arena = rearrange(arena, 'B N (H p1) (W p2) C -> B N (H W) (p1 p2 C)', p1=p1, p2=p2)
    P = H * W // p1 // p2
    img_embd = nn.Embed(P, nl, embedding_init=nn.initializers.zeros)(jnp.arange(P))
    arena = Dense(nl)(arena) + img_embd
    s = jnp.concatenate([arena, cards, elixir], -2)
    r = nn.tanh(Dense(nl)(jnp.expand_dims(r, -1))).reshape(B, N, 1, nl)
    xl = jnp.concatenate([a, s, r], 2)
    time_embd = nn.Embed(cfg.max_timestep + 1, nl, embedding_init=nn.initializers.zeros)(timestep).reshape(B, N, 1, nl)
    xl = xl + time_embd.repeat(xl.shape[2], 2)
    xl = nn.Dropout(cfg.p_drop_embd)(xl, deterministic=not train)
    xg = nn.Dropout(cfg.p_drop_embd)(xg, deterministic=not train)
    for _ in range(cfg.n_block):
      xl, xg = StARBlock(cfg=self.cfg)(xl, xg, train)
    xg = nn.LayerNorm()(xg).reshape(B, N, 2, ng)
    card, arena = xg[..., 0, :], xg[..., 1, :]
    if cfg.pred_card_idx:
      select = Dense(4, use_bias=False)(card)
    else:
      select = Dense(cfg.n_cards, use_bias=False)(card)
    y = Dense(32, use_bias=False)(arena)
    x = Dense(18, use_bias=False)(arena)
    delay = Dense(cfg.max_delay + 1, use_bias=False)(arena)
    return select, y, x, delay


def merge_params(attr_params, base_params):
  """Base checkpoint params into an attr model's params; new projections keep their zeros."""
  import flax
  out = flax.core.unfreeze(attr_params)
  base = flax.core.unfreeze(base_params)
  missing = []

  def put(dst, src, path):
    for k, v in src.items():
      if k not in dst:
        missing.append("/".join(path + [k])); continue
      if isinstance(v, dict):
        put(dst[k], v, path + [k])
      else:
        assert dst[k].shape == v.shape, f"shape mismatch at {'/'.join(path + [k])}"
        dst[k] = v
  put(out, base, [])
  if missing:
    raise KeyError(f"base params absent from attr model: {missing[:5]}")
  new = sorted(k for k in out if k not in base)
  return out, new
