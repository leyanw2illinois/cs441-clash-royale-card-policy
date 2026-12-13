"""StARformer + opponent-state features (warm-startable).

Identical to katacr.policy.offline.starformer.StARformer.__call__ except that
``s['opp']`` (B, N, F_TOTAL floats from opp_features.opp_feature_vector:
opponent elixir estimate, last four opponent plays with age, other revealed
cards, card ids) is embedded and added, through explicitly named zero-init
projections, to
* the global card/elixir token (z1), and
* the local elixir token.
With zero projections the model computes exactly the base function, so base
checkpoints load unchanged (starformer_attr.merge_params) and training learns
how much to trust the (noisy, detector-derived) opponent features.
A missing ``s['opp']`` (author's get_state dummy, old callers) means zeros.
"""
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
from einops import rearrange

from katacr.policy.offline.starformer import Dense, Embed, StARBlock, StARConfig, StARformer  # noqa: F401
from opp_features import CARD_VOCAB_SIZE, F_IDS, F_TOTAL

ZDense = lambda n, name: nn.Dense(n, kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros, name=name)
OPP_NEW_PREFIXES = ("opp_",)


class StARformerOpp(StARformer):

  @nn.compact
  def __call__(self, s, a, r, timestep, train=True):
    cfg = self.cfg
    nl, ng = cfg.n_embd_local, cfg.n_embd_global
    arena, arena_mask, cards, elixir = s['arena'], s['arena_mask'], s['cards'], s['elixir']
    B, N, H, W = arena.shape[:-1]
    opp = s.get('opp') if hasattr(s, 'get') else None
    if opp is None:
      opp = jnp.zeros((B, N, F_TOTAL), jnp.float32)
    opp = jnp.asarray(opp, jnp.float32)
    opp_ids = jnp.clip(opp[..., F_TOTAL - F_IDS:].astype(jnp.int32), 0, CARD_VOCAB_SIZE - 1)
    opp_dense = opp[..., :F_TOTAL - F_IDS]
    opp_card = nn.Embed(CARD_VOCAB_SIZE, 8, name="opp_card_embed")(opp_ids).reshape(B, N, -1)
    opp_card = opp_card * (opp_ids > 0).repeat(8, -1).astype(jnp.float32)
    opp_h = nn.gelu(nn.Dense(64, name="opp_hidden")(jnp.concatenate([opp_dense, opp_card], -1)))

    cls, bel = arena[..., 0], arena[..., 1]
    cls = Embed(cfg.n_unit + 1, 8)(cls)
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
    cards_g = Embed(cfg.n_cards, ng6)(cards).reshape(B, N, -1)
    elixir_g = Embed(cfg.n_elixir + 1, ng6)(elixir)
    z1 = jnp.concatenate([cards_g, elixir_g], -1)
    z1 = z1 + ZDense(ng, "opp_proj_g")(opp_h)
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
    cards = card_embd_local(cards)
    elixir = Embed(cfg.n_elixir + 1, nl)(elixir).reshape(B, N, 1, nl)
    elixir = elixir + ZDense(nl, "opp_proj_l")(opp_h).reshape(B, N, 1, nl)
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
