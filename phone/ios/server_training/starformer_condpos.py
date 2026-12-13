"""StARformer with a card-conditioned joint position head (warm-startable).

Upstream predicts select (from the card token) and y, x (from the arena token)
in parallel: the position never knows which card is being played, and y / x
are independent marginals (argmax y and argmax x can come from different
modes, e.g. left-lane y with right-lane x).  Held-out: given the right card,
the cell is within 1 tile only ~21% of the time.

Here, on top of the unchanged upstream heads,
  joint[y, x] = y_logit[y] + x_logit[x] + delta(arena_tok, card_tok, card_embed(chosen card))[y, x]
where the chosen card is the expert's (teacher forcing, training) or the
model's own argmax slot (inference).  ``delta``'s output layer is zero-initialised,
so with base weights joint = y + x, softmax(joint) = softmax(y) x softmax(x),
the joint cross-entropy equals the upstream CE_y + CE_x and the argmax cell is
the upstream one: training starts exactly from the base model.

Default outputs keep the upstream interface (select, y, x, delay) so the eval
script and the live runtime need no change beyond picking the class:
y = max-marginal of joint over x, x = joint row at argmax y, hence
(argmax y, argmax x) = argmax joint for the model's chosen card.
All new modules are explicitly named ``condpos_*``; upstream auto-names
(Dense_0, Embed_3, ...) are unchanged, so base checkpoints load (merge_params).
"""
import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
from einops import rearrange

from katacr.policy.offline.starformer import Dense, Embed, StARBlock, StARConfig, StARformer  # noqa: F401


class StARformerCondPos(StARformer):

  @nn.compact
  def __call__(self, s, a, r, timestep, train=True, target_select=None, return_joint=False):
    cfg = self.cfg
    nl, ng = cfg.n_embd_local, cfg.n_embd_global
    arena, arena_mask, cards, elixir = s['arena'], s['arena_mask'], s['cards'], s['elixir']
    card_ids = cards
    B, N, H, W = arena.shape[:-1]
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
    # ---- card-conditioned joint position (new, explicitly named) ----
    assert cfg.pred_card_idx, "condpos assumes slot-index selection (pred_card_idx)"
    slot = target_select if target_select is not None else jnp.argmax(select, -1)
    slot = jax.lax.stop_gradient(jnp.clip(slot.astype(jnp.int32), 0, 3))
    chosen = jnp.take_along_axis(card_ids, (slot + 1)[..., None], -1)[..., 0]           # (B, N) card id
    c_emb = nn.Embed(cfg.n_cards, 64, embedding_init=nn.initializers.normal(stddev=0.02),
                     name="condpos_card_embed")(chosen)
    h = jnp.concatenate([arena, card, c_emb], -1)
    h = nn.gelu(nn.Dense(256, kernel_init=nn.initializers.normal(stddev=0.02), name="condpos_hidden")(h))
    delta = nn.Dense(32 * 18, kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros,
                     name="condpos_joint")(h).reshape(B, N, 32, 18)
    joint = y[..., :, None] + x[..., None, :] + delta                                    # (B, N, 32, 18)
    if return_joint:
      return select, y, x, delay, joint
    y_out = joint.max(-1)                                                                 # max-marginal
    best_y = jnp.argmax(y_out, -1)
    x_out = jnp.take_along_axis(joint, best_y[..., None, None], -2)[..., 0, :]
    return select, y_out, x_out, delay
