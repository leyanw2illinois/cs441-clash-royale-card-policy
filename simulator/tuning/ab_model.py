"""Hero-ability + human-visible-information extension of the board-state policy (ab_, 2026-12-07).

ABPolicy = BSPolicy (bs_model.py, unchanged) + three additions, every one entering through zero-initialised maps or a
padding row, so a warm-started ABPolicy equals its BS checkpoint exactly while no ability token is in the history:
  1. h_abl (B, K): ability activations as history tokens (card = hero base card, who own / opp, no cell, h_abl = 1),
     embedded by a_hist (row 0 = padding = exact zeros).  Same token format as event_policy/cache/abl_hf.npz.
  2. An "info" encoder over what a human sees or can infer and the BS model lacks: exact (fractional) own elixir, elixir
     phase (1x / 2x / 3x from crforge full_bar_ms), overtime, battle clock, crowns, own hand forms (evo / hero), own
     cycle queue (the 3 cards behind `next`, ordered as far as the player can know), the opponent's revealed cards
     (crforge enemy_seen) with inferred cycle position (opp plays since its last play, likely-in-hand flag, time since),
     crforge's enemy-elixir COUNT (tracked from visible plays incl. ability costs, never the truth), ability counts of
     both sides.  Injected like the board (ctx token before the transformer, ctx + hand vectors after), gate has_info.
     Per-unit extras u_x (ability cast recency, shield, "is my ability unit") enter the board tokens via ux_f (zero).
  3. An ability head: per ability slot j (crforge has 2), logit of p_W = P(own ability j is activated within the next
     W = 2 s | state).  Base part from (ctx vector g, hero card embedding, human-available hero features: time since
     the hero's last deployment, deployments, elixir, time) - trainable on human FirstLight rows; plus a board / info
     part (zero-init last layer, gate has_board) over the board summary, the info summary and live slot features (unit
     alive, hp, position, enemies near, charges, cooldown).  The card / placement heads are untouched.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import bs_model as BM
from model import W, H

W_ABL = 2.0                       # seconds: target "ability j fires within W_ABL s"
N_IS = 30                         # info scalars
N_IT = 11                         # info tokens: 3 own-cycle + 8 enemy-seen
N_TF = 6                          # info token features
N_UX = 3                          # extra unit features
N_HF = 6                          # human-available hero features per slot
N_SF = 12                         # live slot features (sim only)
INFO_KEYS = ("i_s", "i_card", "i_tf", "u_x", "has_info")
ABL_KEYS = ("a_hero", "a_hf", "a_sf", "a_avail")
AB_PREFIX = ("a_", "i_", "ux_")


def _zero(m):
  nn.init.zeros_(m.weight)
  nn.init.zeros_(m.bias)


class ABPolicy(BM.BSPolicy):
  def __init__(self, n_cards, cost, n_rows, db=128, blayers=2, di=128, **kw):
    super().__init__(n_cards, cost, n_rows, db=db, blayers=blayers, **kw)
    d = self.d
    self.ab_cfg = {"di": int(di), "w_abl": W_ABL}
    self.a_hist = nn.Embedding(2, d, padding_idx=0)
    self.ux_f = nn.Linear(N_UX, db)
    _zero(self.ux_f)
    self.i_card = nn.Embedding(n_cards, di, padding_idx=0)
    self.i_typ = nn.Embedding(3, di)
    self.i_tf = nn.Linear(N_TF, di)
    self.i_s = nn.Sequential(nn.Linear(N_IS, di), nn.GELU(), nn.Linear(di, di))
    lay = nn.TransformerEncoderLayer(di, 4, 2 * di, 0.1, activation="gelu", batch_first=True, norm_first=True)
    self.i_enc = nn.TransformerEncoder(lay, 1, enable_nested_tensor=False)
    self.i_norm = nn.LayerNorm(di)
    self.i_ctx, self.i_g, self.i_hand = nn.Linear(di, d), nn.Linear(di, d), nn.Linear(di, d)
    for m in (self.i_ctx, self.i_g, self.i_hand):
      _zero(m)
    self.a_hf = nn.Linear(N_HF, d)
    self.a_mlp = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 1))
    nn.init.constant_(self.a_mlp[2].bias, -3.0)            # prior: rarely fire
    self.a_bmlp = nn.Sequential(nn.Linear(db + di + N_SF, d), nn.GELU(), nn.Linear(d, 1))
    _zero(self.a_bmlp[2])
    self.register_buffer("a_bias", torch.zeros(()))          # calibration offset on the ability logit
    self.register_buffer("a_tok", torch.zeros(()))           # 0 (warm start): ability tokens are padding; set to 1 by
                                                             # ab_pretrain once a_hist has been trained on human rows
    self._inf = None

  def ab_params(self):
    return [p for n, p in self.named_parameters() if n.split(".")[0].startswith(AB_PREFIX)]

  # ------------------------------------------------------------------ board (BSPolicy.board + u_x)
  def board(self, b):
    if "has_board" not in b:
      return None
    hb = b["has_board"].float()
    if not bool((hb > 0).any()):
      return None
    row, kind, side, uf = b["u_row"].long(), b["u_kind"].long(), b["u_side"].long(), b["u_f"].float()
    B, U = row.shape
    cx = (uf[..., 0] * W).long().clamp(0, W - 1)
    cy = (uf[..., 1] * H).long().clamp(0, H - 1)
    tok = self.b_row(row) + self.b_kind(kind) + self.b_side(side) + self.b_ex(cx) + self.b_ey(cy) + self.b_f(uf)
    if "u_x" in b:
      tok = tok + self.ux_f(b["u_x"].float())
    cls = (self.b_cls(b["t_f"].float()) + self.b_cls0).unsqueeze(1)
    x = torch.cat([cls, tok], 1)
    pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), row == 0], 1)
    z = self.b_norm(self.b_enc(x, src_key_padding_mask=pad))[:, 0]
    valid = (row > 0).float()
    own, en = (side == 1).float() * valid, (side == 2).float() * valid
    hpf, lhp = uf[..., 2], uf[..., 3]
    vals = torch.stack([own * hpf, en * hpf, own, en, en * lhp], 1)
    idx = (cy * W + cx).unsqueeze(1).expand(-1, 5, -1)
    R = torch.zeros(B, 5, H * W, device=x.device, dtype=vals.dtype).scatter_add_(2, idx, vals)
    Fm = self.r_cnn(R.view(B, 5, H, W))
    return z, Fm, hb

  def info(self, b):
    if "has_info" not in b:
      return None
    hi = b["has_info"].float()
    if not bool((hi > 0).any()):
      return None
    B = hi.shape[0]
    ic = b["i_card"].long()
    typ = torch.ones_like(ic)
    typ[:, 3:] = 2
    s = (self.i_s(b["i_s"].float()) + self.i_typ.weight[0]).unsqueeze(1)
    tok = self.i_card(ic) + self.i_typ(typ) + self.i_tf(b["i_tf"].float())
    x = torch.cat([s, tok], 1)
    pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), ic == 0], 1)
    z = self.i_norm(self.i_enc(x, src_key_padding_mask=pad))[:, 0]
    return z, hi

  # ------------------------------------------------------------------ encoder (BSPolicy.encode + h_abl + info)
  def encode(self, b):
    self._bs = bs = self.board(b)
    self._inf = inf = self.info(b)
    B = b["hand"].shape[0]
    hc = b["h_card"]
    pad = hc == 0
    tok_on = bool(self.a_tok > 0)
    if "h_abl" in b and not tok_on:
      pad = pad | (b["h_abl"] > 0)
    if not self.use_opp:
      pad = pad | (b["h_who"] == 2)
    if not self.use_hist:
      pad = torch.ones_like(pad)
    h = self.card(hc) + self.who(b["h_who"]) + self.var(b["h_var"]) + self.age(b["h_age"]) + self.rank(b["h_rank"]) \
        + self.agef(b["h_agef"].unsqueeze(-1)) + self.typ.weight[1]
    if self.use_pos:
      h = h + self.ex(b["h_x"]) + self.ey(b["h_y"])
    if "h_abl" in b and tok_on:
      h = h + self.a_hist(b["h_abl"].long())
    e_own = b["ctx"][:, 5:6] * 10.0
    cost = self.cost[b["hand"]]
    aff = torch.stack([(e_own - cost) / 10.0, (e_own >= cost).float()], -1)
    hand = self.card(b["hand"]) + self.var(b["hand_var"]) + self.afford(aff) + self.typ.weight[2]
    nxt = (self.card(b["next"]) + self.typ.weight[3]).unsqueeze(1)
    c0 = self.ctx(b["ctx"]) + self.typ.weight[0]
    if bs is not None:
      c0 = c0 + bs[2].unsqueeze(1) * self.inj_ctx(bs[0])
    if inf is not None:
      c0 = c0 + inf[1].unsqueeze(1) * self.i_ctx(inf[0])
    x = torch.cat([c0.unsqueeze(1), h, hand, nxt], 1)
    mask = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), pad,
                      torch.zeros(B, 5, dtype=torch.bool, device=x.device)], 1)
    x = self.norm(self.enc(self.drop(x), src_key_padding_mask=mask))
    K = hc.shape[1]
    g, hv = x[:, 0], x[:, 1 + K: 5 + K]
    if bs is not None:
      gate = bs[2].unsqueeze(1)
      g = g + gate * self.inj_g(bs[0])
      hv = hv + (gate * self.inj_hand(bs[0])).unsqueeze(1)
    if inf is not None:
      gi = inf[1].unsqueeze(1)
      g = g + gi * self.i_g(inf[0])
      hv = hv + (gi * self.i_hand(inf[0])).unsqueeze(1)
    self._g = g
    return g, hv

  # ------------------------------------------------------------------ ability head
  def ability_logits(self, b, g=None):
    """(B, 2) logits of p_W for the two ability slots (call after encode, or pass g)."""
    g = self._g if g is None else g
    hero = b["a_hero"].long()
    x = torch.cat([g.unsqueeze(1).expand(-1, 2, -1), self.card(hero), self.a_hf(b["a_hf"].float())], -1)
    lo = self.a_mlp(x).squeeze(-1).float()
    bs, inf = self._bs, self._inf
    if bs is not None and "a_sf" in b:
      B = g.shape[0]
      zi = inf[0] if inf is not None else torch.zeros(B, self.ab_cfg["di"], device=g.device, dtype=g.dtype)
      y = torch.cat([bs[0].unsqueeze(1).expand(-1, 2, -1), zi.unsqueeze(1).expand(-1, 2, -1), b["a_sf"].float()], -1)
      lo = lo + bs[2].unsqueeze(1) * self.a_bmlp(y).squeeze(-1).float()
    return lo + self.a_bias

  def forward_ab(self, b, card_idx=None):
    """card logits, placement log-probs for card_idx (default label), ability logits."""
    g, hand = self.encode(b)
    card_logits = self.card_head(torch.cat([hand, g.unsqueeze(1).expand_as(hand)], -1)).squeeze(-1)
    if card_idx is None:
      card_idx = b["label"].clamp(0, 3)
    pos = self.placement(g, hand, card_idx)
    return card_logits, pos, self.ability_logits(b, g)

  def all_with_ability(self, b):
    g, hand = self.encode(b)
    card_logits = self.card_head(torch.cat([hand, g.unsqueeze(1).expand_as(hand)], -1)).squeeze(-1)
    out = [self.placement(g, hand, torch.full((hand.shape[0],), k, device=hand.device, dtype=torch.long)) for k in range(4)]
    al = self.ability_logits(b, g) if "a_hero" in b else None
    return card_logits, torch.stack(out, 1), al


def ab_mirror(b):
  """Left-right mirror of every ab_ key (history / labels: train.mirror; board: bs_model.bs_mirror)."""
  b = BM.bs_mirror(b)
  if "a_sf" in b:
    b = dict(b)
    sf = b["a_sf"].clone()
    alive = sf[..., 2] > 0
    sf[..., 4] = torch.where(alive, 1.0 - sf[..., 4], sf[..., 4])
    b["a_sf"] = sf
  return b


def build(ck, dev, n_rows=None, di=128):
  """ABPolicy from a BS checkpoint (warm start: a_/i_/ux_ new) or an AB checkpoint (ck['ab'] present)."""
  from data import cost_of
  a = ck["args"]
  cards = ck["vocab"]
  cost = [0, 3] + [cost_of(c) for c in cards[2:]]
  assert "bs" in ck, "ab_ needs a board-state checkpoint"
  cfg = ck["bs"]
  acfg = ck.get("ab") or {"di": di}
  m = ABPolicy(len(cards), cost, cfg["n_rows"], db=cfg["db"], blayers=cfg["blayers"], di=acfg["di"], d=a["d"],
               layers=a["layers"], heads=a.get("heads", 4), drop=a["drop"], use_opp=not a.get("no_opp", False),
               use_pos=not a.get("no_pos", False), use_hist=not a.get("no_hist", False),
               pos_mode=a.get("pos_mode", "joint"))
  missing, unexpected = m.load_state_dict(ck["state"], strict=False)
  assert not unexpected, unexpected
  if "ab" not in ck:
    assert all(k.split(".")[0].startswith(AB_PREFIX) for k in missing), missing
  else:
    assert all(k in ("a_tok", "a_bias") for k in missing), missing     # buffers added later default to 0
  return m.to(dev)


def save(m, ck_src, path, extra_args=None):
  args = dict(ck_src["args"])
  args.update(extra_args or {})
  torch.save({"state": m.state_dict(), "vocab": ck_src["vocab"], "args": args, "bs": m.bs_cfg, "ab": m.ab_cfg}, path)


# ---------------------------------------------------------------------------------------------- features (numpy)
def hero_feats(hero_dt, hero_n, e_own, t):
  """N_HF human-available features of one slot (same definition for FirstLight rows and simulator rows)."""
  never = hero_dt < 0
  return np.array([0.0 if never else min(hero_dt, 60.0) / 30.0, float(never), min(hero_n, 5) / 5.0, e_own / 10.0,
                   t / 300.0, 1.0], np.float32)


def human_rows(D, idx, w_abl=W_ABL, t_avail=30.0):
  """Ability-head inputs / targets for abl_hf.npz rows idx: a_hero (n,2), a_hf (n,2,N_HF), a_avail (n,2), a_y (n,2).
  a_avail: hero deployed, last deployment <= t_avail s ago, its charge not yet used (no own ability token of that hero
  younger than the deployment in the 40-token history).  Needs D['_next_abl'] from next_ability_time()."""
  heroes = D["heroes"][idx].astype(np.int64)
  n_ = D["hero_n"][idx].astype(np.float32)
  dt = D["hero_dt"][idx].astype(np.float32)
  ctx = D["ctx"][idx]
  hc, hw, ha, age = D["h_card"][idx], D["h_who"][idx], D["h_abl"][idx], D["h_agef"][idx].astype(np.float32) * 60.0
  hf = np.zeros((len(idx), 2, N_HF), np.float32)
  avail = np.zeros((len(idx), 2), bool)
  for j in range(2):
    hf[:, j, 0] = np.where(dt[:, j] < 0, 0.0, np.minimum(dt[:, j], 60.0) / 30.0)
    hf[:, j, 1] = dt[:, j] < 0
    hf[:, j, 2] = np.minimum(n_[:, j], 5) / 5.0
    hf[:, j, 3] = ctx[:, 5]
    hf[:, j, 4] = ctx[:, 0]
    hf[:, j, 5] = 1.0
    used = ((hc == heroes[:, j:j + 1]) & (hw == 1) & (ha == 1) & (age < dt[:, j:j + 1] - 0.05)).any(1)
    avail[:, j] = (heroes[:, j] > 0) & (n_[:, j] > 0) & (dt[:, j] >= 0) & (dt[:, j] <= t_avail) & ~used
  tn = D["_next_abl"][idx]                       # (n, 2) seconds to the next own activation of hero j, inf if none
  y = (tn < w_abl).astype(np.float32)
  return {"a_hero": heroes, "a_hf": hf, "a_avail": avail, "a_y": y}


def next_ability_time(D):
  """(n, 2) seconds from each row to the next own activation (label 4) of heroes[:, j] in the same battle side
  (0 at the activation row itself), inf if none.  Rows are grouped by (battle_hash, side) in time order."""
  bh, sd, t = D["battle_hash"].astype(np.int64), D["side"].astype(np.int64), D["t_tick"].astype(np.float64) / 20.0
  n = len(bh)
  grp = np.concatenate([[0], np.cumsum((bh[1:] != bh[:-1]) | (sd[1:] != sd[:-1]))])
  lab, ah, heroes = D["label"], D["abl_hero"].astype(np.int64), D["heroes"].astype(np.int64)
  out = np.full((n, 2), np.inf, np.float32)
  ar = np.arange(n)
  for j in range(2):
    hit = (lab == 4) & (ah == heroes[:, j]) & (heroes[:, j] > 0)
    pos = np.where(hit, ar, n)
    nxt = np.minimum.accumulate(pos[::-1])[::-1]
    ok = nxt < n
    nx = np.where(ok, nxt, 0)
    ok &= grp[nx] == grp
    out[:, j] = np.where(ok, (t[nx] - t).astype(np.float32), np.inf)
  return out
