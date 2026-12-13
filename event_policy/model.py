"""Event-sequence policy: transformer over the play history + hand, pointer head over the hand,
card-conditioned placement heat-map head."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

W, H = 18, 32


class EventPolicy(nn.Module):
  def __init__(self, n_cards, cost, d=128, layers=3, heads=4, drop=0.15, use_opp=True, use_pos=True,
               use_hist=True, pos_mode="joint", kin=None):
    super().__init__()
    self.d, self.use_opp, self.use_pos, self.use_hist, self.pos_mode = d, use_opp, use_pos, use_hist, pos_mode
    self.card = nn.Embedding(n_cards, d, padding_idx=0)
    self.who = nn.Embedding(3, d, padding_idx=0)
    self.var = nn.Embedding(3, d)
    self.age = nn.Embedding(24, d, padding_idx=0)
    self.ex = nn.Embedding(W + 1, d, padding_idx=0)
    self.ey = nn.Embedding(H + 1, d, padding_idx=0)
    self.rank = nn.Embedding(13, d, padding_idx=0)
    self.typ = nn.Embedding(4, d)               # 0 ctx, 1 history, 2 hand, 3 next
    self.agef = nn.Linear(1, d)
    self.ctx = nn.Sequential(nn.Linear(12, d), nn.GELU(), nn.Linear(d, d))
    self.afford = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
    self.register_buffer("cost", torch.as_tensor(cost, dtype=torch.float32))
    self.kin = kin                              # optional dead-reckoning features (kin.Kin); zero-initialised, so a
    if kin is not None:                         # checkpoint trained without them behaves identically when loaded
      from kin import N_FEAT
      self.kin_mlp = nn.Sequential(nn.Linear(N_FEAT, d), nn.GELU(), nn.Linear(d, d))
      self.kin_arr = nn.Embedding(14, d, padding_idx=0)
      self.kin_y = nn.Embedding(H + 1, d, padding_idx=0)
      for m in (self.kin_mlp[2].weight, self.kin_mlp[2].bias, self.kin_arr.weight, self.kin_y.weight):
        nn.init.zeros_(m)
    layer = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, activation="gelu", batch_first=True, norm_first=True)
    self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
    self.norm = nn.LayerNorm(d)
    self.drop = nn.Dropout(drop)
    self.card_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, 1))
    if pos_mode == "joint":
      self.pos_head = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, W * H))
    else:                                        # "indep": KataCR-style, card-blind, separate y / x heads
      self.pos_y = nn.Linear(d, H)
      self.pos_x = nn.Linear(d, W)

  def encode(self, b):
    B = b["hand"].shape[0]
    hc = b["h_card"]
    pad = hc == 0
    if not self.use_opp:
      pad = pad | (b["h_who"] == 2)
    if not self.use_hist:
      pad = torch.ones_like(pad)
    h = self.card(hc) + self.who(b["h_who"]) + self.var(b["h_var"]) + self.age(b["h_age"]) + self.rank(b["h_rank"]) \
        + self.agef(b["h_agef"].unsqueeze(-1)) + self.typ.weight[1]
    if self.use_pos:
      h = h + self.ex(b["h_x"]) + self.ey(b["h_y"])
    if self.kin is not None:
      kf, arr_b, y_b, _ = self.kin(hc, b["h_who"], b["h_agef"].float() * 60.0, b["h_x"], b["h_y"])
      h = h + self.kin_mlp(kf) + self.kin_arr(arr_b) + self.kin_y(y_b)
    e_own = b["ctx"][:, 5:6] * 10.0
    cost = self.cost[b["hand"]]                                        # (B, 4)
    aff = torch.stack([(e_own - cost) / 10.0, (e_own >= cost).float()], -1)
    hand = self.card(b["hand"]) + self.var(b["hand_var"]) + self.afford(aff) + self.typ.weight[2]
    nxt = (self.card(b["next"]) + self.typ.weight[3]).unsqueeze(1)
    ctx = (self.ctx(b["ctx"]) + self.typ.weight[0]).unsqueeze(1)
    x = torch.cat([ctx, h, hand, nxt], 1)
    mask = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), pad,
                      torch.zeros(B, 5, dtype=torch.bool, device=x.device)], 1)
    x = self.norm(self.enc(self.drop(x), src_key_padding_mask=mask))
    K = hc.shape[1]
    return x[:, 0], x[:, 1 + K: 5 + K]                                  # ctx vector, 4 hand vectors

  def forward(self, b, card_idx=None):
    """Returns card logits (B, 4) and placement log-probs (B, H*W) for ``card_idx`` (default: label)."""
    g, hand = self.encode(b)
    card_logits = self.card_head(torch.cat([hand, g.unsqueeze(1).expand_as(hand)], -1)).squeeze(-1)
    if card_idx is None:
      card_idx = b["label"]
    pos = self.placement(g, hand, card_idx)
    return card_logits, pos

  def placement(self, g, hand, card_idx):
    if self.pos_mode == "joint":
      sel = hand[torch.arange(hand.shape[0], device=hand.device), card_idx]
      return F.log_softmax(self.pos_head(torch.cat([sel, g], -1)).float(), -1)
    ly, lx = F.log_softmax(self.pos_y(g), -1), F.log_softmax(self.pos_x(g), -1)
    return (ly.unsqueeze(2) + lx.unsqueeze(1)).reshape(g.shape[0], H * W)

  def all_placements(self, b):
    """Placement log-probs for each of the 4 hand cards: (B, 4, H*W)."""
    g, hand = self.encode(b)
    card_logits = self.card_head(torch.cat([hand, g.unsqueeze(1).expand_as(hand)], -1)).squeeze(-1)
    out = [self.placement(g, hand, torch.full((hand.shape[0],), k, device=hand.device, dtype=torch.long)) for k in range(4)]
    return card_logits, torch.stack(out, 1)
