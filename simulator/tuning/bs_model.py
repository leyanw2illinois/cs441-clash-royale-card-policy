"""Board-state extension of the event policy (agent E, 2026-12-07).

BSPolicy = EventPolicy + a board encoder over the live units of both sides (entity row, kind, side, x, y, hp fraction,
log hp, age, deploy time) and the six towers.  The board enters through zero-initialised linear maps gated by
has_board: (1) added to the ctx token before the transformer, (2) added to the ctx vector and the 4 hand vectors after
it, (3) a card-conditioned spatial term on the placement logits from a small CNN over a unit raster.  With the injection
maps at zero (warm start) or has_board = 0 (human rows) the outputs equal the base EventPolicy exactly.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import EventPolicy, W, H   # event_policy/model.py (vendored copy is identical)

U_MAX = 64
N_KIND = 16
N_UF = 6
BOARD_KEYS = ("u_row", "u_kind", "u_side", "u_f", "t_f", "has_board")


class BSPolicy(EventPolicy):
  def __init__(self, n_cards, cost, n_rows, db=128, blayers=2, **kw):
    super().__init__(n_cards, cost, **kw)
    assert self.kin is None and self.pos_mode == "joint"
    d = self.d
    self.bs_cfg = {"n_rows": int(n_rows), "db": int(db), "blayers": int(blayers)}
    self.b_row = nn.Embedding(n_rows + 1, db, padding_idx=0)
    self.b_kind = nn.Embedding(N_KIND, db, padding_idx=0)
    self.b_side = nn.Embedding(3, db, padding_idx=0)
    self.b_ex = nn.Embedding(W, db)
    self.b_ey = nn.Embedding(H, db)
    self.b_f = nn.Linear(N_UF, db)
    self.b_cls = nn.Linear(12, db)
    self.b_cls0 = nn.Parameter(torch.zeros(db))
    lay = nn.TransformerEncoderLayer(db, 4, 4 * db, 0.1, activation="gelu", batch_first=True, norm_first=True)
    self.b_enc = nn.TransformerEncoder(lay, blayers, enable_nested_tensor=False)
    self.b_norm = nn.LayerNorm(db)
    self.inj_ctx = nn.Linear(db, d)
    self.inj_g = nn.Linear(db, d)
    self.inj_hand = nn.Linear(db, d)
    self.r_cnn = nn.Sequential(nn.Conv2d(5, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 32, 3, padding=1), nn.GELU())
    self.r_q = nn.Linear(2 * d + db, 32)
    for m in (self.inj_ctx, self.inj_g, self.inj_hand, self.r_q):
      nn.init.zeros_(m.weight)
      nn.init.zeros_(m.bias)
    self._bs = None

  def new_params(self):
    return [p for n, p in self.named_parameters() if n.split(".")[0].startswith(("b_", "inj_", "r_"))]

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
    cls = (self.b_cls(b["t_f"].float()) + self.b_cls0).unsqueeze(1)
    x = torch.cat([cls, tok], 1)
    pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), row == 0], 1)
    z = self.b_norm(self.b_enc(x, src_key_padding_mask=pad))[:, 0]
    valid = (row > 0).float()
    own, en = (side == 1).float() * valid, (side == 2).float() * valid
    hpf, lhp = uf[..., 2], uf[..., 3]
    vals = torch.stack([own * hpf, en * hpf, own, en, en * lhp], 1)               # (B, 5, U)
    idx = (cy * W + cx).unsqueeze(1).expand(-1, 5, -1)
    R = torch.zeros(B, 5, H * W, device=x.device, dtype=vals.dtype).scatter_add_(2, idx, vals)
    Fm = self.r_cnn(R.view(B, 5, H, W))
    return z, Fm, hb

  def encode(self, b):
    self._bs = bs = self.board(b)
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
    e_own = b["ctx"][:, 5:6] * 10.0
    cost = self.cost[b["hand"]]
    aff = torch.stack([(e_own - cost) / 10.0, (e_own >= cost).float()], -1)
    hand = self.card(b["hand"]) + self.var(b["hand_var"]) + self.afford(aff) + self.typ.weight[2]
    nxt = (self.card(b["next"]) + self.typ.weight[3]).unsqueeze(1)
    c0 = self.ctx(b["ctx"]) + self.typ.weight[0]
    if bs is not None:
      c0 = c0 + bs[2].unsqueeze(1) * self.inj_ctx(bs[0])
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
    return g, hv

  def placement(self, g, hand, card_idx):
    sel = hand[torch.arange(hand.shape[0], device=hand.device), card_idx]
    logits = self.pos_head(torch.cat([sel, g], -1)).float()
    bs = self._bs
    if bs is not None:
      z, Fm, hb = bs
      q = self.r_q(torch.cat([sel, g, z.to(sel.dtype)], -1))
      add = torch.einsum("bc,bchw->bhw", q.float(), Fm.float()).reshape(g.shape[0], H * W)
      logits = logits + hb.unsqueeze(1) * add
    return F.log_softmax(logits, -1)


def bs_mirror(b):
  """Left-right mirror of the board keys (history / label part: train.mirror)."""
  if "u_f" not in b:
    return b
  b = dict(b)
  uf = b["u_f"].clone()
  valid = b["u_row"] > 0
  uf[..., 0] = torch.where(valid, 1.0 - uf[..., 0] - 1e-6, uf[..., 0])
  b["u_f"] = uf
  tf = b["t_f"].clone()
  perm = [1, 0, 2, 4, 3, 5, 7, 6, 8, 10, 9, 11]
  b["t_f"] = tf[:, perm]
  return b


def build(ck, n_rows, dev, db=128, blayers=2):
  """BSPolicy from a plain EventPolicy checkpoint (warm start) or a BS checkpoint (ck['bs'] present)."""
  from data import cost_of
  a = ck["args"]
  cards = ck["vocab"]
  cost = [0, 3] + [cost_of(c) for c in cards[2:]]
  cfg = ck.get("bs") or {"n_rows": n_rows, "db": db, "blayers": blayers}
  m = BSPolicy(len(cards), cost, cfg["n_rows"], db=cfg["db"], blayers=cfg["blayers"], d=a["d"], layers=a["layers"],
               heads=a.get("heads", 4), drop=a["drop"], use_opp=not a.get("no_opp", False),
               use_pos=not a.get("no_pos", False), use_hist=not a.get("no_hist", False),
               pos_mode=a.get("pos_mode", "joint"))
  missing, unexpected = m.load_state_dict(ck["state"], strict=False)
  assert not unexpected, unexpected
  if "bs" not in ck:
    assert all(k.split(".")[0].startswith(("b_", "inj_", "r_")) for k in missing), missing
  else:
    assert not missing, missing
  return m.to(dev)


def featurize(E, towers, maxhp, t, first_seen):
  """One decision's board in the model frame.  E: dict of entity arrays (id, kind, side, row, x, y, hp, max_hp,
  deploy_ms) in the seat's own frame (side 0 own, 1 enemy) or None; towers / maxhp: 6 values in TOWER_KEYS order;
  first_seen: dict id -> first time seen (updated here).  Returns dict of numpy arrays for one row."""
  row = np.zeros(U_MAX, np.int16); kind = np.zeros(U_MAX, np.int8); side = np.zeros(U_MAX, np.int8)
  uf = np.zeros((U_MAX, N_UF), np.float32)
  if E is not None and len(E["row"]):
    n = min(len(E["row"]), U_MAX)
    order = np.argsort(np.where(E["kind"] >= 3, 1, 0), kind="stable")[:n]   # kinds 1/2 (troops, buildings) first
    for j, q in enumerate(order):
      row[j] = int(E["row"][q]) + 1
      kind[j] = min(int(E["kind"][q]) + 1, N_KIND - 1)
      side[j] = 1 if int(E["side"][q]) == 0 else 2
      uid = int(E["id"][q])
      if uid not in first_seen:
        first_seen[uid] = t
      x = float(E["x"][q]) / 1000.0
      y = 32.0 - float(E["y"][q]) / 1000.0
      hp, mh = float(E["hp"][q]), float(E["max_hp"][q])
      uf[j] = (min(max(x / W, 0.0), 0.999999), min(max(y / H, 0.0), 0.999999), hp / mh if mh > 0 else 0.0,
               math.log1p(max(hp, 0.0)) / 9.0, min((t - first_seen[uid]) / 30.0, 1.0), float(E["deploy_ms"][q]) / 2000.0)
  tw = np.asarray(towers, np.float64); mx = np.asarray(maxhp, np.float64)
  t_f = np.concatenate([np.where(mx > 0, tw / np.maximum(mx, 1), 0.0), np.log1p(np.maximum(tw, 0)) / 9.0]).astype(np.float32)
  return {"u_row": row, "u_kind": kind, "u_side": side, "u_f": uf, "t_f": t_f, "has_board": np.float32(1.0)}
