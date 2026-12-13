"""Dead reckoning: "where is that unit NOW?" from the play history alone.

The replays only record plays (card, time, cell).  A human watching the game also sees the Giant walk towards the
bridge; the model does not.  This module estimates, for every play in the history, where the unit should be at the
query time if nothing stopped it: troops walk (ground troops via the bridge of their lane, air troops straight) to the
princess tower of their lane at their nominal speed; spells / units that appear at the target (Miner, Goblin Barrel)
"arrive" after a fixed delay; buildings stay and expire.  The result is a small feature vector per history token
(time to river, time to tower, estimated cell, building life left, ...).  It adds no information the transformer
could not derive from (card, age, cell), only an inductive bias - whether it helps is an ablation (--kin).

Speeds are the game's public speed classes (slow 45 / medium 60 / fast 90 / very fast 120 tiles per minute); ranges
and lifetimes are approximate and survival is unknown, so everything here is nominal ("if still alive").
Frame: 18 x 32 cells, enemy king at y = 0, ours at y = 31; river at y = 16; princess towers at x = 3.5 / 14.5,
y = 6.5 (theirs) / 25.5 (ours).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from data import COST

SLOW, MED, FAST, VFAST = 0.75, 1.0, 1.5, 2.0          # tiles / s
DEPLOY = 1.0                                           # deploy time of troops (s)

# card: (speed, range, air, targets_buildings_only)
TROOPS = {
  "archer-queen": (MED, 5, 0, 0), "archers": (MED, 5, 0, 0), "baby-dragon": (FAST, 3.5, 1, 0),
  "balloon": (MED, 0, 1, 1), "bandit": (FAST, 0, 0, 0), "barbarians": (MED, 0, 0, 0), "bats": (VFAST, 0, 1, 0),
  "battle-healer": (MED, 0, 0, 0), "battle-ram": (MED, 0, 0, 1), "berserker": (FAST, 0, 0, 0),
  "bomber": (MED, 4.5, 0, 0), "boss-bandit": (FAST, 0, 0, 0), "bowler": (SLOW, 4, 0, 0),
  "cannon-cart": (FAST, 5.5, 0, 0), "dark-prince": (MED, 0, 0, 0), "dart-goblin": (VFAST, 6.5, 0, 0),
  "electro-dragon": (MED, 3.5, 1, 0), "electro-giant": (SLOW, 0, 0, 1), "electro-spirit": (VFAST, 2.5, 0, 0),
  "electro-wizard": (FAST, 5, 0, 0), "elite-barbarians": (VFAST, 0, 0, 0), "elixir-golem": (SLOW, 0, 0, 1),
  "executioner": (MED, 4.5, 0, 0), "fire-spirit": (VFAST, 2.5, 0, 0), "firecracker": (FAST, 6, 0, 0),
  "fisherman": (MED, 0, 0, 0), "flying-machine": (FAST, 6, 1, 0), "giant": (SLOW, 0, 0, 1),
  "giant-skeleton": (MED, 0, 0, 0), "goblin-demolisher": (MED, 5, 0, 0), "goblin-gang": (VFAST, 0, 0, 0),
  "goblin-giant": (MED, 0, 0, 1), "goblin-machine": (MED, 0, 0, 0), "goblins": (VFAST, 0, 0, 0),
  "goblinstein": (MED, 0, 0, 0), "golden-knight": (FAST, 0, 0, 0), "golem": (SLOW, 0, 0, 1),
  "guards": (FAST, 0, 0, 0), "heal-spirit": (VFAST, 2.5, 0, 0), "hog-rider": (VFAST, 0, 0, 1),
  "hunter": (MED, 4, 0, 0), "ice-golem": (SLOW, 0, 0, 1), "ice-spirit": (VFAST, 2.5, 0, 0),
  "ice-wizard": (MED, 5.5, 0, 0), "inferno-dragon": (MED, 3.5, 1, 0), "knight": (MED, 0, 0, 0),
  "lava-hound": (SLOW, 0, 1, 1), "little-prince": (MED, 5.5, 0, 0), "lumberjack": (VFAST, 0, 0, 0),
  "magic-archer": (MED, 7, 0, 0), "mega-knight": (MED, 0, 0, 0), "mega-minion": (MED, 0, 1, 0),
  "mighty-miner": (MED, 0, 0, 0), "mini-pekka": (FAST, 0, 0, 0), "minion-horde": (FAST, 0, 1, 0),
  "minions": (FAST, 0, 1, 0), "monk": (MED, 0, 0, 0), "mother-witch": (MED, 5.5, 0, 0),
  "musketeer": (MED, 6, 0, 0), "night-witch": (MED, 0, 0, 0), "pekka": (SLOW, 0, 0, 0),
  "phoenix": (FAST, 0, 1, 0), "prince": (FAST, 0, 0, 0), "princess": (MED, 9, 0, 0),
  "ram-rider": (MED, 0, 0, 1), "rascals": (MED, 0, 0, 0), "royal-ghost": (FAST, 0, 0, 0),
  "royal-giant": (SLOW, 5, 0, 1), "royal-hogs": (VFAST, 0, 0, 1), "royal-recruits": (MED, 0, 0, 0),
  "skeleton-army": (FAST, 0, 0, 0), "skeleton-barrel": (MED, 0, 1, 1), "skeleton-dragons": (FAST, 3.5, 1, 0),
  "skeleton-king": (MED, 0, 0, 0), "skeletons": (FAST, 0, 0, 0), "sparky": (SLOW, 5, 0, 0),
  "spear-goblins": (VFAST, 5, 0, 0), "suspicious-bush": (FAST, 0, 0, 1), "three-musketeers": (MED, 6, 0, 0),
  "valkyrie": (MED, 0, 0, 0), "wall-breakers": (VFAST, 0, 0, 1), "witch": (MED, 5.5, 0, 0),
  "wizard": (MED, 5.5, 0, 0), "zappies": (MED, 4.5, 0, 0),
}
# card: lifetime (s)
BUILDINGS = {
  "barbarian-hut": 30, "bomb-tower": 30, "cannon": 30, "elixir-collector": 65, "furnace": 28, "goblin-cage": 20,
  "goblin-hut": 30, "inferno-tower": 30, "mortar": 30, "tesla": 30, "tombstone": 30, "x-bow": 30, "goblin-drill": 10,
}
# card: (delay before it lands / takes effect, how long it stays relevant after that) - spells and "drop" units
DROPS = {
  "arrows": (1.0, 0), "barbarian-barrel": (0.5, 6), "clone": (0.5, 0), "earthquake": (0.5, 3), "fireball": (1.5, 0),
  "freeze": (0.5, 4), "giant-snowball": (1.0, 0), "goblin-barrel": (2.0, 6), "goblin-curse": (0.5, 6),
  "graveyard": (2.0, 9), "lightning": (1.5, 0), "mirror": (0.5, 0), "poison": (0.5, 8), "rage": (0.5, 6),
  "rocket": (2.5, 0), "royal-delivery": (2.0, 6), "the-log": (0.5, 1), "tornado": (0.5, 1), "void": (1.0, 4),
  "zap": (0.3, 0), "vines": (0.5, 2), "miner": (1.5, 8),
}
N_FEAT = 18
RIVER, TOWER_Y, LANE_L, LANE_R = 16.0, 25.5, 3.5, 14.5
ARR_EDGES = torch.tensor([-8.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0])


def card_table(cards):
  """(n_vocab, 9) float table: troop, air, bt, building, drop, speed, range, life, delay."""
  t = torch.zeros(len(cards), 9)
  unknown = []
  for i, c in enumerate(cards):
    if c in TROOPS:
      s, r, air, bt = TROOPS[c]
      t[i] = torch.tensor([1, air, bt, 0, 0, s, r, 0, 0])
    elif c in BUILDINGS:
      t[i] = torch.tensor([0, 0, 0, 1, 0, 0, 0, BUILDINGS[c], 1.0 if c == "goblin-drill" else 0.0])
    elif c in DROPS:
      t[i] = torch.tensor([0, 0, 0, 0, 1, 0, 0, DROPS[c][1], DROPS[c][0]])
    elif i >= 2:
      unknown.append(c)
      t[i] = torch.tensor([1, 0, 0, 0, 0, MED, 0, 0, 0])          # unknown card: assume a medium ground troop
  return t, unknown


class Kin(nn.Module):
  """Per-token dead-reckoning features.  Inputs are the tensors of data.tensorize (h_x / h_y are cell + 1)."""

  def __init__(self, cards):
    super().__init__()
    table, self.unknown = card_table(cards)
    self.register_buffer("table", table, persistent=False)
    self.register_buffer("cost", torch.tensor([0.0, 3.0] + [float(COST.get(c, 3)) for c in cards[2:]]), persistent=False)
    self.register_buffer("edges", ARR_EDGES.clone(), persistent=False)

  def forward(self, h_card, h_who, age, h_x, h_y):
    """age in seconds.  Returns feats (B, K, N_FEAT), arrival-time bucket (B, K) long, estimated y cell + 1 (B, K)."""
    a = self.table[h_card]
    troop, air, bt, bld, drop, speed, rng, life, delay = a.unbind(-1)
    valid = (h_card > 0).float()
    own = h_who == 1
    xc, yc = h_x.float() - 0.5, h_y.float() - 0.5                        # cell centres
    yy = torch.where(own, 32.0 - yc, yc)                                # frame in which the unit walks towards +y
    bx = torch.where(xc < 9.0, LANE_L, LANE_R)
    far = (troop > 0) & (air == 0) & (yy < RIVER)                       # ground troop that still has to cross a bridge
    d1 = torch.sqrt((xc - bx) ** 2 + (RIVER - yy) ** 2)                 # ... distance to that bridge
    ds = torch.sqrt((xc - bx) ** 2 + (TOWER_Y - yy) ** 2)               # straight distance to the lane's tower
    d_total = torch.where(far, d1 + (TOWER_Y - RIVER), ds)
    d_goal = (d_total - (1.5 + rng)).clamp(min=0.0)                     # stop when the tower is in range
    frac_river = ((RIVER - yy) / (TOWER_Y - yy).clamp(min=1e-3)).clamp(0.0, 1.0)
    d_river = torch.where(far, d1, ds * frac_river)
    sp = speed.clamp(min=0.1)
    moved = speed * (age - DEPLOY).clamp(min=0.0)
    go = torch.minimum(moved, d_goal)
    t_arr = (d_goal - moved) / sp                                       # > 0: still on its way; < 0: arrived that long ago
    t_riv = (d_river - moved) / sp
    seg1 = (go / d1.clamp(min=1e-3)).clamp(max=1.0)
    y_far = torch.where(go <= d1, yy + (RIVER - yy) * seg1, RIVER + (go - d1))
    f = go / d_total.clamp(min=1e-3)
    y_now = torch.where(far, y_far, yy + (TOWER_Y - yy) * f)
    x_now = torch.where(far, xc + (bx - xc) * seg1, xc + (bx - xc) * f)
    is_t = troop > 0
    y_now = torch.where(is_t, y_now, yy)
    x_now = torch.where(is_t, x_now, xc)
    y_now = torch.where(own, 32.0 - y_now, y_now)                       # back to the viewer's frame
    t_arr = torch.where(is_t, t_arr, torch.where(drop > 0, delay - age, torch.zeros_like(age)))
    t_riv = torch.where(is_t, t_riv, torch.zeros_like(age))
    left = delay + life - age                                           # buildings / lingering spells: time left
    mover = ((troop + drop) > 0).float()
    feats = torch.stack([
      troop, air, bt, bld, drop,
      mover * t_arr.clamp(-20, 20) / 10.0, mover * (t_arr <= 0).float(), mover * (t_arr.abs() <= 1.5).float(),
      troop * t_riv.clamp(-20, 20) / 10.0, troop * (t_riv <= 0).float(),
      (bld + drop) * (left > 0).float(), (bld + drop) * left.clamp(0, 60) / 30.0,
      y_now / 32.0, x_now / 18.0, (x_now < 9.0).float(), speed / 2.0, rng / 6.0, self.cost[h_card] / 8.0,
    ], -1) * valid.unsqueeze(-1)
    arr_b = (torch.bucketize(t_arr, self.edges) + 1) * (h_card > 0).long() * (mover > 0).long()
    y_b = (y_now.clamp(0.0, 31.99).long() + 1) * (h_card > 0).long()
    return feats, arr_b, y_b, {"t_arr": t_arr, "t_riv": t_riv, "x_now": x_now, "y_now": y_now, "left": left}


def aggregates(kin, b):
  """Hand-made threat summary for the classical baselines: (B, 16).  ``b`` = batch of tensorize() tensors."""
  age = b["h_agef"].float() * 60.0
  feats, _, _, r = kin(b["h_card"], b["h_who"], age, b["h_x"], b["h_y"])
  a = kin.table[b["h_card"]]
  troop, bt, bld, drop = a[..., 0], a[..., 2], a[..., 3], a[..., 4]
  opp, own = (b["h_who"] == 2).float(), (b["h_who"] == 1).float()
  cost = kin.cost[b["h_card"]]
  fresh = (age < 45.0).float()
  mover = ((troop + drop) > 0).float() * fresh
  out = []
  for lane in (0, 1):
    in_lane = ((r["x_now"] < 9.0) if lane == 0 else (r["x_now"] >= 9.0)).float()
    m = opp * mover * in_lane
    t = torch.where(m > 0, r["t_arr"].clamp(-10, 20), torch.full_like(age, 20.0))
    near = m * ((r["t_arr"] <= 3.0) & (r["t_arr"] >= -10.0)).float()
    out += [t.min(1).values / 10.0, near.sum(1) / 3.0, (near * cost).sum(1) / 10.0, (near * bt).sum(1)]
  m = opp * troop * fresh
  t = torch.where(m > 0, r["t_riv"].clamp(-10, 20), torch.full_like(age, 20.0))
  out += [t.min(1).values / 10.0, (m * (r["t_riv"] <= 0).float() * (r["t_arr"] > -10).float()).sum(1) / 3.0]
  ob = own * bld * (r["left"] > 0).float()
  out += [ob.max(1).values, (ob * r["left"]).max(1).values / 30.0]
  mo = own * troop * fresh
  out += [(mo * (r["t_riv"] <= 0).float() * (r["t_arr"] > -6).float()).sum(1) / 3.0,
          (mo * (r["t_arr"] > 0).float() * cost).sum(1) / 10.0]
  ob2 = opp * bld * (r["left"] > 0).float()
  out += [ob2.max(1).values, (opp * drop * (r["t_arr"] > -2).float() * (r["t_arr"] <= 2).float()).sum(1)]
  return torch.stack(out, 1)
