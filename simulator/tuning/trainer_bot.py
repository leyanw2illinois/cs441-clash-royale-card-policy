"""Scripted "Training Camp trainer" for seat 1 (no live constraints, decides every 0.5 s on the true state).

Written from the trainer's OBSERVED behaviour in 90 phone games (not tuned against our bot):
  * does nothing until ~26-28 s (leaks), then opens a push; first push >= 8 elixir at ~30 s;
  * pushes of ~13 elixir (median), it spends essentially all its elixir;
  * first push in OUR right lane in ~68 % of games and tends to keep its lane (RRRR 22/90, LLLL 9/90);
  * Giant in front with support behind; Night Witch usually first seen at the back, Balloon / E-Wiz at the bridge;
  * per game ~ Giant 2, Balloon 1, Night Witch 2, Dark Prince 2.5, E-Wiz 1, Firecracker 2;
  * a simple defence: cheap answers (E-Wiz / Dark Prince / Bats) near its tower against our troops on its half, some of
    the time; Arrows on clumps of small units.
Revision v2 (after the first validation run, card mix only): E-Wiz was played 2.2 x per game (observed ~1) and
Firecracker 2.9 x (observed ~2), so their support / defence weights were lowered (v1: support E-Wiz 1.0, Firecracker
2.2; defence E-Wiz 3.0, Firecracker 1.0); and its first troop came at 15 s in a quarter of the games (observed
26-28 s) because v1 defended before its start time, so v2 does nothing at all before t_start.  Nothing was tuned
against our bot's results.
Per-game random parameters: start time, build-up threshold (8-10), lane persistence, support-card preferences,
defence probability.  All positions here are in the trainer's OWN seat frame (tile col 0-17, row 0 = its back line).
Our lane "R" (our x >= 9) is the trainer's col <= 8 side.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

COST = {"Giant": 5, "Balloon": 5, "DarkWitch": 4, "DarkPrince": 4, "Firecracker": 3, "ElectroWizard": 4, "Bats": 2,
        "Arrows": 3}
SLOT = 576
SMALL_UNITS = frozenset({"Skeleton", "IceSpirits", "Bat", "Goblin", "SpearGoblin", "Minion"})
# lane centre col in the trainer's frame for OUR-view lane
LANE_COL = {"R": 3, "L": 14}


class TrainerBot:
  def __init__(self, rng: np.random.Generator, *, p_first_right: float = 0.68, keep_range=(0.55, 0.9),
               start_range=(25.5, 28.5), build_choices=(8, 9, 10), push_median: float = 13.0, push_sigma: float = 0.35,
               push_clip=(8.0, 20.0), defend_range=(0.3, 0.6), p_arrows: float = 0.7, decision_dt: float = 0.5):
    self.rng = rng
    self.p_first_right = p_first_right
    self.p_keep = float(rng.uniform(*keep_range))
    self.t_start = float(rng.uniform(*start_range))
    self.build = int(rng.choice(build_choices))
    self.push_median, self.push_sigma, self.push_clip = push_median, push_sigma, push_clip
    self.p_defend = float(rng.uniform(*defend_range))
    self.p_arrows = p_arrows
    self.dt = decision_dt
    jit = lambda w: float(w * rng.uniform(0.7, 1.3))
    self.w_open = {"Giant": jit(6.0), "DarkPrince": jit(1.5), "DarkWitch": jit(1.5), "Balloon": jit(0.8),
                   "Firecracker": jit(0.6), "ElectroWizard": jit(0.4), "Bats": jit(0.3), "Arrows": 0.0}
    self.w_support = {"DarkPrince": jit(3.0), "DarkWitch": jit(2.4), "Firecracker": jit(1.4), "Giant": jit(1.6),
                      "Balloon": jit(1.0), "ElectroWizard": jit(0.5), "Bats": jit(0.9), "Arrows": 0.0}
    self.state = "idle"
    self.lane: Optional[str] = None
    self.lanes: List[str] = []
    self.push_start = self.push_spent = self.push_target = 0.0
    self.last_play_t = -99.0
    self.next_gap = 0.0
    self.giant_row: Optional[int] = None
    self.threat_seen = False
    self.defend_this_threat = False
    self.last_defence_t = -99.0
    self.arrowed_t = -99.0
    self.log: List[dict] = []

  # ------------------------------------------------------------------------------------------------ helpers
  def _pick(self, hand: Sequence[str], elixir: float, weights: Dict[str, float], need_afford=True) -> Optional[int]:
    cand = [(k, weights.get(c, 0.0)) for k, c in enumerate(hand) if weights.get(c, 0.0) > 0
            and (not need_afford or COST.get(c, 9) <= elixir + 1e-6)]
    if not cand:
      return None
    w = np.array([c[1] for c in cand])
    return int(cand[int(self.rng.choice(len(cand), p=w / w.sum()))][0])

  def _tile(self, mask: np.ndarray, slot: int, col: float, row: float) -> Optional[int]:
    seg = mask[1 + slot * SLOT: 1 + (slot + 1) * SLOT]
    idx = np.flatnonzero(seg)
    if len(idx) == 0:
      return None
    r, c = idx // 18, idx % 18
    j = int(np.argmin((r - row) ** 2 + (c - col) ** 2))
    return 1 + slot * SLOT + int(idx[j])

  def _place(self, card: str, lane: str) -> Tuple[float, float]:
    lc = LANE_COL[lane]
    inward = 1 if lc < 9 else -1                     # towards the middle
    r = self.rng
    if card == "Giant":
      return lc + inward * r.integers(0, 2), float(r.integers(9, 14))
    if card == "DarkWitch":
      return lc + inward * r.integers(0, 3), float(r.integers(1, 5))
    if card in ("Balloon", "ElectroWizard"):
      if self.giant_row is not None and card == "ElectroWizard":
        return lc + inward * r.integers(0, 2), float(max(1, self.giant_row - 2))
      return lc + inward * r.integers(0, 2), float(r.integers(12, 15))
    if card == "DarkPrince":
      base = self.giant_row - 2 if self.giant_row is not None else int(r.integers(8, 13))
      return lc + inward * r.integers(0, 2), float(max(1, base))
    if card == "Firecracker":
      return lc + inward * r.integers(0, 3), float(r.integers(4, 9))
    if card == "Bats":
      return lc + inward * r.integers(0, 2), float(r.integers(7, 12))
    return float(lc), 8.0

  def _new_lane(self) -> str:
    if self.lane is None:
      lane = "R" if self.rng.random() < self.p_first_right else "L"
    else:
      lane = self.lane if self.rng.random() < self.p_keep else ("L" if self.lane == "R" else "R")
    self.lanes.append(lane)
    return lane

  def _record(self, t, card, action, kind):
    self.log.append({"t": round(t, 2), "card": card, "kind": kind, "lane": self.lane, "action": int(action)})
    self.last_play_t = t

  # ------------------------------------------------------------------------------------------------ decision
  def act(self, t: float, elixir: float, hand: Sequence[str], mask: np.ndarray, units: Sequence[dict]) -> int:
    """units: entities in the TRAINER's frame: dicts name, side (0 own / 1 enemy = our bot), x, y (units), hp, kind."""
    if t < self.t_start:                           # v2: nothing at all before its start time (see the docstring)
      return 0
    a = self._defend(t, elixir, hand, mask, units)
    if a:
      return a
    if self.state == "idle":
      if elixir >= self.build - 1e-6 or elixir >= 9.6:
        k = self._pick(hand, elixir, self.w_open)
        if k is None:
          return 0
        self.lane = self._new_lane()
        card = hand[k]
        col, row = self._place(card, self.lane)
        a = self._tile(mask, k, col, row)
        if a is None:
          return 0
        self.state, self.push_start, self.push_spent = "push", t, float(COST[card])
        self.push_target = float(np.clip(self.rng.lognormal(np.log(self.push_median), self.push_sigma), *self.push_clip))
        self.giant_row = int(row) if card == "Giant" else None
        self.next_gap = float(self.rng.uniform(1.0, 3.0))
        self._record(t, card, a, "open")
        return a
      return 0
    # pushing
    if self.push_spent >= self.push_target - 1e-6 or t - self.push_start > 14.0:
      self.state = "idle"
      return 0
    if t - self.last_play_t < self.next_gap and elixir < 9.6:
      return 0
    k = self._pick(hand, elixir, self.w_support)
    if k is None:
      return 0
    card = hand[k]
    col, row = self._place(card, self.lane)
    a = self._tile(mask, k, col, row)
    if a is None:
      return 0
    if card == "Giant":
      self.giant_row = int(row)
    self.push_spent += COST[card]
    self.next_gap = float(self.rng.uniform(1.0, 3.0))
    self._record(t, card, a, "support")
    return a

  def _defend(self, t, elixir, hand, mask, units) -> int:
    enemy = [u for u in units if u["side"] == 1 and u["kind"] in (1, 2) and u["name"] not in ("KingTower", "PrincessTower")]
    on_half = [u for u in enemy if u["y"] < 16000]
    # Arrows on a clump of small units on its half (or right at its towers)
    if "Arrows" in hand and elixir >= 3 and t - self.arrowed_t > 4.0:
      small = [u for u in enemy if u["name"] in SMALL_UNITS and u["y"] < 18000]
      if len(small) >= 3:
        xs, ys = np.array([u["x"] for u in small]), np.array([u["y"] for u in small])
        best = max(range(len(small)), key=lambda i: int((np.hypot(xs - xs[i], ys - ys[i]) <= 2500).sum()))
        near = np.hypot(xs - xs[best], ys - ys[best]) <= 2500
        if near.sum() >= 3:
          self.arrowed_t = t
          if self.rng.random() < self.p_arrows:
            k = hand.index("Arrows")
            a = self._tile(mask, k, xs[near].mean() / 1000 - 0.5, ys[near].mean() / 1000 - 0.5)
            if a:
              self._record(t, "Arrows", a, "defend")
              return a
    if not on_half:
      self.threat_seen = False
      return 0
    if not self.threat_seen:                       # a new threat: decide once whether to answer it
      self.threat_seen = True
      self.defend_this_threat = self.rng.random() < self.p_defend
    if not self.defend_this_threat or t - self.last_defence_t < 3.0:
      return 0
    answers = {"ElectroWizard": 1.2, "DarkPrince": 2.5, "Bats": 2.0, "Firecracker": 0.5}
    k = self._pick(hand, elixir, answers)
    if k is None:
      return 0
    lead = min(on_half, key=lambda u: u["y"])     # deepest into its half
    col = lead["x"] / 1000.0
    row = max(2.0, lead["y"] / 1000.0 - 2.5)
    a = self._tile(mask, k, col, row)
    if a is None:
      return 0
    self.last_defence_t = t
    self.defend_this_threat = False
    self._record(t, hand[k], a, "defend")
    return a


class TrainerBotV3(TrainerBot):
  """Trainer v3 (2026-11-16): re-fitted to the 77 naturally ended phone games as seen through the bot's own decision
  ticks (calib_stats.py), not to our bot's results.  What the phone shows and v3 does:
    * a steady spender, not a burst pusher: the first unit is seen at 14.6 s (its bar is nearly full), the next ones
      at 24, 35, 46, 59 s (median gap 7-9 s, only 18 % of gaps under 3 s).  v3 plays its first card at 12.5-14.5 s and
      then one card whenever its elixir reaches a threshold drawn from ``theta_range`` (8-9.5) for each play.  The 13-elixir
      "pushes" of the phone analysis are these cards overlapping on our half;
    * placement follows its own lead troop in the lane: the first card at the back (first seen at y ~3), the next
      ones progressively further forward (y ~9, 11.5, 13): Night Witch / Firecracker behind the lead, Dark Prince and
      Giant with it, Balloon / E-Wiz at the bridge once the lead is past mid-field;
    * lanes: first lane on our right with p 0.68; each card keeps the lane with a per-game probability;
    * defence: on the phone a new trainer unit appears in our Hog's lane within 8 s after 60 % of our Hog plays
      (21 % in other 8-s windows; no such effect after our other bridge troops).  v3 answers a Hog Rider that is
      about to cross with probability ``p_resp`` (per game, from ``resp_range``) by a troop from its hand next to
      its tower in that lane;
    * the Bats card is a rare play (``bats_weight``): the phone's bats are explained by the Night Witch's spawns.
  v2 (burst pushes from 26-28 s, almost no defence) is kept above for the phase-2 results."""

  BEHIND = {"Giant": (0, 2), "DarkPrince": (0, 3), "DarkWitch": (2, 5), "Firecracker": (2, 5), "Balloon": (0, 2),
            "ElectroWizard": (0, 3), "Bats": (0, 3)}                       # rows behind its lead troop, [lo, hi)
  # rows / weights of the answer to a Hog: set so that the first-seen rows and classes of the new units in the Hog's
  # lane, measured through the tick lens, come out as on the phone (38 / 34 / 10 / 18 %; Dark Prince 31 %)
  RESP_ROWS = (((1, 5), .35), ((5, 8), .50), ((8, 11), .05), ((11, 15), .10))
  RESP_W = {"DarkPrince": 5.5, "DarkWitch": 2.6, "Firecracker": 1.4, "ElectroWizard": 1.2, "Giant": 1.4, "Balloon": 0.2}

  def __init__(self, rng: np.random.Generator, *, start_range=(12.5, 14.5), theta_range=(8.0, 9.5),
               keep_range=(0.80, 0.97), resp_range=(0.55, 0.85), resp_delay=(0.3, 1.5), bats_weight: float = 0.15, **kw):
    super().__init__(rng, start_range=start_range, keep_range=keep_range, **kw)
    jit = lambda w: float(w * rng.uniform(0.7, 1.3))
    self.w_open = {"DarkPrince": jit(2.8), "DarkWitch": jit(2.0), "Giant": jit(1.6), "Firecracker": jit(0.6),
                   "ElectroWizard": jit(0.2), "Balloon": jit(0.2), "Bats": 0.0, "Arrows": 0.0}
    self.w_support = {"DarkPrince": jit(3.4), "DarkWitch": jit(2.9), "Giant": jit(2.0), "Firecracker": jit(1.5),
                      "Balloon": jit(1.7), "ElectroWizard": jit(0.7), "Bats": jit(bats_weight), "Arrows": 0.0}
    self.theta_range = theta_range
    self.theta = 0.0                               # the first card goes as soon as t_start is reached
    self.p_resp = float(rng.uniform(*resp_range))
    self.resp_delay = resp_delay
    self.hog_seen = False
    self.resp_at: Optional[float] = None
    self.resp_until = -1.0
    self.resp_lane_col = 3.0

  def act(self, t: float, elixir: float, hand: Sequence[str], mask: np.ndarray, units: Sequence[dict]) -> int:
    if t < self.t_start:
      return 0
    a = self._answer_hog(t, elixir, hand, mask, units) or self._arrows(t, elixir, hand, mask, units)
    if a:
      if self.theta == 0.0:                        # an answer to a Hog can be its first card (one unit, not two)
        self.theta = float(self.rng.uniform(*self.theta_range))
      return a
    if elixir < self.theta - 1e-6 and elixir < 9.7:
      return 0
    r = self.rng
    if self.lane is None:
      lane = "R" if r.random() < self.p_first_right else "L"
    else:
      lane = self.lane if r.random() < self.p_keep else ("L" if self.lane == "R" else "R")
    lc = LANE_COL[lane]
    left = lc < 9
    own = [u["y"] for u in units if u["side"] == 0 and u["kind"] == 1 and (u["x"] < 9000) == left
           and u["name"] not in ("KingTower", "PrincessTower", "Bat")]
    lead = max(own) / 1000.0 if own else None
    k = self._pick(hand, elixir, self.w_open if lead is None else self.w_support)
    if k is None and lead is None:
      k = self._pick(hand, elixir, self.w_support)
    if k is None:
      return 0
    card = hand[k]
    if lead is None:
      row = float(r.integers(0, 5))                # nothing of its own in this lane: start at the back
    elif card in ("Balloon", "ElectroWizard") and lead >= 8.0:
      row = float(r.integers(11, 15))              # at the bridge once the lead troop is past mid-field
    else:
      lo, hi = self.BEHIND.get(card, (0, 3))
      row = float(np.clip(min(lead, 14.0) - r.integers(lo, hi), 0, 14))
    inward = 1 if left else -1
    a = self._tile(mask, k, lc + inward * r.integers(0, 3), row)
    if a is None:
      return 0
    if lane != self.lane or not self.lanes:
      self.lanes.append(lane)
    self.lane = lane
    self.theta = float(r.uniform(*self.theta_range))
    self._record(t, card, a, "open" if lead is None else "support")
    return a

  def _answer_hog(self, t, elixir, hand, mask, units) -> int:
    hogs = [u for u in units if u["side"] == 1 and u["name"] == "HogRider" and u["y"] < 19000]
    if not hogs:
      self.hog_seen = False
      if t > self.resp_until:
        self.resp_at = None
      return 0
    if not self.hog_seen:                          # a new Hog Rider at the river: decide once whether to answer it
      self.hog_seen = True
      if self.rng.random() < self.p_resp:
        self.resp_at = t + float(self.rng.uniform(*self.resp_delay))
        self.resp_until = self.resp_at + 4.0
        self.resp_lane_col = 3.0 if min(hogs, key=lambda u: u["y"])["x"] < 9000 else 14.0
      else:
        self.resp_at = None
    if self.resp_at is None or t < self.resp_at or t > self.resp_until:
      return 0
    k = self._pick(hand, elixir, self.RESP_W)
    if k is None:
      return 0                                     # nothing affordable yet: try again until resp_until
    rows = self.RESP_ROWS
    lo, hi = rows[int(self.rng.choice(len(rows), p=[w for _, w in rows]))][0]
    inward = 1 if self.resp_lane_col < 9 else -1
    a = self._tile(mask, k, self.resp_lane_col + inward * self.rng.integers(0, 3), float(self.rng.integers(lo, hi)))
    if a is None:
      return 0
    self.resp_at = None
    self._record(t, hand[k], a, "defend")
    return a

  def _arrows(self, t, elixir, hand, mask, units) -> int:
    if "Arrows" not in hand or elixir < 3 or t - self.arrowed_t <= 4.0:
      return 0
    small = [u for u in units if u["side"] == 1 and u["kind"] in (1, 2) and u["name"] in SMALL_UNITS and u["y"] < 18000]
    if len(small) < 3:
      return 0
    xs, ys = np.array([u["x"] for u in small]), np.array([u["y"] for u in small])
    best = max(range(len(small)), key=lambda i: int((np.hypot(xs - xs[i], ys - ys[i]) <= 2500).sum()))
    near = np.hypot(xs - xs[best], ys - ys[best]) <= 2500
    if near.sum() < 3:
      return 0
    self.arrowed_t = t
    if self.rng.random() >= self.p_arrows:
      return 0
    a = self._tile(mask, hand.index("Arrows"), xs[near].mean() / 1000 - 0.5, ys[near].mean() / 1000 - 0.5)
    if a:
      self._record(t, "Arrows", a, "defend")
    return a or 0
