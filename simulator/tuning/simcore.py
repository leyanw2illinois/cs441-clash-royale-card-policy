"""Pure pieces of the crforge harness (numpy only, no crforge / torch): frames, name maps, live-constraint scheduler,
noisy perception and the opponent-play information channel.  Unit-tested on the Mac (tests/test_simcore.py).

Frames
------
KataCR / event policy / threat shield ("cell frame"): 18 x 32 cells, x = 0 at the LEFT of OUR phone screen, y = 0 at
the ENEMY king, our king at y = 31, our deploy half y >= 17.  Continuous unit positions are in cell units
(cell (x, y) spans [x, x+1) x [y, y+1)).

crforge seat frame (docs/environment.md "The seat's frame"): units of 1/1000 tile, 18000 x 32000, x grows to the right
of that seat's screen, y grows from that seat's own back line (0) towards the enemy.  Action tiles are (col, row) with
row 0 at the seat's own back line.  Seat 1's frame is seat 0's turned half a turn: (x1, y1) = (18000 - x0, 32000 - y0).

So, for OUR seat (0):   cell x = col,       cell y = 31 - row;   continuous x = X / 1000, y = 32 - Y / 1000.
For the OPPONENT seat (1) expressed in OUR cell frame:  cell x = 17 - col1, cell y = row1;
continuous x = (18000 - X1) / 1000, y = Y1 / 1000.
(Verified in crforge by verify_frame.py: an opponent Giant dropped on its right flank walks down OUR left lane and only
own_left_hp drops; our Hog dropped at cell x = 3 hits enemy_left_hp.)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


GRID_W, GRID_H = 18, 32
MIN_OWN_Y = 17                       # live backend: our deploy cells are y >= 17 (except fireball)
ENEMY_HALF_CARDS = frozenset({"fireball"})


# ------------------------------------------------------------------------------------------------------- frames
def own_tile_to_cell(col: int, row: int) -> Tuple[int, int]:
  return int(col), int(GRID_H - 1 - row)


def cell_to_own_tile(x: int, y: int) -> Tuple[int, int]:
  return int(x), int(GRID_H - 1 - y)


def own_pos_to_cont(X: float, Y: float) -> Tuple[float, float]:
  return X / 1000.0, GRID_H - Y / 1000.0


def cont_to_own_pos(x: float, y: float) -> Tuple[float, float]:
  return x * 1000.0, (GRID_H - y) * 1000.0


def opp_tile_to_cell(col1: int, row1: int) -> Tuple[int, int]:
  return int(GRID_W - 1 - col1), int(row1)


def cell_to_opp_tile(x: int, y: int) -> Tuple[int, int]:
  return int(GRID_W - 1 - x), int(y)


def opp_pos_to_cont(X1: float, Y1: float) -> Tuple[float, float]:
  return (GRID_W * 1000.0 - X1) / 1000.0, Y1 / 1000.0


def lane_of_x(x: float) -> str:
  return "L" if x < GRID_W / 2 else "R"


# ------------------------------------------------------------------------------------------------------- names
import cardnames as cn                                                     # noqa: E402

# crforge card row name <-> KataCR / event-policy card name: cardnames.KEBAB2CF (checked against the tables by
# build_names.py).  Entity row names -> KataCR unit class: a card's own row maps to its unit class, sub-units and
# spawns are listed in cardnames.UNIT_EXTRA (None = known, not a unit for the shield).
CARD_CF2K: Dict[str, str] = dict(cn.CF2KEBAB)
CARD_K2CF = dict(cn.KEBAB2CF)
TOWER_ROWS = frozenset({"KingTower", "PrincessTower"})
HOG26_CF = ["HogRider", "Musketeer", "Cannon", "IceGolemite", "IceSpirits", "Skeletons", "Fireball", "Log"]
BEATDOWN_CF = ["Giant", "Balloon", "DarkWitch", "DarkPrince", "Firecracker", "ElectroWizard", "Bats", "Arrows"]
SPELL_CARDS_K = frozenset({"fireball", "the-log", "zap", "arrows", "poison", "rocket", "lightning", "earthquake",
                           "giant-snowball", "barbarian-barrel", "tornado", "freeze", "rage", "graveyard",
                           "goblin-barrel", "royal-delivery", "void", "goblin-curse", "vines", "clone", "mirror"})
ANYWHERE_CARDS_K = SPELL_CARDS_K | {"miner", "goblin-drill"}       # the unconstrained seats' "not own-half-only" set


class UnmappedName(KeyError):
  pass


def _strip_form(name: str) -> str:
  """'Knight_EV1' / 'Knight_hero' / 'KnightHero' -> 'Knight' (evolved / hero rows of the tables)."""
  for suf in ("_EV1", "_EV2", "_hero", "_Hero", "Hero"):
    if name.endswith(suf):
      return name[: -len(suf)]
  return name


def unit_class(row_name: str, extra_ignore: Sequence[str] = ()) -> Optional[str]:
  """KataCR class of a crforge entity row name; raises UnmappedName for an unknown name (fail loudly)."""
  if row_name in TOWER_ROWS or row_name in extra_ignore:
    return None
  for name in (row_name, _strip_form(row_name)):
    if name in cn.UNIT_EXTRA:
      return cn.UNIT_EXTRA[name]
    if name in CARD_CF2K:
      card = CARD_CF2K[name]
      return cn.CARD_UNIT.get(card, card)
  raise UnmappedName(f"crforge entity row {row_name!r} has no KataCR class mapping (add it to cardnames.UNIT_EXTRA)")


def card_k(cf_name: str) -> str:
  if cf_name not in CARD_CF2K:
    cf_name = _strip_form(cf_name)
  if cf_name not in CARD_CF2K:
    raise UnmappedName(f"crforge card {cf_name!r} has no KataCR card mapping")
  return CARD_CF2K[cf_name]


# ------------------------------------------------------------------------------------------------------- legality
def bot_legal(card: str, min_own_y: int = MIN_OWN_Y, enemy_half_cards=ENEMY_HALF_CARDS) -> np.ndarray:
  """The live backend's legality (event_policy_backend._legal): own half y >= 17 except fireball (anywhere)."""
  m = np.ones((GRID_H, GRID_W), bool)
  if card not in enemy_half_cards:
    m[:min_own_y] = False
  return m


def seg_to_cell_mask(seg: np.ndarray) -> np.ndarray:
  """One hand slot's 576 mask entries (row * 18 + col, our seat frame) -> (32, 18) bool in the cell frame."""
  return np.asarray(seg, bool).reshape(GRID_H, GRID_W)[::-1]


def nearest_legal(cellmask: np.ndarray, x: int, y: int, same_lane: bool = True) -> Optional[Tuple[int, int]]:
  """Nearest True cell of ``cellmask`` (32, 18) to (x, y); same lane (x < 9 / x >= 9) first, then anywhere."""
  ys, xs = np.nonzero(cellmask)
  if len(xs) == 0:
    return None
  d = (xs - x) ** 2 + (ys - y) ** 2
  if same_lane:
    same = (xs < GRID_W // 2) == (x < GRID_W // 2)
    if same.any():
      d = np.where(same, d, d + 10 ** 6)
  j = int(np.argmin(d))
  return int(xs[j]), int(ys[j])


# ------------------------------------------------------------------------------------------------------- scheduler
@dataclass
class LiveParams:
  look_dt: float = 0.56              # a decision opportunity every look_dt s of game time when free
  latency: float = 0.57              # each opportunity sees the state as it was latency s earlier (phone: frame ->
                                     # decision, median 0.57 s; phase 2 used 0.4)
  submit_delay: float = 0.83         # the play command is given this long after the opportunity (phone: frame ->
                                     # placement 1.40 s median, so 1.40 - 0.57; phase 2 used 0.3)
  first_look: Tuple[float, float] = (5.15, 5.7)  # first decision opportunity, uniform in this range: its frame is
                                     # ``latency`` older, i.e. captured at 4.6-5.1 s as on the phone (first decision
                                     # tick 4.8 s [4.6, 5.1]); crforge accepts no play before 4.5 s
  lock_mean: float = 4.0             # no decision for lock_s after each own play (from the opportunity)
  lock_sd: float = 0.45
  lock_lo: float = -0.8              # clip window relative to the mean: 4.0 -> [3.2, 5.5]
  lock_hi: float = 1.5
  elixir_floor: bool = True          # elixir read as an integer
  p_detect: float = 0.95             # shield perception: each enemy unit detected per look with this probability
                                     # (phone: 0.95 of the ticks between two sightings of a class; phase 2 used 0.85)
  pos_sd: float = 0.4                # ... with this position noise (cells)
  opp_info: str = "noisy"            # opponent plays for the model: noisy | perfect | none
  r_troop: float = 0.6
  r_spell: float = 0.25
  opp_delay: Tuple[float, float] = (0.5, 2.5)
  opp_cell_noise: int = 1

  @staticmethod
  def unconstrained() -> "LiveParams":
    return LiveParams(look_dt=0.5, latency=0.0, submit_delay=0.0, lock_mean=0.0, lock_sd=0.0, elixir_floor=False,
                      p_detect=1.0, pos_sd=0.0, opp_info="perfect", first_look=(4.5, 5.0))

  @staticmethod
  def phase2(**kw) -> "LiveParams":
    """The live parameters of the phase-2 runs (2026-11-15): latency 0.4, submit 0.3, first look within 0.56 s."""
    return LiveParams(**{**dict(latency=0.4, submit_delay=0.3, first_look=(0.0, 0.56), p_detect=0.85), **kw})


class LiveScheduler:
  """When the live bot may look / decide / submit.  Times are game seconds."""

  def __init__(self, p: LiveParams, rng: np.random.Generator):
    self.p, self.rng = p, rng
    self.next_look = float(rng.uniform(*p.first_look))
    self.locked_until = -1.0
    self.pending: Optional[dict] = None
    self.locked_total = 0.0

  def sample_lock(self) -> float:
    p = self.p
    if p.lock_mean <= 0:
      return 0.0
    if p.lock_sd <= 0:
      return p.lock_mean
    return float(np.clip(self.rng.normal(p.lock_mean, p.lock_sd), p.lock_mean + p.lock_lo, p.lock_mean + p.lock_hi))

  def look_due(self, t: float) -> bool:
    return t >= self.next_look - 1e-9

  def take_look(self, t: float) -> Tuple[float, bool]:
    """Consume the look at time t.  Returns (perception time, may decide)."""
    while self.next_look <= t + 1e-9:
      self.next_look += self.p.look_dt
    free = t >= self.locked_until - 1e-9 and self.pending is None
    return max(0.0, t - self.p.latency), free

  def commit_play(self, t_look: float, payload: dict) -> float:
    lock = self.sample_lock()
    self.locked_until = t_look + lock
    self.pending = dict(payload, submit_t=t_look + self.p.submit_delay, t_look=t_look, lock=lock)
    return lock

  def submit_due(self, t: float) -> bool:
    return self.pending is not None and t >= self.pending["submit_t"] - 1e-9

  def pop_submit(self) -> dict:
    d, self.pending = self.pending, None
    return d

  def locked_time(self, plays: Sequence[Tuple[float, float]], t_end: float) -> float:
    """Total locked time of plays [(t_look, lock)] clipped at the game end (locks cannot overlap)."""
    return float(sum(max(0.0, min(lk, t_end - tl)) for tl, lk in plays))


# ------------------------------------------------------------------------------------------------------- perception
def perceive_units(units: Sequence[Tuple[str, float, float]], p_detect: float, pos_sd: float,
                   rng: np.random.Generator) -> List[Tuple[str, float, float]]:
  out = []
  for name, x, y in units:
    if p_detect < 1.0 and rng.random() >= p_detect:
      continue
    if pos_sd > 0:
      x, y = x + rng.normal(0, pos_sd), y + rng.normal(0, pos_sd)
    out.append((name, float(min(max(x, 0.0), GRID_W - 1e-3)), float(min(max(y, 0.0), GRID_H - 1e-3))))
  return out


class OppInfoChannel:
  """Which true opponent plays reach the event model, when, and where.
  noisy: troop/building plays known with prob r_troop, spells with r_spell, after a uniform delay from the play
  command, cell +- opp_cell_noise; the event keeps the play's own time (as the replays the model was trained on).
  perfect: every play, exact cell, known at the play command.  none: nothing."""

  def __init__(self, p: LiveParams, rng: np.random.Generator):
    self.p, self.rng = p, rng
    self.queue: List[tuple] = []

  def on_play(self, t_cmd: float, card: str, x: int, y: int) -> Optional[tuple]:
    p = self.p
    if p.opp_info == "none":
      return None
    if p.opp_info == "perfect":
      ev = (t_cmd, t_cmd, card, int(x), int(y))
    else:
      r = p.r_spell if card in SPELL_CARDS_K else p.r_troop
      if self.rng.random() >= r:
        return None
      d = float(self.rng.uniform(*p.opp_delay))
      n = p.opp_cell_noise
      nx = int(np.clip(x + self.rng.integers(-n, n + 1), 0, GRID_W - 1))
      ny = int(np.clip(y + self.rng.integers(-n, n + 1), 0, GRID_H - 1))
      ev = (t_cmd + d, t_cmd, card, nx, ny)
    self.queue.append(ev)
    return ev

  def pop_due(self, t: float) -> List[tuple]:
    due = [e for e in self.queue if e[0] <= t + 1e-9]
    if due:
      self.queue = [e for e in self.queue if e[0] > t + 1e-9]
    return sorted(due)


# ------------------------------------------------------------------------------------------------------- elixir
def elixir_rate(t: float) -> float:
  """Elixir per second (single 0-120 s, double 120-240 s, triple after), the event policy's schedule."""
  return (1.0 if t < 120 else 2.0 if t < 240 else 3.0) / 2.8
