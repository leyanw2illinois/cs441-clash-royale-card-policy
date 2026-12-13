"""Opt-in targeting rule for Fireball and The Log (offline-first execution rule).

The learned policy picks *which* card to play and a cell from a static
picture.  A Fireball or a Log lands seconds after the tap, so its value
depends on where the enemy units will be *then*.  This module

1. tracks enemy units across frames (greedy nearest-neighbour per side,
   no author source change) and estimates each one's velocity;
2. predicts where every enemy unit will be when the spell arrives, with a
   position uncertainty that grows with the horizon (both fitted offline);
3. scores every legal cell by the expected elixir value it would destroy
   (unit elixir share x damage fraction, plus a small Crown Tower chip,
   minus a penalty for waking the enemy King Tower), integrating over the
   position uncertainty with fixed quasi-random samples (deterministic);
4. returns the best cell, the value of the policy's own cell, and a refusal
   when the best expected value is below the spell's threshold
   ("uncertain -> refuse": the rule never lowers a gate, it can only move the
   cell of a spell the policy already chose, or decline to throw it).

Timing constants are measured on our own recordings (see
``evaluate_spell_targeting.py`` / REPORT.md section 7): a spell has a ~1 s
deploy delay after the tap, the Fireball then flies from our King Tower at
~10 tiles/s, the Log rolls ~10 tiles forward at ~3.3 tiles/s.  Card numbers
(radius 2.5, log width 3.9 / range 10.1, tournament-level damage) are public
card statistics; unit hit points are approximate tournament-standard (level
11) values - only the damage/HP ratios matter.

Coordinates are KataCR arena cells: x in [0, 18), y in [0, 32), y = 0 at
the enemy back line, our side at large y.  Action cells (integers, as the
policy and the replay use them) map to the KataCR position of that tile's
centre with ``CELL_TO_XY`` (calibrated on our Cannon placements: a building
dropped on cell (cx, cy) is detected at (cx + 0.44, cy + 0.20)).
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

GRID_W, GRID_H = 18, 32
CELL_TO_XY = (0.44, 0.20)
# our King Tower body centre (KataCR xy), where the Fireball is launched from
OWN_KING_XY = (8.94, 28.36)
ENEMY_KING_XY = (8.95, 2.13)

# ---- unit table (approximate tournament-standard level 11) -----------------
# name -> (hit points, elixir share of the card, collision radius in tiles)
# elixir share = card cost / units the card deploys.  Unknown classes use
# DEFAULT_UNIT; only damage/HP ratios and the shares matter.
UNIT_TABLE: Dict[str, Tuple[float, float, float]] = {
  "skeleton": (81, 0.33, 0.4), "goblin": (202, 0.5, 0.4), "spear-goblin": (133, 0.67, 0.4),
  "archer": (304, 1.5, 0.4), "minion": (252, 1.0, 0.4), "bat": (81, 0.4, 0.4), "barbarian": (670, 1.0, 0.5),
  "knight": (1766, 3.0, 0.5), "bomber": (304, 2.0, 0.4), "fire-spirit": (230, 1.0, 0.4),
  "ice-spirit": (230, 1.0, 0.4), "electro-spirit": (230, 1.0, 0.4), "heal-spirit": (230, 1.0, 0.4),
  "royal-recruit": (814, 1.17, 0.5), "royal-hog": (837, 1.25, 0.5), "elite-barbarian": (1341, 3.0, 0.5),
  "firecracker": (304, 3.0, 0.4), "rascal-girl": (216, 1.0, 0.4), "rascal-boy": (1758, 3.0, 0.6),
  "zappy": (529, 1.33, 0.5), "skeleton-dragon": (560, 2.0, 0.5), "wall-breaker": (275, 1.0, 0.4),
  "golemite": (1023, 1.0, 0.6), "lava-pup": (216, 0.5, 0.4), "battle-ram": (967, 4.0, 0.6),
  "guard": (370, 1.0, 0.4), "dart-goblin": (260, 3.0, 0.4), "princess": (261, 3.0, 0.4),
  "ice-golem": (1197, 2.0, 0.6), "mega-minion": (837, 3.0, 0.5), "musketeer": (720, 4.0, 0.5),
  "mini-pekka": (1361, 4.0, 0.5), "valkyrie": (1908, 4.0, 0.5), "hog-rider": (1696, 4.0, 0.6),
  "wizard": (720, 5.0, 0.5), "baby-dragon": (1152, 4.0, 0.6), "giant": (4091, 5.0, 0.75),
  "hunter": (838, 4.0, 0.5), "flying-machine": (614, 4.0, 0.6), "furnace": (954, 4.0, 1.0),
  "goblin-hut": (1000, 5.0, 1.0), "tombstone": (529, 3.0, 1.0), "bomb-tower": (1356, 4.0, 1.0),
  "inferno-tower": (1749, 5.0, 1.0), "elixir-collector": (1070, 6.0, 1.0), "barbarian-hut": (1550, 6.0, 1.0),
  "goblin-cage": (1000, 4.0, 1.0), "goblin-brawler": (1300, 2.0, 0.5), "x-bow": (1600, 6.0, 1.0),
  "mortar": (1369, 4.0, 1.0), "tesla": (1152, 4.0, 1.0), "cannon": (824, 3.0, 1.0),
  "prince": (1920, 5.0, 0.6), "dark-prince": (1440, 4.0, 0.6), "witch": (838, 5.0, 0.5),
  "night-witch": (906, 4.0, 0.5), "executioner": (1280, 5.0, 0.6), "bowler": (2081, 5.0, 0.75),
  "balloon": (1679, 5.0, 0.75), "royal-giant": (3164, 6.0, 0.75), "golem": (5120, 7.0, 0.9),
  "pekka": (3760, 7.0, 0.75), "mega-knight": (3993, 7.0, 0.75), "electro-giant": (3800, 7.0, 0.75),
  "goblin-giant": (3000, 5.0, 0.75), "lava-hound": (3581, 6.0, 0.9), "sparky": (1452, 6.0, 0.75),
  "cannon-cart": (1170, 5.0, 0.6), "giant-skeleton": (3080, 6.0, 0.75), "electro-wizard": (713, 4.0, 0.5),
  "ice-wizard": (688, 3.0, 0.5), "inferno-dragon": (1210, 4.0, 0.6), "electro-dragon": (950, 5.0, 0.6),
  "lumberjack": (1060, 4.0, 0.5), "miner": (1210, 3.0, 0.5), "bandit": (906, 3.0, 0.5),
  "royal-ghost": (1210, 3.0, 0.5), "magic-archer": (532, 4.0, 0.5), "mother-witch": (532, 4.0, 0.5),
  "fisherman": (1200, 3.0, 0.5), "ram-rider": (1715, 5.0, 0.6), "battle-healer": (1700, 4.0, 0.6),
  "phoenix-big": (1100, 4.0, 0.6), "phoenix-egg": (200, 2.0, 0.5), "phoenix-small": (600, 2.0, 0.5),
  "golden-knight": (1800, 4.0, 0.6), "skeleton-king": (2300, 4.0, 0.75), "archer-queen": (1000, 5.0, 0.5),
  "mighty-miner": (2250, 4.0, 0.6), "monk": (2000, 5.0, 0.6), "little-prince": (700, 3.0, 0.5),
  "royal-guardian": (1200, 1.5, 0.5), "goblin-drill": (1000, 4.0, 1.0), "elixir-golem-big": (1260, 1.5, 0.75),
  "elixir-golem-mid": (600, 0.75, 0.5), "elixir-golem-small": (200, 0.375, 0.4), "hog": (837, 1.25, 0.5),
}
DEFAULT_UNIT = (1200.0, 2.0, 0.5)
# never targets: spells / projectiles / effects / UI (the detector labels them)
NOT_TARGETS = {
  "arrows", "axe", "bomb", "clone", "dirt", "earthquake", "fireball", "freeze", "giant-snowball",
  "goblin-ball", "goblin-barrel", "graveyard", "lightning", "poison", "rage", "rocket", "skeleton-barrel",
  "skeleton-king-skill", "tesla-evolution-shock", "the-log", "tornado", "zap", "zap-evolution",
  "barbarian-barrel", "royal-delivery", "mirror", "bar", "bar-level", "clock", "dagger-duchess-tower-bar",
  "elixir", "emote", "evolution-symbol", "ice-spirit-evolution-symbol", "king-tower-bar",
  "skeleton-king-bar", "text", "tower-bar", "selected",
}
TOWERS = {"king-tower", "queen-tower", "cannoneer-tower", "dagger-duchess-tower"}
PRINCESS_TOWERS = TOWERS - {"king-tower"}
AIR_UNITS = {
  "baby-dragon", "bat", "bat-evolution", "flying-machine", "inferno-dragon", "mega-minion", "minion",
  "phoenix-big", "phoenix-small", "skeleton-dragon", "electro-dragon", "balloon", "lava-hound", "lava-pup",
}
PRINCESS_TOWER_HP = 3052.0      # level 11
TOWER_ELIXIR_EQUIV = 10.0       # a whole Princess Tower counted as 10 elixir
TOWER_RADIUS = 1.5
KING_RADIUS = 2.0
KING_WAKE_PENALTY = 1.0         # any damage wakes an idle King Tower


def base_name(name: Optional[str]) -> Optional[str]:
  if name is None:
    return None
  for suffix in ("-evolution",):
    if name.endswith(suffix):
      return name[: -len(suffix)]
  return name


def unit_stats(name: str) -> Tuple[float, float, float]:
  return UNIT_TABLE.get(base_name(name), DEFAULT_UNIT)


def unit_name(cls: Any, idx2unit: Optional[Dict[int, str]] = None) -> Optional[str]:
  """Class index (detector) or name -> name; None when unknown."""
  if cls is None:
    return None
  if isinstance(cls, str):
    return cls
  try:
    return (idx2unit or {}).get(int(cls))
  except (TypeError, ValueError):
    return None


def is_target(name: Optional[str]) -> bool:
  return name is not None and name not in NOT_TARGETS and name not in TOWERS


def cell_to_xy(cell: Sequence[float]) -> Tuple[float, float]:
  return float(cell[0]) + CELL_TO_XY[0], float(cell[1]) + CELL_TO_XY[1]


# ---- spells ----------------------------------------------------------------
@dataclass(frozen=True)
class SpellSpec:
  card: str
  cost: int
  damage: float                 # level 11
  tower_damage: float
  deploy_delay_s: float         # tap -> launch (Fireball) / roll start (Log), measured
  speed: float                  # tiles per second: flight (Fireball) / roll (Log), measured
  hits_air: bool
  min_value: float              # refuse when the best expected value is below this
  radius: float = 0.0           # area spell
  half_width: float = 0.0       # rolling spell
  depth: float = 0.0
  roll_range: float = 0.0


FIREBALL = SpellSpec("fireball", 4, damage=689.0, tower_damage=207.0, deploy_delay_s=0.9, speed=10.0,
                     hits_air=True, min_value=3.5, radius=2.5)
THE_LOG = SpellSpec("the-log", 2, damage=290.0, tower_damage=58.0, deploy_delay_s=1.0, speed=3.3,
                    hits_air=False, min_value=1.5, half_width=1.95, depth=1.2, roll_range=10.1)
SPELLS = {s.card: s for s in (FIREBALL, THE_LOG)}
# choices of the live switch ``--spell-targeting``
CHOICES = ("fireball", "log", "both")
CHOICE_CARDS = {"fireball": ("fireball",), "log": ("the-log",), "both": ("fireball", "the-log")}

# decision frame -> second tap of our own play: median of 128 live plays
# (2026-11-07/08, p10 1.19 s, p90 1.64 s)
TAP_LATENCY_S = 1.31


# ---- tracking --------------------------------------------------------------
@dataclass
class Track:
  tid: int
  bel: int
  votes: Counter = field(default_factory=Counter)
  pts: List[Tuple[float, float, float]] = field(default_factory=list)   # (t, x, y)

  @property
  def name(self) -> Optional[str]:
    return self.votes.most_common(1)[0][0] if self.votes else None

  @property
  def last_t(self) -> float:
    return self.pts[-1][0]


class UnitTracker:
  """Greedy nearest-neighbour tracker over the fused units the policy sees.

  Units of one side are matched to that side's tracks in order of increasing
  cost (distance, +``class_switch_cost`` for a class change) within a gate
  that grows with the time since the track was last seen.  Causal; no
  future frames."""

  def __init__(self, *, idx2unit: Optional[Dict[int, str]] = None, gate_base: float = 1.0,
               gate_speed: float = 2.5, max_gap_s: float = 1.3, keep_s: float = 3.0,
               class_switch_cost: float = 0.75):
    self.idx2unit = idx2unit or {}
    self.gate_base, self.gate_speed = gate_base, gate_speed
    self.max_gap_s, self.keep_s = max_gap_s, keep_s
    self.class_switch_cost = class_switch_cost
    self.reset()

  def reset(self) -> None:
    self.tracks: Dict[int, Track] = {}
    self.next_id = 1
    self.now: Optional[float] = None
    self.last_assignment: List[Optional[int]] = []

  def _name(self, cls: Any) -> Optional[str]:
    return unit_name(cls, self.idx2unit)

  def update(self, units: Sequence[Dict[str, Any]], now: float) -> List[Optional[int]]:
    """Feed one frame; returns the track id assigned to each input unit
    (None for towers / non-targets / units without a position)."""
    now = float(now)
    self.now = now
    for tid in [t for t, tr in self.tracks.items() if now - tr.last_t > self.max_gap_s]:
      del self.tracks[tid]
    obs = []
    for i, u in enumerate(units):
      name = self._name(u.get("cls"))
      xy = u.get("xy")
      if xy is None or not is_target(name) or u.get("bel") not in (0, 1):
        continue
      obs.append((i, int(u["bel"]), name, float(xy[0]), float(xy[1])))
    pairs = []
    for k, (i, bel, name, x, y) in enumerate(obs):
      for tid, tr in self.tracks.items():
        if tr.bel != bel:
          continue
        t0, x0, y0 = tr.pts[-1]
        d = math.hypot(x - x0, y - y0)
        if d <= self.gate_base + self.gate_speed * max(0.0, now - t0):
          pairs.append((d + (self.class_switch_cost if tr.name != name else 0.0), k, tid))
    pairs.sort()
    used_obs, used_tr = set(), set()
    assign: List[Optional[int]] = [None] * len(units)
    for _cost, k, tid in pairs:
      if k in used_obs or tid in used_tr:
        continue
      used_obs.add(k)
      used_tr.add(tid)
      i, bel, name, x, y = obs[k]
      tr = self.tracks[tid]
      tr.pts.append((now, x, y))
      tr.votes[name] += 1
      tr.pts = [p for p in tr.pts if now - p[0] <= self.keep_s]
      assign[i] = tid
    for k, (i, bel, name, x, y) in enumerate(obs):
      if k in used_obs:
        continue
      tr = Track(self.next_id, bel)
      self.next_id += 1
      tr.votes[name] += 1
      tr.pts.append((now, x, y))
      self.tracks[tr.tid] = tr
      assign[i] = tr.tid
    self.last_assignment = assign
    return assign

  def current(self, bel: int = 1) -> List[Track]:
    """Tracks of one side seen in the latest frame."""
    return [tr for tr in self.tracks.values() if tr.bel == bel and tr.last_t == self.now]


# ---- motion ------------------------------------------------------------------
MOTION_MODELS = ("static", "cv", "cv_cap")


@dataclass(frozen=True)
class MotionModel:
  """Constant velocity from a least-squares fit over the last ``window_s``;
  ``cv_cap`` stops extrapolating after ``cap_s`` (units reach a target and
  stop).  Position uncertainty sigma(t) = sigma0 + sigma1 * t."""
  kind: str = "cv_cap"
  window_s: float = 1.2
  min_points: int = 3
  min_span_s: float = 0.6
  max_speed: float = 3.0
  cap_s: float = 3.0
  sigma0: float = 0.3
  sigma1: float = 0.45

  def fit(self, tr: Track) -> Tuple[np.ndarray, np.ndarray]:
    """Smoothed current position and velocity (tiles, tiles/s)."""
    t_now = tr.pts[-1][0]
    pts = [p for p in tr.pts if t_now - p[0] <= self.window_s + 1e-6]
    last = np.array(tr.pts[-1][1:], dtype=float)
    if self.kind == "static" or len(pts) < self.min_points or pts[-1][0] - pts[0][0] < self.min_span_s:
      return last, np.zeros(2)
    a = np.array(pts, dtype=float)
    t = a[:, 0] - t_now
    tm = t.mean()
    var = ((t - tm) ** 2).sum()
    v = ((t - tm)[:, None] * (a[:, 1:] - a[:, 1:].mean(0))).sum(0) / var
    p = a[:, 1:].mean(0) + v * (0.0 - tm)
    speed = float(np.hypot(*v))
    if speed > self.max_speed:
      v = v * (self.max_speed / speed)
    return p, v

  def horizon(self, tau: np.ndarray) -> np.ndarray:
    tau = np.maximum(np.asarray(tau, dtype=float), 0.0)
    if self.kind == "static":
      return np.zeros_like(tau)
    if self.kind == "cv_cap":
      return np.minimum(tau, self.cap_s)
    return tau

  def sigma(self, tau: np.ndarray) -> np.ndarray:
    return self.sigma0 + self.sigma1 * np.maximum(np.asarray(tau, dtype=float), 0.0)

  def predict(self, tr: Track, tau: float, now: Optional[float] = None) -> np.ndarray:
    p, v = self.fit(tr)
    lag = 0.0 if now is None else max(0.0, now - tr.last_t)
    return p + v * float(self.horizon(np.array(tau + lag)))


DEFAULT_MOTION = MotionModel()


def _normal_samples(n: int = 64) -> np.ndarray:
  """Deterministic, well-spread standard-normal 2-D samples (Box-Muller on a
  Fibonacci lattice)."""
  i = np.arange(n) + 0.5
  u1 = i / n
  u2 = (i * 0.6180339887498949) % 1.0
  r = np.sqrt(-2.0 * np.log(1.0 - u1 + 1e-12))
  return np.stack([r * np.cos(2 * np.pi * u2), r * np.sin(2 * np.pi * u2)], 1)


NORMAL_SAMPLES = _normal_samples()


# ---- scoring ----------------------------------------------------------------
@dataclass
class Target:
  name: str
  p: np.ndarray       # smoothed current position
  v: np.ndarray       # velocity
  lag: float          # seconds since last seen
  value: float        # elixir value if hit by this spell
  radius: float
  air: bool


# a unit must have been seen in at least this many frames to count as a
# target (one-frame detector flicker never draws a spell)
MIN_TRACK_POINTS = 2


def targets_from_tracks(tracks: Iterable[Track], spec: SpellSpec, motion: MotionModel, now: float,
                        level_ratio: float = 1.0, min_points: int = MIN_TRACK_POINTS) -> List[Target]:
  out = []
  for tr in tracks:
    if len(tr.pts) < min_points:
      continue
    name = tr.name
    if not is_target(name):
      continue
    air = base_name(name) in AIR_UNITS
    if air and not spec.hits_air:
      continue
    hp, share, radius = unit_stats(name)
    value = share * min(1.0, spec.damage * level_ratio / hp)
    p, v = motion.fit(tr)
    out.append(Target(name, p, v, max(0.0, now - tr.last_t), value, radius, air))
  return out


def tower_terms(towers: Sequence[Dict[str, Any]], spec: SpellSpec, idx2unit: Dict[int, str]
                ) -> List[Tuple[np.ndarray, float, float]]:
  """Enemy towers in the current frame -> (position, value if covered, radius)."""
  out = []
  for u in towers:
    name = unit_name(u.get("cls"), idx2unit)
    if u.get("bel") != 1 or u.get("xy") is None or name not in TOWERS:
      continue
    if name == "king-tower":
      out.append((np.array(u["xy"], dtype=float), -KING_WAKE_PENALTY, KING_RADIUS))
    else:
      out.append((np.array(u["xy"], dtype=float), spec.tower_damage / PRINCESS_TOWER_HP * TOWER_ELIXIR_EQUIV,
                  TOWER_RADIUS))
  return out


def candidate_cells(spec: SpellSpec, *, min_y: int = 0, max_y: int = GRID_H - 1) -> np.ndarray:
  ys = range(max(0, min_y), min(GRID_H - 1, max_y) + 1)
  return np.array([(x, y) for y in ys for x in range(GRID_W)], dtype=float)


def fireball_values(targets: Sequence[Target], towers, cells: np.ndarray, *, spec: SpellSpec,
                    motion: MotionModel, tap_in_s: float, launch_xy=OWN_KING_XY,
                    samples: np.ndarray = NORMAL_SAMPLES) -> np.ndarray:
  """Expected value of an area spell centred on each cell."""
  centres = cells + np.array(CELL_TO_XY)
  flight = np.hypot(centres[:, 0] - launch_xy[0], centres[:, 1] - launch_xy[1]) / spec.speed
  tau = tap_in_s + spec.deploy_delay_s + flight                        # (C,)
  value = np.zeros(len(cells))
  for tg in targets:
    h = motion.horizon(tau + tg.lag)                                     # (C,)
    mu = tg.p[None, :] + h[:, None] * tg.v[None, :]                      # (C, 2)
    sig = motion.sigma(tau + tg.lag)                                     # (C,)
    pos = mu[:, None, :] + sig[:, None, None] * samples[None, :, :]      # (C, K, 2)
    d = np.hypot(pos[..., 0] - centres[:, None, 0], pos[..., 1] - centres[:, None, 1])
    value += tg.value * (d <= spec.radius + tg.radius).mean(1)
  for p, v, r in towers:
    d = np.hypot(centres[:, 0] - p[0], centres[:, 1] - p[1])
    value += v * (d <= spec.radius + r)
  return value


def log_values(targets: Sequence[Target], towers, cells: np.ndarray, *, spec: SpellSpec,
               motion: MotionModel, tap_in_s: float, samples: np.ndarray = NORMAL_SAMPLES,
               steps: int = 31) -> np.ndarray:
  """Expected value of a rolling spell deployed on each cell.  The log front
  starts at the deploy row ``tap + deploy_delay`` later and moves toward the
  enemy (decreasing y) at ``speed`` for ``roll_range``; a ground unit is hit
  when the front passes it while it is within the half width in x."""
  centres = cells + np.array(CELL_TO_XY)
  t_start = tap_in_s + spec.deploy_delay_s
  duration = spec.roll_range / spec.speed
  ts = t_start + np.linspace(0.0, duration, steps)                      # (S,)
  front = centres[:, 1][:, None] - spec.speed * (ts - t_start)[None, :]  # (C, S)
  step_len = spec.speed * duration / (steps - 1)
  value = np.zeros(len(cells))
  for tg in targets:
    h = motion.horizon(ts + tg.lag)                                       # (S,)
    mu = tg.p[None, :] + h[:, None] * tg.v[None, :]                       # (S, 2)
    sig = motion.sigma(ts + tg.lag)                                       # (S,)
    pos = mu[:, None, :] + sig[:, None, None] * samples[None, :, :]       # (S, K, 2)
    dx = np.abs(pos[None, :, :, 0] - centres[:, None, None, 0])            # (C, S, K)
    dy = np.abs(pos[None, :, :, 1] - front[:, :, None])                    # (C, S, K)
    hit = (dx <= spec.half_width + tg.radius) & (dy <= spec.depth / 2 + tg.radius + step_len / 2)
    value += tg.value * hit.any(1).mean(1)
  for p, v, r in towers:
    if v <= 0:
      continue   # the Log never reaches the enemy King Tower from our half
    dx = np.abs(centres[:, 0] - p[0])
    reach = centres[:, 1] - spec.roll_range
    value += v * ((dx <= spec.half_width + r) & (reach <= p[1] + r) & (centres[:, 1] >= p[1] - r))
  return value


@dataclass
class SpellDecision:
  card: str
  action: str                    # "keep" | "move" | "refuse"
  cell: Optional[Tuple[int, int]]
  best_cell: Tuple[int, int]
  best_value: float
  policy_cell: Tuple[int, int]
  policy_value: float
  threshold: float
  targets: int
  tap_in_s: float

  def as_dict(self) -> Dict[str, Any]:
    return {"rule": "spell_targeting/v1", "card": self.card, "action": self.action,
            "cell": None if self.cell is None else list(self.cell), "best_cell": list(self.best_cell),
            "best_value": round(self.best_value, 3), "policy_cell": list(self.policy_cell),
            "policy_value": round(self.policy_value, 3), "threshold": self.threshold,
            "targets": self.targets, "tap_in_s": round(self.tap_in_s, 3)}


def cell_values(card: str, tracks: Iterable[Track], towers: Sequence[Dict[str, Any]], *, now: float,
                tap_in_s: float, idx2unit: Optional[Dict[int, str]] = None, motion: MotionModel = DEFAULT_MOTION,
                min_y: int = 0, level_ratio: float = 1.0, min_points: int = MIN_TRACK_POINTS
                ) -> Tuple[np.ndarray, np.ndarray, int]:
  """(legal cells, expected value of each, number of targets)."""
  spec = SPELLS[card]
  cells = candidate_cells(spec, min_y=min_y)
  targets = targets_from_tracks(tracks, spec, motion, now, level_ratio, min_points)
  tw = tower_terms(towers, spec, idx2unit or {})
  fn = fireball_values if spec.radius > 0 else log_values
  return cells, fn(targets, tw, cells, spec=spec, motion=motion, tap_in_s=tap_in_s), len(targets)


def decide(card: str, policy_cell: Sequence[int], tracks: Iterable[Track], towers: Sequence[Dict[str, Any]], *,
           now: float, tap_in_s: float = TAP_LATENCY_S, idx2unit: Optional[Dict[int, str]] = None,
           motion: MotionModel = DEFAULT_MOTION, min_y: int = 0, keep_margin: float = 0.25,
           threshold: Optional[float] = None, level_ratio: float = 1.0,
           min_points: int = MIN_TRACK_POINTS) -> SpellDecision:
  """Best cell for a Fireball / Log the policy already chose.

  ``min_y`` restricts legal cells (the live loop keeps the Log on our half,
  y >= 17).  The policy's own cell is kept unless another cell is better by
  more than ``keep_margin`` elixir; below the threshold the throw is refused."""
  spec = SPELLS[card]
  cells, values, n_targets = cell_values(card, tracks, towers, now=now, tap_in_s=tap_in_s, idx2unit=idx2unit,
                                         motion=motion, min_y=min_y, level_ratio=level_ratio, min_points=min_points)
  pcell = (int(policy_cell[0]), int(policy_cell[1]))
  if pcell[1] >= min_y and 0 <= pcell[0] < GRID_W and pcell[1] < GRID_H:
    pidx = int(np.flatnonzero((cells[:, 0] == pcell[0]) & (cells[:, 1] == pcell[1]))[0])
  else:
    pidx = None
  best = int(np.argmax(values))
  best_cell = (int(cells[best, 0]), int(cells[best, 1]))
  best_value = float(values[best])
  policy_value = float(values[pidx]) if pidx is not None else float("-inf")
  thr = spec.min_value if threshold is None else float(threshold)
  if best_value < thr:
    action, cell = "refuse", None
  elif pidx is not None and policy_value >= thr and policy_value >= best_value - keep_margin:
    action, cell = "keep", pcell
  else:
    action, cell = "move", best_cell
  return SpellDecision(card, action, cell, best_cell, best_value, pcell,
                       policy_value if pidx is not None else float("nan"), thr, n_targets, tap_in_s)


# ---- live wiring --------------------------------------------------------------
class LiveSpellTargeting:
  """Feeds every policy state's units to a tracker (capture times from the
  live loop) and answers ``decide`` for the chosen spell."""

  def __init__(self, choice: str, *, idx2unit: Dict[int, str], tap_in_s: float = TAP_LATENCY_S):
    if choice not in CHOICES:
      raise ValueError(f"unknown spell targeting {choice!r}; choose {CHOICES}")
    self.choice = choice
    self.cards = CHOICE_CARDS[choice]
    self.idx2unit = idx2unit
    self.tap_in_s = float(tap_in_s)
    self.tracker = UnitTracker(idx2unit=idx2unit)
    self.towers: List[Dict[str, Any]] = []
    self.now: Optional[float] = None

  def reset(self) -> None:
    self.tracker.reset()
    self.towers = []
    self.now = None

  def observe(self, units: Sequence[Dict[str, Any]], captured_monotonic: float) -> None:
    self.now = float(captured_monotonic)
    self.tracker.update(units, self.now)
    self.towers = [u for u in units if unit_name(u.get("cls"), self.idx2unit) in TOWERS]

  def applies(self, card: str) -> bool:
    return card in self.cards

  def decide(self, card: str, policy_cell: Sequence[int], *, decision_monotonic: float, min_y: int = 0
             ) -> SpellDecision:
    if self.now is None:
      raise RuntimeError("no frame observed yet")
    # time already spent since the frame was captured counts toward the tap
    spent = max(0.0, float(decision_monotonic) - self.now)
    tap_in = max(self.tap_in_s, spent + 0.3)
    return decide(card, policy_cell, self.tracker.current(1), self.towers, now=self.now, tap_in_s=tap_in,
                  idx2unit=self.idx2unit, min_y=min_y)

  def describe(self) -> Dict[str, Any]:
    return {"choice": self.choice, "cards": list(self.cards), "tap_latency_s": self.tap_in_s,
            "motion": DEFAULT_MOTION.__dict__,
            "spells": {c: SPELLS[c].__dict__ for c in self.cards}}
