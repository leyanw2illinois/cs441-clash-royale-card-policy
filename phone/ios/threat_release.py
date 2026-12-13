"""Opt-in threat release: play the model's own defender *now* when an enemy
troop is on our side of the river.

Why (2026-11-08, test_out/perception_20261108/reactivity/REACTIVITY_REPORT.md):
in 512 live decisions with an enemy troop on our side, the model's pick was a
defender for the threatened lane on our half 50% of the time, but its delay
head held three quarters of those ("play later").  The bot answered a lane
entry within 4 s 29% of the time (the user: 59%).

What it does - like the author's full-elixir release
(``policy_execution_rules.author_full_elixir_release``) it only changes the
*timing* of the model's own choice:

* an enemy troop (a real unit, not a spell or tower) has been on our side
  (y >= THREAT_Y) of one lane in at least ``persist_frames`` consecutive
  frames (frames further apart than ``max_gap_s`` do not count as consecutive);
* the model's chosen card is a defender (Musketeer, Cannon, Ice Golem,
  Skeletons, Ice Spirit - never Hog Rider, never a spell);
* the model's cell is on our half, in that lane and within ``max_distance``
  tiles of the enemy troop (mode ``timing``).  Mode ``lane`` may instead
  re-read the cell from the model's *own* x / y probabilities, restricted to
  legal cells of that lane on our half within ``max_distance`` (the
  probability-weighted best such cell), when its first choice is unsuitable;
* the model's delay is above the live bound (otherwise there is nothing to
  release), and the model gives playing within the bound at least
  ``min_p_play``;
* at most one release per lane every ``cooldown_s``; optionally none while
  one of our troops is already within ``defended_radius`` of the enemy troops
  in that lane, or when we played in that lane in the last ``recent_play_s``.

Then the delay becomes 0.  The card is never changed; every live gate after
it (elixir, own half, minimum action interval, frame age, hand verification)
still applies.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

THREAT_Y = 16.0
OWN_HALF_MIN_Y = 17
DEFENDERS = frozenset({"musketeer", "cannon", "ice-golem", "skeletons", "ice-spirit"})
MODES = ("timing", "lane")
CELL_TO_XY = (0.44, 0.20)    # action cell -> KataCR position of its centre (spell_targeting.CELL_TO_XY)


def lane(x: float) -> str:
  return "L" if float(x) < 9 else "R"


def _unit_name(u: Dict[str, Any], idx2unit: Dict[int, str]) -> Optional[str]:
  if u.get("name") is not None:
    return str(u["name"])
  cls = u.get("cls", u.get("class_id"))
  if cls is None:
    return None
  if isinstance(cls, str):
    return cls
  try:
    return idx2unit.get(int(cls))
  except (TypeError, ValueError):
    return None


def _is_enemy(u: Dict[str, Any]) -> bool:
  if u.get("side") is not None:
    return u["side"] == "opponent"
  return u.get("bel") == 1


def _xy(u: Dict[str, Any]) -> Optional[Tuple[float, float]]:
  xy = u.get("xy_cell", u.get("xy"))
  if xy is None:
    return None
  try:
    x, y = float(xy[0]), float(xy[1])
  except (TypeError, ValueError, IndexError):
    return None
  return (x, y) if math.isfinite(x) and math.isfinite(y) else None


class ThreatRelease:
  # defaults chosen on the user's dev games (evaluate_threat_release.py --sweep,
  # per push: no false alarm, recall of the user's defences 60% -> 69%)
  def __init__(self, mode: str = "lane", *, idx2unit: Optional[Dict[int, str]] = None, persist_frames: int = 2,
               max_gap_s: float = 2.5, max_distance: float = 8.0, min_p_play: float = 0.2,
               cooldown_s: float = 4.0, defended_radius: float = 4.0, recent_play_s: float = 0.0,
               defenders=DEFENDERS):
    if mode not in MODES:
      raise ValueError(f"unknown threat release mode {mode!r}; choose {MODES}")
    if persist_frames < 1 or max_distance <= 0 or not 0.0 <= min_p_play <= 1.0:
      raise ValueError("invalid threat release parameters")
    self.mode = mode
    self.idx2unit = idx2unit or {}
    self.persist_frames, self.max_gap_s = int(persist_frames), float(max_gap_s)
    self.max_distance, self.min_p_play, self.cooldown_s = float(max_distance), float(min_p_play), float(cooldown_s)
    self.defended_radius, self.recent_play_s = float(defended_radius), float(recent_play_s)
    self.defenders = frozenset(defenders)
    self.reset()

  def reset(self) -> None:
    self.now: Optional[float] = None
    self.streak = {"L": 0, "R": 0}
    self.threat_units: Dict[str, List[Tuple[str, float, float]]] = {"L": [], "R": []}
    self.own_units: List[Tuple[str, float, float]] = []
    self.last_release = {"L": -math.inf, "R": -math.inf}
    self.last_own_play = {"L": -math.inf, "R": -math.inf}

  def note_own_play(self, card: str, cell: Sequence[float], placed: float) -> None:
    """Our own executed play (the live loop knows card, cell and time)."""
    if cell is not None:
      ln = lane(cell[0])
      self.last_own_play[ln] = max(self.last_own_play[ln], float(placed))

  # -- per frame ------------------------------------------------------------------
  def observe(self, units: Sequence[Dict[str, Any]], now: float) -> Dict[str, List[Tuple[str, float, float]]]:
    """Feed every processed frame (policy units).  Returns the enemy troops on
    our side per lane in this frame."""
    import spell_targeting as S
    now = float(now)
    gap_ok = self.now is not None and now - self.now <= self.max_gap_s
    self.now = now
    current: Dict[str, List[Tuple[str, float, float]]] = {"L": [], "R": []}
    own: List[Tuple[str, float, float]] = []
    for u in units:
      if u.get("is_tower"):
        continue
      name = _unit_name(u, self.idx2unit)
      xy = _xy(u)
      if xy is None or not S.is_target(name):
        continue
      if not _is_enemy(u):
        own.append((name, xy[0], xy[1]))
        continue
      if xy[1] < THREAT_Y:
        continue
      current[lane(xy[0])].append((name, xy[0], xy[1]))
    self.own_units = own
    for ln in ("L", "R"):
      self.streak[ln] = (self.streak[ln] + 1 if gap_ok else 1) if current[ln] else 0
    self.threat_units = current
    return current

  def threatened_lanes(self) -> List[str]:
    return [ln for ln in ("L", "R") if self.streak[ln] >= self.persist_frames]

  # -- per decision ------------------------------------------------------------------
  def apply(self, candidate: Dict[str, Any], card: str, *, live_delay_bound: int,
            now: Optional[float] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return (candidate, proof).  The candidate is a deep copy; only ``delay``
    (and in ``lane`` mode possibly ``x``/``y``) change, and only when applied."""
    now = self.now if now is None else float(now)
    proof: Dict[str, Any] = {"rule": "threat_release/v1", "mode": self.mode, "card": card, "applied": False,
                             "predicted_delay": candidate.get("delay"), "lanes": self.threatened_lanes()}
    result = copy.deepcopy(candidate)
    delay = candidate.get("delay")
    if card not in self.defenders:
      proof["reason"] = "not_a_defender"
      return result, proof
    if not isinstance(delay, int) or isinstance(delay, bool) or delay <= live_delay_bound:
      proof["reason"] = "nothing_to_release"
      return result, proof
    lanes = [ln for ln in proof["lanes"] if now is None or now - self.last_release[ln] >= self.cooldown_s]
    if not lanes:
      proof["reason"] = "no_persistent_threat" if not proof["lanes"] else "lane_cooldown"
      return result, proof
    if self.recent_play_s > 0 and now is not None:
      lanes = [ln for ln in lanes if now - self.last_own_play[ln] >= self.recent_play_s]
      if not lanes:
        proof["reason"] = "own_play_in_lane_recently"
        return result, proof
    if self.defended_radius > 0:
      lanes = [ln for ln in lanes if not self._defended(ln)]
      if not lanes:
        proof["reason"] = "threat_already_defended"
        return result, proof
    probs = (candidate.get("delay_statistics") or {}).get("probabilities")
    p_play = float(sum(probs[:live_delay_bound + 1])) if probs else None
    proof["p_play"] = None if p_play is None else round(p_play, 4)
    if self.min_p_play > 0 and (p_play is None or p_play < self.min_p_play):
      proof["reason"] = "model_play_probability_below_floor"
      return result, proof
    cell = (int(candidate["x"]), int(candidate["y"]))
    target = self._suitable(cell, lanes)
    if target is None and self.mode == "lane":
      cell, target = self._lane_cell(candidate, lanes)
    if target is None:
      proof["reason"] = "cell_not_near_threat"
      return result, proof
    ln, (name, tx, ty), dist = target
    result["delay"] = 0
    if cell != (int(candidate["x"]), int(candidate["y"])):
      result["x"], result["y"] = cell
      result["safe_own_half"] = cell[1] >= 16
    if now is not None:
      self.last_release[ln] = now
    proof.update(applied=True, reason="released", lane=ln, threat=[name, round(tx, 2), round(ty, 2)],
                 distance=round(dist, 2), cell=list(cell), policy_cell=[int(candidate["x"]), int(candidate["y"])],
                 effective_delay=0)
    result["threat_release"] = copy.deepcopy(proof)
    return result, proof

  def _defended(self, ln: str) -> bool:
    """One of our troops is already within defended_radius of every enemy
    troop on our side of this lane."""
    threats = self.threat_units.get(ln) or []
    return bool(threats) and all(
      any(math.hypot(ox - tx, oy - ty) <= self.defended_radius for _n, ox, oy in self.own_units)
      for _name, tx, ty in threats)

  def _suitable(self, cell: Tuple[int, int], lanes: Sequence[str]):
    """(lane, nearest threat, distance) when the cell is on our half, in a
    threatened lane and within max_distance of one of its enemy troops."""
    if cell[1] < OWN_HALF_MIN_Y:
      return None
    ln = lane(cell[0])
    if ln not in lanes or not self.threat_units.get(ln):
      return None
    cx, cy = cell[0] + CELL_TO_XY[0], cell[1] + CELL_TO_XY[1]
    best = min(self.threat_units[ln], key=lambda t: math.hypot(t[1] - cx, t[2] - cy))
    dist = math.hypot(best[1] - cx, best[2] - cy)
    return (ln, best, dist) if dist <= self.max_distance else None

  def _lane_cell(self, candidate: Dict[str, Any], lanes: Sequence[str]):
    """Best legal cell by the model's own x / y probabilities among cells of a
    threatened lane on our half within max_distance of its enemy troops."""
    sp = candidate.get("spatial_statistics") or {}
    px, py = sp.get("x_probabilities"), sp.get("y_probabilities")
    if not px or not py or len(px) != 18 or len(py) != 32:
      return None, None
    best_cell, best_p, best_target = None, -1.0, None
    for x in range(18):
      for y in range(OWN_HALF_MIN_Y, 32):
        target = self._suitable((x, y), lanes)
        if target is None:
          continue
        p = float(px[x]) * float(py[y])
        if p > best_p:
          best_cell, best_p, best_target = (x, y), p, target
    return best_cell, best_target

  def describe(self) -> Dict[str, Any]:
    return {"mode": self.mode, "threat_y": THREAT_Y, "defenders": sorted(self.defenders),
            "persist_frames": self.persist_frames, "max_gap_s": self.max_gap_s, "max_distance": self.max_distance,
            "min_p_play": self.min_p_play, "cooldown_s": self.cooldown_s,
            "defended_radius": self.defended_radius, "recent_play_s": self.recent_play_s}
