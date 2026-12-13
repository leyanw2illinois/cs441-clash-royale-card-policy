"""Opt-in "threat shield" for the event-policy backend (``--event-threat-shield``).

Why: after each own play the live bot cannot act for ~4 s, so it gets about three plays per enemy push.  The imitation
policy cycles cheap cards like a human who plays 15+ cards a minute; on the 90 lost Training Camp games of 2026-11-14
it answered 13-elixir pushes with ~7 elixir, put 42-55 % of its cheap troops > 5 cells from any enemy and 24 % of its
plays during a push in the wrong lane.  With one play per 4 s every play during a push must be a high-value defender
placed AT the threat.  This module decides that play; the caller (event_policy_backend.EventPolicyBackend) still runs
the model first and every gate of the live runner still applies to whatever is suggested.

Pure Python + numpy, no torch, deterministic.  Grid 18 x 32, enemy king y = 0, our king y = 31, river y ~15-16,
our legal cells y >= 17.  Unit coordinates are continuous body centres in cell units (cell (x, y) spans
[x, x+1) x [y, y+1)); distances are measured from cell centres (x + 0.5, y + 0.5).

  shield = ThreatShield()
  shield.reset()                                             # new game
  shield.observe([("giant", 14.2, 19.0), ...], t)            # every tick: enemy units (class name or card name)
  d = shield.decide(hand, elixir, card_probs, t)             # {"kind": "play" | "wait_for" | "pass" | "inactive", ...}
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

GRID_W, GRID_H = 18, 32
OWN_DECK = ("cannon", "fireball", "hog-rider", "ice-golem", "ice-spirit", "musketeer", "skeletons", "the-log")

# ----------------------------------------------------------------------------------------------- data: score table
# W[threat row][our card]: how well our card answers one elixir of that threat.  Rows not listed fall back to
# "default ground" / "default air".  hog-rider is 0 everywhere (never a defender while the shield is active).
SCORE_TABLE: Dict[str, Dict[str, float]] = {
  "balloon":        {"musketeer": 10, "cannon": 9, "fireball": 5, "ice-spirit": 4, "ice-golem": 2, "skeletons": 0, "the-log": 0},
  "giant":          {"cannon": 10, "musketeer": 8, "skeletons": 6, "ice-golem": 4, "ice-spirit": 2, "the-log": 1, "fireball": 1},
  "dark-prince":    {"cannon": 9, "ice-golem": 8, "skeletons": 7, "musketeer": 7, "ice-spirit": 4, "the-log": 2, "fireball": 1},
  "night-witch":    {"fireball": 6, "musketeer": 7, "ice-golem": 7, "cannon": 6, "the-log": 5, "ice-spirit": 5, "skeletons": 3},
  "bats":           {"ice-spirit": 7, "musketeer": 6, "ice-golem": 6, "fireball": 1, "cannon": 0, "skeletons": 0, "the-log": 0},
  "firecracker":    {"the-log": 9, "fireball": 6, "ice-golem": 5, "skeletons": 5, "musketeer": 4, "cannon": 3, "ice-spirit": 3},
  "electro-wizard": {"fireball": 6, "ice-golem": 7, "skeletons": 5, "musketeer": 5, "cannon": 5, "ice-spirit": 3, "the-log": 3},
  "default ground": {"cannon": 6, "musketeer": 6, "ice-golem": 5, "skeletons": 5, "ice-spirit": 4, "the-log": 3, "fireball": 2},
  "default air":    {"musketeer": 8, "ice-spirit": 5, "fireball": 4, "ice-golem": 2, "cannon": 0, "skeletons": 0, "the-log": 0},
}
# cards that only target buildings (and the miner-like cards that go straight for a tower)
BUILDING_TARGETERS = frozenset({"giant", "balloon", "hog-rider", "golem", "lava-hound", "royal-giant", "battle-ram",
                                "ram-rider", "goblin-giant", "electro-giant", "elixir-golem", "wall-breakers",
                                "royal-hogs", "miner", "goblin-drill"})
SMALL_AIR_SWARMS = frozenset({"bats", "minions", "minion-horde"})
# one play = several units: the card's cost counts ONCE for the whole group
GROUP_CARDS = frozenset({"bats", "skeletons", "skeleton-army", "goblins", "goblin-gang", "spear-goblins", "minions",
                         "minion-horde", "barbarians", "elite-barbarians", "wall-breakers", "archers", "guards",
                         "rascals", "royal-recruits", "royal-hogs", "three-musketeers", "skeleton-dragons"})
RANGED_SUPPORT = frozenset({"night-witch", "electro-wizard", "firecracker", "musketeer", "wizard", "witch", "princess",
                            "dart-goblin", "mother-witch", "executioner", "ice-wizard", "magic-archer", "hunter",
                            "archers", "spear-goblins", "baby-dragon", "electro-dragon", "inferno-dragon", "bowler"})
FIREBALL_SUPPORT = frozenset({"night-witch", "electro-wizard", "firecracker", "musketeer", "wizard", "witch"})
LOGGABLE = frozenset({"firecracker", "night-witch", "electro-wizard", "skeletons", "skeleton-army", "skeleton-barrel",
                      "goblins", "goblin-gang", "spear-goblins", "princess", "dart-goblin"})
NEVER_FIREBALL_ALONE = frozenset({"giant", "balloon", "dark-prince"})


# ----------------------------------------------------------------------------------------------- unit / card tables
def _load_tables():
  """class -> card mapping and unit attributes from ios/server_training/opp_features.py (the same tables the opponent
  feed uses); elixir costs from event_policy/data.py (the cost table of the event policy)."""
  here = Path(__file__).resolve().parent
  p = here / "server_training"
  if str(p) not in sys.path:
    sys.path.insert(0, str(p))
  import opp_features as of
  cost = None
  data_py = here.parents[1] / "event_policy" / "data.py"
  if data_py.is_file():
    spec = importlib.util.spec_from_file_location("_event_policy_data_for_threat_shield", data_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cost = dict(mod.COST)
  return of, cost


_OF, _COST = _load_tables()
_CARD_TO_UNIT = {"skeletons": "skeleton", "goblins": "goblin", "bats": "bat", "barbarians": "barbarian",
                 "wall-breakers": "wall-breaker", "archers": "archer", "minions": "minion", "rascals": "rascal-boy",
                 "elixir-golem": "elixir-golem-big", "phoenix": "phoenix-big", "guards": "guard",
                 "elite-barbarians": "elite-barbarian", "royal-recruits": "royal-recruit", "royal-hogs": "royal-hog",
                 "spear-goblins": "spear-goblin"}


def card_of(name: str) -> str:
  return _OF.card_of(name)


def card_cost(card: str) -> float:
  if _COST is not None and card in _COST:
    return float(_COST[card])
  return float(_OF.cost_of(card))


def unit_attr(name: str) -> Optional[tuple]:
  """(kind, flying, target, ranged, splash, cost, hp, speed) of a unit class or card name (None if unknown)."""
  U = _OF.U
  return U.get(name) or U.get(_CARD_TO_UNIT.get(name, "")) or U.get(_CARD_TO_UNIT.get(card_of(name), "")) \
      or U.get(card_of(name))


def is_flying(name: str) -> bool:
  a = unit_attr(name)
  return bool(a and a[1])


def keep_enemy_unit(name: str, *, ignore_own_deck_cards: bool = True, own_deck: Iterable[str] = OWN_DECK) -> bool:
  """Enemy-labelled troop / building of a playable class.  Spells, towers, UI labels, death spawns and (by default)
  classes of our own deck (in Training Camp those are mislabelled own units) are dropped."""
  a = _OF.U.get(name)
  if a is None:                          # a card name instead of a class name
    a = unit_attr(name)
    if a is None or a[0] not in ("r", "b"):
      return False
  elif not _OF.playable(name) or name in _OF.V2_NEVER_PLAY or a[0] not in ("r", "b"):
    return False
  if ignore_own_deck_cards and card_of(name) in set(own_deck):
    return False
  return True


def score_row(card: str, name: Optional[str] = None) -> str:
  if card in SCORE_TABLE and not card.startswith("default"):
    return card
  if card in SMALL_AIR_SWARMS:
    return "bats"
  fly = is_flying(name or card)
  if card in BUILDING_TARGETERS:
    return "balloon" if fly else "giant"
  return "default air" if fly else "default ground"


def score_weight(threat_card: str, our_card: str, name: Optional[str] = None) -> float:
  if our_card == "hog-rider":
    return 0.0
  return float(SCORE_TABLE[score_row(threat_card, name)].get(our_card, 0.0))


# ----------------------------------------------------------------------------------------------- placeable cells
# Cells a card can actually be dropped on with all towers alive (placeable_cells.json, exported from the crforge
# simulator's legality mask on 2026-11-15): troops cannot stand on the king tower (x 7-10, y 27-30), the princess towers
# (x 2-4 / 13-15, y 24-26), the back row outside x 6-11 or the two river-edge corners; a building (3 x 3) needs room
# around its centre cell.  Every cell the shield returns is snapped to this table (decide(..., snap_placeable=True)).
def _load_placeable() -> Dict[str, List[List[bool]]]:
  p = Path(__file__).resolve().parent / "placeable_cells.json"
  rows = json.load(open(p))["rows"]
  out = {}
  for kind, rr in rows.items():
    assert len(rr) == GRID_H and all(len(r) == GRID_W for r in rr), kind
    out[kind] = [[c == "1" for c in r] for r in rr]
  return out


PLACEABLE = _load_placeable()
_SPELLS_OWN_HALF = frozenset({"the-log", "barbarian-barrel"})


def placeable_kind(card: str) -> str:
  """troop / building / spell_own_half / spell_anywhere for a card name."""
  if card in _SPELLS_OWN_HALF:
    return "spell_own_half"
  a = unit_attr(card)
  if a is not None and a[0] == "b":
    return "building"
  if a is not None and a[0] == "s":
    return "spell_anywhere"
  return "troop"


def is_placeable(card: str, x: int, y: int) -> bool:
  return 0 <= x < GRID_W and 0 <= y < GRID_H and PLACEABLE[placeable_kind(card)][int(y)][int(x)]


def snap_cell(card: str, x: int, y: int) -> Optional[Tuple[int, int]]:
  """(x, y) itself when the card can be dropped there, else the nearest placeable cell: same lane (x < 9 / x >= 9)
  first, then any.  Ties: the smaller row change, then the smaller column change, then the row nearer to us, then
  the smaller x (deterministic).  None only if the table has no placeable cell at all."""
  x, y = int(x), int(y)
  if is_placeable(card, x, y):
    return x, y
  table = PLACEABLE[placeable_kind(card)]
  best = None
  for same_lane in (True, False):
    for cy in range(GRID_H):
      for cx in range(GRID_W):
        if not table[cy][cx] or (same_lane and (cx < GRID_W // 2) != (x < GRID_W // 2)):
          continue
        key = ((cx - x) ** 2 + (cy - y) ** 2, abs(cy - y), abs(cx - x), -cy, cx)
        if best is None or key < best[0]:
          best = (key, cx, cy)
    if best is not None:
      return best[1], best[2]
  return None


# ----------------------------------------------------------------------------------------------- geometry helpers
def _cell(x: float, y: float, *, spell: bool = False, min_own_y: int = 17) -> Tuple[int, int]:
  cx = int(min(max(math.floor(x), 0), GRID_W - 1))
  cy = int(min(max(math.floor(y), 0 if spell else min_own_y), GRID_H - 1))
  return cx, cy


def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
  return math.hypot(a[0] - b[0], a[1] - b[1])


def weighted_units(units: Sequence[Tuple[str, str, float, float]], *, dup_radius: float = 1.5,
                   max_per_card: int = 2) -> List[Dict[str, Any]]:
  """units: (class name, card, x, y).  Returns [{name, card, x, y, w}] where w is the elixir the unit stands for:
  a group card (bats, skeletons, ...) counts its cost once, split over its units; other cards count once per unit,
  after merging detections within ``dup_radius`` cells (duplicate boxes) and at most ``max_per_card`` times."""
  by_card: Dict[str, List[Tuple[str, float, float]]] = {}
  for name, card, x, y in units:
    by_card.setdefault(card, []).append((name, float(x), float(y)))
  out = []
  for card in sorted(by_card):
    pts = sorted(by_card[card], key=lambda u: (-u[2], u[1], u[0]))       # front unit first, deterministic
    c = card_cost(card)
    if card in GROUP_CARDS:
      for name, x, y in pts:
        out.append({"name": name, "card": card, "x": x, "y": y, "w": c / len(pts)})
      continue
    kept: List[Tuple[str, float, float]] = []
    for name, x, y in pts:
      if all(_dist((x, y), (kx, ky)) > dup_radius for _n, kx, ky in kept):
        kept.append((name, x, y))
    for name, x, y in kept[:max_per_card]:
      out.append({"name": name, "card": card, "x": x, "y": y, "w": c})
  return out


def fireball_circle(units: Sequence[Dict[str, Any]], *, radius: float = 2.5, min_y: float = 8.0) -> Optional[Dict[str, Any]]:
  """Best Fireball circle among weighted units with y >= min_y; centres searched over unit positions and pair
  midpoints.  Best = most elixir inside, then most units, then the centre nearest the members' cost-weighted centroid,
  then nearest to us (larger y), then smaller x."""
  pts = [u for u in units if u["y"] >= min_y]
  if not pts:
    return None
  centres = [(u["x"], u["y"]) for u in pts]
  for i in range(len(pts)):
    for j in range(i + 1, len(pts)):
      centres.append(((pts[i]["x"] + pts[j]["x"]) / 2.0, (pts[i]["y"] + pts[j]["y"]) / 2.0))
  best = None
  for cx, cy in centres:
    members = [u for u in pts if _dist((u["x"], u["y"]), (cx, cy)) <= radius + 1e-9]
    cost = sum(u["w"] for u in members)
    mx = sum(u["w"] * u["x"] for u in members) / max(cost, 1e-9)
    my = sum(u["w"] * u["y"] for u in members) / max(cost, 1e-9)
    key = (round(cost, 6), len(members), -round(_dist((cx, cy), (mx, my)), 6), round(cy, 6), -round(cx, 6))
    if best is None or key > best[0]:
      best = (key, cx, cy, members, cost)
  _key, cx, cy, members, cost = best
  return {"x": cx, "y": cy, "cost": cost, "n": len(members), "cards": sorted({u["card"] for u in members}),
          "mean_y": sum(u["y"] for u in members) / len(members)}


def fireball_ok(circle: Optional[Dict[str, Any]], *, min_cost: float = 6.0, min_cost_support: float = 5.0) -> bool:
  if circle is None:
    return False
  cards = set(circle["cards"])
  if len(cards) < 2:                     # >= 2 different units; never a lone Giant / Balloon / Dark Prince
    return False
  if circle["cost"] >= min_cost - 1e-9:
    return True
  return circle["cost"] >= min_cost_support - 1e-9 and bool(cards & FIREBALL_SUPPORT)


# ----------------------------------------------------------------------------------------------- the pure decision
def decide(units: Sequence[Tuple[str, float, float]], hand: Sequence[str], elixir: int,
           card_probs: Optional[Mapping[str, float]] = None, t: Optional[float] = None, *,
           persistent: Optional[Iterable[str]] = None, ignore_own_deck_cards: bool = True,
           own_deck: Sequence[str] = OWN_DECK, threat_y: float = 14.5, min_value: float = 3.0,
           tower_radius: float = 6.0, towers: Sequence[Tuple[float, float]] = ((3.5, 25.0), (14.5, 25.0)),
           min_norm_score: float = 3.0, dup_radius: float = 1.5, max_per_card: int = 2,
           fireball_radius: float = 2.5, fireball_min_y: float = 8.0, fireball_min_cost: float = 6.0,
           fireball_min_cost_support: float = 5.0, musketeer_range: float = 5.5, musketeer_clearance: float = 4.0,
           wait_margin: int = 1, min_own_y: int = 17, lane_rule: str = "value",
           fallback_rule: str = "clearance", snap_placeable: bool = True,
           force_card: Optional[str] = None) -> Dict[str, Any]:
  """One tick.  ``units``: enemy-labelled units of this tick, (class or card name, x, y).  ``persistent``: cards that
  have been seen on >= 2 ticks of this game (None = trust every unit).  Returns a dict with ``kind`` in
  play / wait_for / pass / inactive, the card and cell for "play" (and the card for "wait_for"), the threat value,
  lane, lead unit, the normalised scores of the hand cards and a reason string.
  ``lane_rule``: "value" (default; side with more threat elixir, cards scored on that side) or "mean_x" (the
  original spec: side of the cost-weighted mean x, cards scored on every threat unit).  ``fallback_rule``: Musketeer
  cell when no cell keeps ``musketeer_clearance`` from every enemy: "clearance" (default; the cell farthest from the
  nearest enemy) or "fixed" (the original spec: (7, 26) / (10, 26)).
  ``snap_placeable`` (default on): the returned cell is always one the card can be dropped on (placeable_cells.json):
  Musketeer candidates on tower tiles are skipped and any other chosen cell is moved to the nearest placeable cell
  (``snap_cell``); the original cell is reported as ``snapped_from``.
  ``force_card``: placement only - while a threat is active return this hand card (a troop or building, not the Hog)
  at the cell the shield's geometry gives it, without scoring, eligibility or elixir checks (kind "play", reason
  "placement_only"); "pass" if the card cannot be placed by the geometry."""
  if lane_rule not in ("value", "mean_x"):
    raise ValueError(f"unknown lane_rule {lane_rule!r}")
  hand = [str(c) for c in hand]
  probs = {str(k): float(v) for k, v in (card_probs or {}).items()}
  keep = set(persistent) if persistent is not None else None
  enemy = []
  for name, x, y in units:
    name = str(name)
    if not keep_enemy_unit(name, ignore_own_deck_cards=ignore_own_deck_cards, own_deck=own_deck):
      continue
    card = card_of(name)
    if keep is not None and card not in keep:
      continue
    enemy.append((name, card, float(x), float(y)))
  allw = weighted_units(enemy, dup_radius=dup_radius, max_per_card=max_per_card)
  threat = [u for u in allw if u["y"] >= threat_y]
  out: Dict[str, Any] = {"kind": "inactive", "card": None, "x": None, "y": None, "t": t, "elixir": int(elixir),
                         "value": round(sum(u["w"] for u in threat), 3), "lane": None, "lead": None, "lead_bt": None,
                         "scores": {}, "eligible": [], "n_threat_units": len(threat), "n_enemy_units": len(allw),
                         "threat_cards": sorted({u["card"] for u in threat}), "reason": ""}
  if not threat:
    out["reason"] = "no_enemy_on_our_half"
    return out
  value = sum(u["w"] for u in threat)
  near_tower = any(_dist((u["x"], u["y"]), tw) <= tower_radius for u in threat for tw in towers)
  if value < min_value - 1e-9 and not near_tower:
    out["reason"] = "threat_below_value"
    return out
  # Lane: the side holding more threat elixir (tie: the side of the deepest unit).  The spec's cost-weighted mean x
  # sent the Cannon to the wrong side on split pushes (Giant at our left tower + E-Wiz at the right bridge, 11-14
  # logs), and one play can only answer one lane, so cards are also scored on that lane's units only.
  side_v = {"left": sum(u["w"] for u in threat if u["x"] < 9.0), "right": sum(u["w"] for u in threat if u["x"] >= 9.0)}
  side_y = {k: max([u["y"] for u in threat if (u["x"] < 9.0) == (k == "left")] or [-1.0]) for k in side_v}
  if lane_rule == "mean_x":
    lane = "left" if sum(u["w"] * u["x"] for u in threat) / value < 9.0 else "right"
  else:
    lane = max(("left", "right"), key=lambda k: (round(side_v[k], 6), side_y[k], k == "right"))
  s = -1 if lane == "left" else 1
  in_lane = [u for u in threat if (u["x"] < 9.0) == (lane == "left")]
  if not in_lane:                        # mean_x rule with every unit on the other side of x = 9
    in_lane = list(threat)
  scored = threat if lane_rule == "mean_x" else in_lane
  lane_value = sum(u["w"] for u in scored)
  lead = max(in_lane, key=lambda u: (u["y"], -abs(u["x"] - 8.5), u["card"]))
  bts = [u for u in in_lane if u["card"] in BUILDING_TARGETERS]
  lead_bt = max(bts, key=lambda u: (u["y"], u["card"])) if bts else None
  out.update(lane=lane, lane_value=round(lane_value, 3),
             lead={"card": lead["card"], "x": round(lead["x"], 2), "y": round(lead["y"], 2)},
             lead_bt=None if lead_bt is None else {"card": lead_bt["card"], "x": round(lead_bt["x"], 2),
                                                   "y": round(lead_bt["y"], 2)})
  # ---- scores and eligibility
  fb_pool = allw if lane_rule == "mean_x" else [u for u in allw if (u["x"] < 9.0) == (lane == "left")]
  circle = fireball_circle(fb_pool, radius=fireball_radius, min_y=fireball_min_y)
  fb_ok = fireball_ok(circle, min_cost=fireball_min_cost, min_cost_support=fireball_min_cost_support)
  log_targets = [u for u in scored if u["card"] in LOGGABLE and not is_flying(u["name"])]
  scores, eligible = {}, []
  for c in dict.fromkeys(hand):
    sc = sum(u["w"] * score_weight(u["card"], c, u["name"]) for u in scored) / lane_value
    scores[c] = round(sc, 3)
    if c == "hog-rider" or sc < min_norm_score - 1e-9:
      continue
    if c == "fireball" and not fb_ok:
      continue
    if c == "the-log" and not log_targets:
      continue
    eligible.append(c)
  out.update(scores=scores, eligible=list(eligible),
             fireball_circle=None if circle is None else {**circle, "x": round(circle["x"], 2), "y": round(circle["y"], 2),
                                                          "cost": round(circle["cost"], 3), "ok": fb_ok})
  if force_card is not None:
    if force_card not in hand or force_card in ("hog-rider", "fireball", "the-log") or \
        placeable_kind(force_card) not in ("troop", "building"):
      out.update(kind="pass", reason="placement_only_not_relocatable")
      return out
    pick, why = force_card, "placement_only"
  else:
    if not eligible:
      out.update(kind="pass", reason="no_eligible_card")
      return out
    order = sorted(eligible, key=lambda c: (-scores[c], -probs.get(c, 0.0), hand.index(c)))
    best = order[0]
    if card_cost(best) <= elixir:
      pick, why = best, "best"
    elif elixir >= card_cost(best) - wait_margin:
      out.update(kind="wait_for", card=best, reason=f"wait_for_{best}")
      return out
    else:
      pick = next((c for c in order if card_cost(c) <= elixir), None)
      why = "best_affordable"
      if pick is None:
        out.update(kind="pass", reason="no_affordable_eligible_card")
        return out
  # ---- placement
  lx, ly = lead["x"], lead["y"]
  if pick == "cannon":
    if lead_bt is not None and lead_bt["y"] >= 21.0:
      x, y = (8, 22) if s < 0 else (9, 22)
    else:
      x, y = (7, 20) if s < 0 else (10, 20)
  elif pick == "musketeer":
    xs = range(5, 9) if s < 0 else range(9, 13)
    cand, fallback = [], []
    for cx in xs:
      for cy in range(22, 29):
        if snap_placeable and not is_placeable("musketeer", cx, cy):     # king-tower tiles (x 7-10, y 27-28)
          continue
        c = (cx + 0.5, cy + 0.5)
        clear = min(_dist(c, (u["x"], u["y"])) for u in allw)
        rng = abs(_dist(c, (lx, ly)) - musketeer_range)
        if clear >= musketeer_clearance:
          cand.append((rng, -cy, abs(cx + 0.5 - 9.0), cx, cy))
        fallback.append((-round(clear, 6), rng, -cy, cx, cy))
    # no cell keeps 4 cells from every enemy: the spec's fixed (7, 26) / (10, 26) put the Musketeer on top of a
    # Night Witch in the 11-14 logs, so take the cell with the most clearance instead
    x, y = min(cand)[3:] if cand else (min(fallback)[3:] if fallback_rule == "clearance" else
                                       ((7, 26) if s < 0 else (10, 26)))
  elif pick == "ice-golem":
    nx = lx + 2.0 if lx < 9.0 else lx - 2.0
    nx = min(nx, 8.5) if s < 0 else max(nx, 9.0)
    x, y = _cell(nx, ly + 1.0, min_own_y=min_own_y)
  elif pick == "skeletons":
    sup = [u for u in scored if u["card"] in RANGED_SUPPORT and u["y"] >= min_own_y]
    if sup:
      u = max(sup, key=lambda u: (u["w"], u["y"], u["card"]))
      x, y = _cell(u["x"], u["y"], min_own_y=min_own_y)
    else:
      x, y = _cell(lx, ly + 1.0, min_own_y=min_own_y)
  elif pick == "ice-spirit":
    x, y = _cell(lx, ly + 2.0, min_own_y=min_own_y)
  elif pick == "fireball":
    shift = 1.0 if circle["mean_y"] < 22.0 else 0.0
    x, y = _cell(circle["x"], circle["y"] + shift, spell=True)
  elif pick == "the-log":
    u = max(log_targets, key=lambda u: (card_cost(u["card"]), u["y"], u["card"]))
    x, y = _cell(u["x"], u["y"] + 2.0, min_own_y=min_own_y)
  else:                                  # a card outside our deck table: stand behind the lead unit
    x, y = _cell(lx, ly + 1.0, min_own_y=min_own_y)
  x, y = int(min(max(x, 0), GRID_W - 1)), int(min(max(y, 0 if pick == "fireball" else min_own_y), GRID_H - 1))
  if snap_placeable:
    cell = snap_cell(pick, x, y)
    if cell is None:
      out.update(kind="pass", reason="no_placeable_cell")
      return out
    if cell != (x, y):
      out["snapped_from"] = [x, y]
      x, y = cell
  out.update(kind="play", card=pick, x=x, y=y, reason=why)
  return out


# ----------------------------------------------------------------------------------------------- stateful wrapper
class ThreatShield:
  """Keeps the per-game persistence counts and the current tick's enemy units; ``decide`` is the pure function."""

  def __init__(self, *, persistence_ticks: int = 2, ignore_own_deck_cards: bool = True,
               own_deck: Sequence[str] = OWN_DECK, threat_y: float = 14.5, min_value: float = 3.0,
               tower_radius: float = 6.0, towers: Sequence[Tuple[float, float]] = ((3.5, 25.0), (14.5, 25.0)),
               min_norm_score: float = 3.0, dup_radius: float = 1.5, max_per_card: int = 2,
               fireball_radius: float = 2.5, fireball_min_y: float = 8.0, fireball_min_cost: float = 6.0,
               fireball_min_cost_support: float = 5.0, musketeer_range: float = 5.5,
               musketeer_clearance: float = 4.0, wait_margin: int = 1, min_own_y: int = 17,
               lane_rule: str = "value", fallback_rule: str = "clearance", snap_placeable: bool = True,
               fill_in_only: bool = False, placement_only: bool = False, force_min_value: Optional[float] = None):
    # How the shield's answer is combined with the model's decision (``combine``); all off = the original behaviour.
    #   fill_in_only    the shield acts only when the model says wait; a model play is kept as it is
    #   placement_only  keep the model's card and timing; while a threat is active a defensive troop / building the
    #                   model plays is moved to the shield's cell for that card; no forced plays, no waits
    #   force_min_value with placement_only: also play the shield's own choice when the model waits and the threat
    #                   value is at least this
    self.fill_in_only = bool(fill_in_only)
    self.placement_only = bool(placement_only)
    self.force_min_value = None if force_min_value is None else float(force_min_value)
    self.persistence_ticks = int(persistence_ticks)
    self.ignore_own_deck_cards = bool(ignore_own_deck_cards)
    self.own_deck = tuple(own_deck)
    self.params = dict(ignore_own_deck_cards=self.ignore_own_deck_cards, own_deck=self.own_deck, threat_y=threat_y,
                       min_value=min_value, tower_radius=tower_radius, towers=tuple(towers),
                       min_norm_score=min_norm_score, dup_radius=dup_radius, max_per_card=max_per_card,
                       fireball_radius=fireball_radius, fireball_min_y=fireball_min_y,
                       fireball_min_cost=fireball_min_cost, fireball_min_cost_support=fireball_min_cost_support,
                       musketeer_range=musketeer_range, musketeer_clearance=musketeer_clearance,
                       wait_margin=wait_margin, min_own_y=min_own_y, lane_rule=lane_rule,
                       fallback_rule=fallback_rule, snap_placeable=bool(snap_placeable))
    self.reset()

  def reset(self) -> None:
    self.counts: Dict[str, int] = {}
    self.units: List[Tuple[str, float, float]] = []
    self.t: Optional[float] = None

  def observe(self, units: Sequence[Tuple[str, float, float]], t: Optional[float] = None) -> List[Tuple[str, float, float]]:
    """One tick of enemy-labelled units (class or card name, x, y).  Counts each card once per tick."""
    kept = [(str(n), float(x), float(y)) for n, x, y in units
            if keep_enemy_unit(str(n), ignore_own_deck_cards=self.ignore_own_deck_cards, own_deck=self.own_deck)]
    for card in sorted({card_of(n) for n, _x, _y in kept}):
      self.counts[card] = self.counts.get(card, 0) + 1
    self.units, self.t = kept, t
    return kept

  @property
  def persistent(self) -> set:
    return {c for c, n in self.counts.items() if n >= self.persistence_ticks}

  def decide(self, hand: Sequence[str], elixir: int, card_probs: Optional[Mapping[str, float]] = None,
             t: Optional[float] = None, units: Optional[Sequence[Tuple[str, float, float]]] = None,
             force_card: Optional[str] = None) -> Dict[str, Any]:
    return decide(self.units if units is None else units, hand, elixir, card_probs, self.t if t is None else t,
                  persistent=self.persistent, force_card=force_card, **self.params)

  def combine(self, model: Mapping[str, Any], hand: Sequence[str], elixir: int, t: Optional[float] = None,
              legal: Optional[Callable[[str], Any]] = None) -> Dict[str, Any]:
    """The shield's answer merged with the model's decision ``model`` (EventPolicyLive.decide: play, card, x, y,
    card_probs).  Returns {"action": "play" | "wait", "card", "x", "y", "source": "shield" | "shield_place" | "model"
    | None, "shield": the shield's own decision}.  ``legal(card) -> bool (H, W)`` is the caller's legality rule; a
    shield cell it rejects becomes "pass" (as event_policy_backend._shielded does).
    Default options: shield play -> that card / cell even if the model said wait; wait_for -> wait; pass / inactive ->
    the model.  See __init__ for fill_in_only / placement_only / force_min_value."""
    hand = [str(c) for c in hand]
    probs = model.get("card_probs") or {}
    model_play = bool(model.get("play"))

    def ok(sd):
      if sd["kind"] != "play":
        return sd
      card, x, y = sd["card"], int(sd["x"]), int(sd["y"])
      bad = card not in hand or not (0 <= x < GRID_W and 0 <= y < GRID_H)
      if not bad and legal is not None:
        bad = not bool(legal(card)[y][x])
      return dict(sd, kind="pass", reason="illegal_cell_" + str(sd.get("reason"))) if bad else sd

    def as_model():
      if model_play:
        return {"action": "play", "card": model.get("card"), "x": model.get("x"), "y": model.get("y"), "source": "model"}
      return {"action": "wait", "card": None, "x": None, "y": None, "source": None}

    sd = ok(self.decide(hand, elixir, probs, t))
    if self.placement_only:
      out = as_model()
      if model_play and sd["kind"] != "inactive":
        pd = ok(self.decide(hand, elixir, probs, t, force_card=str(model.get("card"))))
        if pd["kind"] == "play":
          out = {"action": "play", "card": pd["card"], "x": int(pd["x"]), "y": int(pd["y"]), "source": "shield_place"}
      elif not model_play and self.force_min_value is not None and sd["kind"] == "play" \
          and float(sd.get("value") or 0.0) >= self.force_min_value - 1e-9:
        out = {"action": "play", "card": sd["card"], "x": int(sd["x"]), "y": int(sd["y"]), "source": "shield"}
    elif self.fill_in_only and model_play:
      out = as_model()
    elif sd["kind"] == "play":
      out = {"action": "play", "card": sd["card"], "x": int(sd["x"]), "y": int(sd["y"]), "source": "shield"}
    elif sd["kind"] == "wait_for":
      out = {"action": "wait", "card": None, "x": None, "y": None, "source": "shield"}
    else:
      out = as_model()
    out["shield"] = sd
    return out
