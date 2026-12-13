"""Opt-in post-processing of the fused units that reach the policy.

The author's StateBuilder already votes a unit's side over each box track
(``bel_memory``) and its class over *bar* tracks (``cls_memory``).  The rules
here only use information available at that moment in the live loop (no
future frames), are deterministic, and are scored on the offline benchmark
against replay truth before anything is enabled:

* ``bar_colour_side`` -- a fused unit whose health bar is clearly red is the
  opponent's, clearly blue is ours; otherwise the author's side is kept.
* ``body_track_class_vote`` -- body-only units (no bar, so no author class
  vote) take the majority class of their body track id seen so far.
* ``own_deck_side`` -- a side-0 unit whose class cannot come from our 8 cards
  is not ours: with a red bar it is moved to side 1, otherwise dropped
  (an impossible unit is refused rather than guessed).
* ``own_card_blue_bar`` -- a side-1 unit whose class is one of our cards'
  units *and* whose bar is clearly blue is ours (both cues must agree).
* ``own_play_anchor`` -- a track born within 3 s of our own confirmed play,
  within 2.5 cells of its cell, with a unit class of that card, is ours for
  its whole life (the live loop knows its own plays exactly).
* ``opp_seen_flip`` -- modifies ``own_deck_side``: move the impossible side-0
  unit to side 1 (instead of dropping it) when the opponent has already shown
  that class on its own side in >= 3 earlier frames of this game.

Each rule can be combined with ``+``.  Live wiring: ``--unit-postprocess``
(``training_camp_live.py``); ``install_live_unit_postprocess`` attaches the
track ids / bar colour to each unit in-process (no source change) and strips
the helper keys before the state reaches the policy.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

RULES = ("bar_colour_side", "body_track_class_vote", "own_deck_side", "own_card_blue_bar", "own_play_anchor",
         "own_deck_flip", "opp_seen_flip")
# opp_seen_flip (modifies own_deck_side): move an impossible side-0 unit to
# side 1 instead of dropping it when the opponent already showed that class
# on its own side in at least this many earlier frames this game
OPP_SEEN_MIN_FRAMES = 3
# own_play_anchor: a track first seen within this window after our own play,
# within this distance of the played cell, with a unit class of the played
# card, is ours for the rest of its life
ANCHOR_WINDOW_S = (-0.3, 3.0)
ANCHOR_RADIUS = 2.5
# the live loop runs no arena perception during its ~1.7 s post-play hand
# confirmation, so a fast unit (Hog) may have walked off its cell when its
# track is first seen: allow for movement after the 1 s deploy time
ANCHOR_SPEED_CELLS_PER_S = 2.0
ANCHOR_MAX_RADIUS = 5.0


def anchor_radius(dt: float) -> float:
  return min(ANCHOR_MAX_RADIUS, ANCHOR_RADIUS + ANCHOR_SPEED_CELLS_PER_S * max(0.0, dt - 1.0))
# Live ``--unit-postprocess`` choices (selected on dev games only; see
# test_out/perception_20261108/REPORT.md).  Rules that hurt on dev
# (bar_colour_side alone, body_track_class_vote) or add phantom opponents
# (own_deck_flip) are benchmark-only.
ALIASES = {
  "anchor": "own_play_anchor",
  "deck": "own_card_blue_bar+own_deck_side+opp_seen_flip",
  "anchor_deck": "own_play_anchor+own_card_blue_bar+own_deck_side+opp_seen_flip",
}
LIVE_VARIANTS = tuple(ALIASES)

TOWERS = {"king-tower", "queen-tower", "cannoneer-tower", "dagger-duchess-tower"}
# a bar is "clearly" one colour when this share of its pixels is saturated
# red/blue and the other colour is (almost) absent
BAR_MIN_SHARE = 0.15
BAR_MAX_OTHER = 0.05


def bar_side(colour: Optional[Dict[str, float]]) -> Optional[int]:
  if not colour:
    return None
  red, blue = float(colour.get("red", 0.0)), float(colour.get("blue", 0.0))
  if red >= BAR_MIN_SHARE and blue <= BAR_MAX_OTHER:
    return 1
  if blue >= BAR_MIN_SHARE and red <= BAR_MAX_OTHER:
    return 0
  return None


def parse_rules(name: str) -> List[str]:
  name = ALIASES.get(name, name)
  rules = [r for r in name.split("+") if r]
  bad = [r for r in rules if r not in RULES]
  if bad or not rules:
    raise ValueError(f"unknown unit post-processing {name!r}; rules: {RULES}")
  return rules


class UnitPostprocessor:
  """Stateful, causal.  ``process`` takes fused units as dicts with keys
  cls, bel, xy and optional body/bar1/bar_level ({id, cls, bel}) and
  bar1_colour; returns new dicts (inputs are not mutated)."""

  def __init__(self, rules: Sequence[str], *, idx2unit: Dict[int, str], own_units: Iterable[str]):
    self.rules = list(rules)
    self.idx2unit = idx2unit
    self.own_units = set(own_units)
    self.stats = Counter()
    self.reset()

  def reset(self) -> None:
    self.body_classes: Dict[int, Counter] = defaultdict(Counter)
    self.seen_tracks: Dict[int, float] = {}
    self.own_tracks: set = set()
    self.own_plays: List[Tuple[float, Tuple[float, float], set]] = []
    self.opp_classes: Counter = Counter()

  def note_own_play(self, card: str, cell: Sequence[float], now: float) -> None:
    """Our own executed play (the live loop knows card, cell and time)."""
    from perception_truth import CARD_UNITS, base_card
    units = set(CARD_UNITS.get(base_card(card), ()))
    if units and cell is not None:
      self.own_plays.append((float(now), (float(cell[0]), float(cell[1])), units))

  def _name(self, cls) -> Optional[str]:
    return None if cls is None else self.idx2unit.get(int(cls))

  @staticmethod
  def _track(u) -> Optional[int]:
    for key in ("body", "bar1", "bar_level"):
      box = u.get(key)
      if isinstance(box, dict) and box.get("id") is not None:
        return int(box["id"])
    return None

  def process(self, units: Sequence[Dict[str, Any]], now: Optional[float] = None) -> List[Dict[str, Any]]:
    out = []
    if now is not None:
      self.own_plays = [p for p in self.own_plays if now - p[0] <= ANCHOR_WINDOW_S[1]]
    for unit in units:
      u = dict(unit)
      name = self._name(u.get("cls"))
      if name in TOWERS:
        out.append(u)
        continue
      tid = self._track(u)
      if "own_play_anchor" in self.rules and tid is not None and now is not None:
        born = self.seen_tracks.setdefault(tid, now)
        if tid not in self.own_tracks and u.get("xy") is not None and name is not None:
          for t_play, cell, play_units in self.own_plays:
            if (ANCHOR_WINDOW_S[0] <= born - t_play <= ANCHOR_WINDOW_S[1] and name in play_units and
                ((u["xy"][0] - cell[0]) ** 2 + (u["xy"][1] - cell[1]) ** 2) ** 0.5 <= anchor_radius(born - t_play)):
              self.own_tracks.add(tid)
              break
        if tid in self.own_tracks and u.get("bel") != 0:
          self.stats["own_play_anchor_to_ours"] += 1
          u["bel"] = 0
      body = u.get("body") or {}
      has_bar = any(u.get(k) for k in ("bar1", "bar_level"))
      if "body_track_class_vote" in self.rules and body.get("id") is not None and not has_bar:
        votes = self.body_classes[int(body["id"])]
        votes[int(body["cls"])] += 1
        majority = votes.most_common(1)[0][0]
        if u.get("cls") is not None and majority != int(u["cls"]):
          self.stats["class_from_body_vote"] += 1
          u["cls"] = majority
          name = self._name(majority)
      colour_side = bar_side(u.get("bar1_colour"))
      if "bar_colour_side" in self.rules and colour_side is not None and colour_side != u.get("bel"):
        self.stats["side_from_bar_colour"] += 1
        u["bel"] = colour_side
      if ("own_card_blue_bar" in self.rules and u.get("bel") == 1 and name in self.own_units
          and colour_side == 0):
        # two independent cues (class from our deck, blue bar) agree: ours
        self.stats["own_card_blue_bar_to_ours"] += 1
        u["bel"] = 0
      if "own_deck_flip" in self.rules and u.get("bel") == 0 and name is not None and name not in self.own_units:
        # comparison only (not offered live): always assume the class is right
        self.stats["own_deck_flipped"] += 1
        u["bel"] = 1
      if "own_deck_side" in self.rules and u.get("bel") == 0 and name is not None and name not in self.own_units:
        seen = "opp_seen_flip" in self.rules and self.opp_classes[name] >= OPP_SEEN_MIN_FRAMES
        if colour_side == 1 or seen:
          self.stats["own_deck_moved_to_opponent"] += 1
          u["bel"] = 1
        else:
          self.stats["own_deck_dropped"] += 1
          continue
      out.append(u)
    # classes the opponent has shown on its own side so far (causal)
    frame_classes = {self._name(u.get("cls")) for u in out if u.get("bel") == 1}
    for name in frame_classes:
      if name is not None and name not in TOWERS:
        self.opp_classes[name] += 1
    return out


def apply_variant(name: str, frames: List[Dict[str, Any]], *, idx2unit: Dict[int, str],
                  team_deck: Sequence[str], own_plays: Sequence[Tuple[str, Sequence[float], float]] = ()
                  ) -> List[Dict[str, Any]]:
  """Benchmark entry: run the causal post-processor over one game's frames.

  ``own_plays`` (card, cell, wall) stand in for the live loop's own executed
  actions; each is revealed to the processor only once its time has come."""
  import perception_truth as T
  pp = UnitPostprocessor(parse_rules(name), idx2unit=idx2unit, own_units=T.deck_units(team_deck))
  pending = sorted(own_plays, key=lambda p: p[2])
  k = 0
  out = []
  for f in sorted(frames, key=lambda r: r["wall"]):
    while k < len(pending) and pending[k][2] <= f["wall"]:
      pp.note_own_play(pending[k][0], pending[k][1], pending[k][2])
      k += 1
    out.append({**f, "units": pp.process(f["units"], now=f["wall"])})
  return out


# ---- live wiring ------------------------------------------------------------
class LiveUnitPostprocess:
  """Patch one SARBuilder's StateBuilder in-process (author source untouched).

  Each fused unit gets its body/bar track ids and bar colour, the rules run,
  then the helper keys are removed so the policy sees the author's format.
  The live loop supplies the capture time of each frame (``set_now``) and
  its own confirmed plays (``note_own_play``)."""

  def __init__(self, sar: Any, name: str):
    if name not in LIVE_VARIANTS:
      raise ValueError(f"unit post-processing {name!r} is not enabled for live use; choose {LIVE_VARIANTS}")
    import perception_truth as T
    from perception_extract import bar_colour
    from katacr.constants.label_list import idx2unit
    from katacr.policy.perceptron import state_builder as sb
    self.name = name
    self.now: Optional[float] = None
    self.pp = UnitPostprocessor(parse_rules(name), idx2unit=idx2unit, own_units=T.deck_units(T.OUR_DECK))
    builder = sar.state_builder
    original_get_state = builder.get_state
    original_reset = builder.reset
    original_items_info = sb.BarItem.get_unit_info
    pp = self.pp

    def get_state(verbose=False):
      def with_ids(item, verbose=False):
        info = original_items_info(item, verbose=verbose)
        if info is None:
          return None
        def box(b):
          return None if b is None else {"id": int(b[-4]), "cls": int(b[-2]), "bel": int(b[-1])}
        info = dict(info)
        info["_pp"] = {"body": box(item.body), "bar1": box(item.bar1), "bar_level": box(item.bar_level),
                       "bar1_colour": bar_colour(info.get("bar1"))}
        return info
      sb.BarItem.get_unit_info = with_ids
      try:
        state = original_get_state(verbose=verbose)
      finally:
        sb.BarItem.get_unit_info = original_items_info
      flat = [{**{k: v for k, v in u.items() if k != "_pp"}, **(u.get("_pp") or {}), "_orig": u}
              for u in state["unit_infos"]]
      kept = pp.process(flat, now=self.now)
      units = []
      for u in kept:
        orig = {k: v for k, v in u["_orig"].items() if k != "_pp"}
        orig["cls"], orig["bel"] = u["cls"], u["bel"]
        units.append(orig)
      state = dict(state)
      state["unit_infos"] = units
      return state

    def reset():
      pp.reset()
      return original_reset()

    builder.get_state = get_state
    builder.reset = reset

  def set_now(self, now: float) -> None:
    self.now = float(now)

  def note_own_play(self, card: str, cell: Sequence[float], now: float) -> None:
    self.pp.note_own_play(card, cell, now)

  def describe(self) -> Dict[str, Any]:
    return {"variant": self.name, "rules": self.pp.rules, "bar_min_share": BAR_MIN_SHARE,
            "bar_max_other": BAR_MAX_OTHER, "anchor_window_s": list(ANCHOR_WINDOW_S),
            "anchor_radius": ANCHOR_RADIUS, "anchor_speed_cells_per_s": ANCHOR_SPEED_CELLS_PER_S,
            "anchor_max_radius": ANCHOR_MAX_RADIUS, "opp_seen_min_frames": OPP_SEEN_MIN_FRAMES,
            "stats": self.pp.stats}
