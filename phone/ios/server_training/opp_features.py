"""Opponent play detection + opponent-state features (cycle, revealed deck, elixir estimate).

Top players track the opponent's elixir and card cycle ("he just used his Log,
Hog is safe for 4 cards").  The StARformer only sees ~10-25 s of arena
frames and has no notion of either, so here both are estimated from the
unit detections the policy already receives:

* ``detect_opp_plays``: an opponent play is a rise in the number of enemy
  units of one class above the maximum seen in the previous ``hold_s``
  seconds, confirmed on the next frame (causal: emitted one frame late),
  outside a per-card cooldown, and not explainable by a spawner on the field
  (Witch -> skeletons, Furnace -> fire spirits, ...).
* ``OppTracker``: replays those events into an elixir estimate (5 at start,
  1 per 2.8 s, double after 120 s, triple after 240 s, cap 10, cost on play)
  and the opponent's last four plays (cards that are certainly not in hand)
  plus the other revealed cards (candidates in hand).
* ``opp_feature_vector``: fixed-size float vector per frame; identical code is
  used for the training cache and for the live runner.

Everything is mirror invariant (no x positions), so lr_flip needs no change.
"""
from __future__ import annotations

import numpy as np

try:
  from unit_attributes import ATTR_NAMES, U
except ImportError:  # pragma: no cover
  from .unit_attributes import ATTR_NAMES, U

# unit class name -> card name (sub-units and spawned units map to their card)
CARD_OF = {
  "skeleton": "skeletons", "skeleton-evolution": "skeletons", "ice-spirit-evolution": "ice-spirit",
  "goblin": "goblins", "bat": "bats", "bat-evolution": "bats", "barbarian": "barbarians",
  "barbarian-evolution": "barbarians", "wall-breaker": "wall-breakers", "wall-breaker-evolution": "wall-breakers",
  "archer": "archers", "archer-evolution": "archers", "minion": "minions", "rascal-boy": "rascals",
  "rascal-girl": "rascals", "elixir-golem-big": "elixir-golem", "elixir-golem-mid": "elixir-golem",
  "elixir-golem-small": "elixir-golem", "phoenix-big": "phoenix", "phoenix-egg": "phoenix",
  "phoenix-small": "phoenix", "golemite": "golem", "lava-pup": "lava-hound", "guard": "guards",
  "elite-barbarian": "elite-barbarians", "royal-recruit": "royal-recruits", "royal-recruit-evolution": "royal-recruits",
  "royal-hog": "royal-hogs", "skeleton-king-skill": "skeleton-king", "tesla-evolution-shock": "tesla",
}
for _name in list(U):
  if _name.endswith("-evolution") and _name not in CARD_OF:
    CARD_OF[_name] = _name[: -len("-evolution")]
# units that are never a fresh play by themselves (death spawns / building spawns / abilities)
NEVER_PLAY = {"golemite", "lava-pup", "elixir-golem-mid", "elixir-golem-small", "phoenix-egg", "phoenix-small",
              "skeleton-king-skill", "tesla-evolution-shock", "rascal-girl", "dirt"}
# spawned unit -> spawners whose presence makes a rise of that unit ambiguous
SPAWNED_BY = {
  "skeleton": ("witch", "tombstone", "skeleton-king", "graveyard", "skeleton-barrel", "giant-skeleton"),
  "skeleton-evolution": ("witch", "tombstone", "skeleton-king", "graveyard"),
  "goblin": ("goblin-hut", "goblin-drill", "goblin-giant", "goblin-barrel"),
  "spear-goblin": ("goblin-hut", "goblin-giant"),
  "barbarian": ("barbarian-hut",), "fire-spirit": ("furnace",), "bat": ("night-witch",),
  "hog": ("mother-witch",), "rascal-boy": (), "guard": (),
}
KIND_SKIP = {"u", "t"}          # ui labels, towers
MULTI_WINDOW_S = 1.2            # several units of one card appear within this window -> one play
HOLD_S = 2.0                    # detector flicker tolerance
ENEMY_DEPLOY_MAX_Y = 16.5      # arena y (0 = enemy king side); own-side pockets need a tower down
CONFIRM_HITS = 3               # a new track must be seen on this many frames
COOLDOWN_S = 3.0                # the same card cannot be replayed within this time (4-card cycle)


def card_of(unit):
  return CARD_OF.get(unit, unit)


def cost_of(card):
  e = U.get(card) or U.get({"skeletons": "skeleton", "goblins": "goblin", "bats": "bat", "barbarians": "barbarian",
                            "wall-breakers": "wall-breaker", "archers": "archer", "minions": "minion",
                            "rascals": "rascal-boy", "elixir-golem": "elixir-golem-big", "phoenix": "phoenix-big",
                            "guards": "guard", "elite-barbarians": "elite-barbarian",
                            "royal-recruits": "royal-recruit", "royal-hogs": "royal-hog"}.get(card, ""))
  return float(e[5]) if e else 3.0


def playable(unit_name):
  e = U.get(unit_name)
  return e is not None and e[0] not in KIND_SKIP and unit_name not in NEVER_PLAY


def detect_opp_plays(frames, unit_list, enemy_bel=1, match_cells=2.5, hold_s=HOLD_S, version=1):
  """frames: list of (t_sec, cls_array, bel_array[, xy_array (n, 2) in cells]).

  A detection starts a new track when no live track of the same class lies
  within ``match_cells``; a new track is confirmed when it is matched again on
  the next frame (causal, emitted one frame late).  New tracks of one card
  within MULTI_WINDOW_S form one play.  Without positions, falls back to the
  per-class count rule.
  Returns list of (frame_idx_emitted, t_first_seen, card).
  """
  det = make_detector(unit_list, version, enemy_bel=enemy_bel, match_cells=match_cells, hold_s=hold_s)
  out = []
  for fr in frames:
    out += det.update(fr[0], fr[1], fr[2], fr[3] if len(fr) > 3 else None)
  return out


class OppPlayDetector:
  """Streaming form of detect_opp_plays: call update() once per frame, in order."""

  def __init__(self, unit_list, enemy_bel=1, match_cells=2.5, hold_s=HOLD_S):
    self.names = list(unit_list)
    self.enemy_bel, self.match_cells, self.hold_s = enemy_bel, match_cells, hold_s
    self.tracks = []              # dicts: cls, xy, t_last, t0, hits, confirmed, candidate
    self.last_play = {}
    self.i = 0

  def update(self, t, cls, bel, xy=None):
    """Returns [(frame_idx, t_first_seen, card)] confirmed on this frame."""
    names, i, last_play = self.names, self.i, self.last_play
    cls, bel = np.asarray(cls), np.asarray(bel)
    xy = np.asarray(xy, np.float32) if xy is not None else None
    out = []
    sel = np.where((bel == self.enemy_bel) & (cls >= 0) & (cls < len(names)))[0]
    present = {names[cls[j]] for j in sel}
    tracks = [tr for tr in self.tracks if t - tr["t_last"] <= self.hold_s]
    used = set()
    new_tracks = []
    for j in sel:
      c = int(cls[j]); p = xy[j] if xy is not None else None
      best, bd = None, 1e9
      for k, tr in enumerate(tracks):
        if tr["cls"] != c or k in used:
          continue
        dist = 0.0 if p is None else float(np.hypot(*(tr["xy"] - p)))
        lim = self.match_cells + 4.0 * (t - tr["t_last"])     # units move ~1-2 cells/s
        if dist <= lim and dist < bd:
          best, bd = k, dist
      if best is not None:
        used.add(best)
        tr = tracks[best]
        tr["hits"] = tr.get("hits", 1) + 1
        if not tr["confirmed"] and tr["hits"] >= CONFIRM_HITS:
          tr["confirmed"] = True
          if tr["candidate"]:
            card = card_of(names[c])
            if tr["t0"] - last_play.get(card, -1e9) >= MULTI_WINDOW_S and \
               tr["t0"] - last_play.get(card, -1e9) >= COOLDOWN_S:
              out.append((i, tr["t0"], card))
            last_play[card] = max(last_play.get(card, -1e9), tr["t0"]) if tr["t0"] - last_play.get(card, -1e9) < COOLDOWN_S else tr["t0"]
        tr["xy"] = p if p is not None else tr["xy"]; tr["t_last"] = t
      else:
        name = names[c]
        cand = playable(name) and not any(s in present for s in SPAWNED_BY.get(name, ()))
        if cand and p is not None and U[name][0] != "s" and p[1] > ENEMY_DEPLOY_MAX_Y:
          cand = False            # troops/buildings are deployed on the enemy half (top of the arena)
        new_tracks.append({"cls": c, "xy": p if p is not None else np.zeros(2, np.float32), "t_last": t,
                           "t0": t, "confirmed": i == 0, "candidate": cand and i > 0})
    tracks.extend(new_tracks)
    self.tracks = tracks
    self.i += 1
    return out


# ---------------------------------------------------------------- detector v2 (2026-11-10)
# Rules found on the user's 8 recorded games with RoyaleAPI truth (eval_opp_detector.py): v1 had precision 0.37,
# recall 0.50; 83 % of its false plays were cards the opponent did not even have (side units, mis-recognitions).
V2_ALL_RULES = ("never", "spells", "deploy", "goblin", "relabel", "own", "group", "barrel", "spawnmem")
V2_RULES = ("never", "spells", "goblin", "relabel", "own", "group", "barrel")   # deploy / spawnmem: no gain (ablation)
V2_NEVER_PLAY = NEVER_PLAY | {"bomb"}                     # death bombs (Giant Skeleton, Balloon, Bomb Tower)
V2_SPELLS_OK = {"barbarian-barrel", "graveyard", "poison", "goblin-barrel"}   # other spell detections were noise
V2_DEPLOY_ANYWHERE = {"miner", "goblin-drill"}
V2_GROUP_MIN = {"skeletons": 2, "goblins": 2, "spear-goblins": 2, "barbarians": 2, "minions": 2, "bats": 2,
                "guards": 2, "rascals": 2, "royal-recruits": 2}
V2_SPAWNED_BY = {**SPAWNED_BY, "barbarian": ("barbarian-hut", "battle-ram", "battle-ram-evolution"),
                 "barbarian-evolution": ("barbarian-hut", "battle-ram", "battle-ram-evolution")}
SPAWN_MEMORY_S = 3.0            # a spawner seen this recently explains new units of its kind


class OppPlayDetectorV2(OppPlayDetector):
  """v1 plus:
  * never: death bombs are never plays;  spells: only spell classes with a clean record count;
  * deploy: Miner / Goblin Drill may appear on our half;  goblin: goblins appearing on our half = Goblin Barrel,
    goblins + spear goblins together = Goblin Gang;
  * relabel: a new unit appearing within ``relabel_cells`` of an older enemy unit of another class is that unit
    re-labelled;  own: a new "enemy" unit on top of our own unit of the same class is a belonging flicker;
  * group: multi-unit cards need >= 2 units within MULTI_WINDOW_S;  barrel: a lone barbarian = Barbarian Barrel
    (decided when the group window closes, unless a Battle Ram just died there);
  * spawnmem: spawners seen in the last SPAWN_MEMORY_S explain their units (v1: same frame only).
  ``rules`` selects a subset for ablations."""

  def __init__(self, unit_list, enemy_bel=1, match_cells=2.5, hold_s=HOLD_S, confirm_hits=CONFIRM_HITS,
               relabel_cells=1.5, own_flicker_cells=1.5, rules=V2_RULES):
    super().__init__(unit_list, enemy_bel=enemy_bel, match_cells=match_cells, hold_s=hold_s)
    self.confirm_hits, self.relabel_cells, self.own_flicker_cells = confirm_hits, relabel_cells, own_flicker_cells
    self.rules = set(rules)
    self.pending = []           # open multi-unit groups
    self.gone = []              # recently dropped tracks (spawner memory, ram deaths)

  def _emit(self, out, t0, card):
    lp = self.last_play.get(card, -1e9)
    if t0 - lp >= COOLDOWN_S:
      out.append((self.i, t0, card)); self.last_play[card] = t0
    else:
      self.last_play[card] = max(lp, t0)

  def _card(self, name):
    return "spear-goblins" if name == "spear-goblin" else card_of(name)

  def _group_card(self, g):
    if g["fam"] == "goblin" and "goblin" in self.rules:
      if g["our_half"]:
        return "goblin-barrel"
      if {"goblins", "spear-goblins"} <= g["cards"]:
        return "goblin-gang"
      return next(iter(g["cards"])) if g["n"] >= 2 else None
    return g["fam"] if g["n"] >= V2_GROUP_MIN.get(g["fam"], 1) else None

  def update(self, t, cls, bel, xy=None):
    names, i, R = self.names, self.i, self.rules
    cls, bel = np.asarray(cls), np.asarray(bel)
    xy = np.asarray(xy, np.float32) if xy is not None else None
    out = []
    sel = np.where((bel == self.enemy_bel) & (cls >= 0) & (cls < len(names)))[0]
    own = [(int(cls[j]), xy[j]) for j in np.where((bel != self.enemy_bel) & (cls >= 0))[0]] if xy is not None else []
    present = {names[cls[j]] for j in sel}
    keep, dropped = [], []
    for tr in self.tracks:
      (keep if t - tr["t_last"] <= self.hold_s else dropped).append(tr)
    self.gone = [g for g in self.gone + dropped if t - g["t_last"] <= 5.0]
    tracks = keep
    if "spawnmem" in R:
      present |= {names[tr["cls"]] for tr in tracks + self.gone if t - tr["t_last"] <= SPAWN_MEMORY_S}
    spawned_by = V2_SPAWNED_BY if "spawnmem" in R else SPAWNED_BY
    used = set()
    new_tracks = []
    for j in sel:
      c = int(cls[j]); p = xy[j] if xy is not None else None
      best, bd = None, 1e9
      for k, tr in enumerate(tracks):
        if tr["cls"] != c or k in used:
          continue
        dist = 0.0 if p is None else float(np.hypot(*(tr["xy"] - p)))
        lim = self.match_cells + 4.0 * (t - tr["t_last"])
        if dist <= lim and dist < bd:
          best, bd = k, dist
      if best is not None:
        used.add(best)
        tr = tracks[best]
        tr["hits"] = tr.get("hits", 1) + 1
        if not tr["confirmed"] and tr["hits"] >= self.confirm_hits:
          tr["confirmed"] = True
          if tr["candidate"]:
            self._confirmed(out, tr)
        tr["xy"] = p if p is not None else tr["xy"]; tr["t_last"] = t
      else:
        new_tracks.append(self._new_track(c, p, t, i, present, spawned_by, tracks, own))
    for g in self.pending:              # groups: decide after every unit of this frame joined (goblin + spear = gang)
      if not g["emitted"] and not g["done"]:
        gc = self._group_card(g)
        if gc:
          g["emitted"] = True
          self._emit(out, g["t0"], gc)
    for g in self.pending:              # close group windows
      if not g["done"] and t - g["t0"] > MULTI_WINDOW_S:
        g["done"] = True
        if not g["emitted"] and g["fam"] == "barbarians" and g["n"] == 1 and "barrel" in R and not self._ram_died(g):
          self._emit(out, g["t0"], "barbarian-barrel")
    self.pending = [g for g in self.pending if not g["done"]]
    tracks.extend(new_tracks)
    self.tracks = tracks
    self.i += 1
    return out

  def _new_track(self, c, p, t, i, present, spawned_by, tracks, own):
    R, name = self.rules, self.names[c]
    kind = U[name][0] if name in U else "?"
    card = self._card(name)
    cand = playable(name) and not ("never" in R and name in V2_NEVER_PLAY) \
        and not any(s in present for s in spawned_by.get(name, ()))
    if cand and "spells" in R and kind == "s" and card not in V2_SPELLS_OK:
      cand = False
    our_half = False
    if cand and p is not None and kind != "s" and p[1] > ENEMY_DEPLOY_MAX_Y:
      if "deploy" in R and card in V2_DEPLOY_ANYWHERE:
        pass
      elif "goblin" in R and card == "goblins":
        our_half = True
      else:
        cand = False
    if cand and p is not None and "relabel" in R:
      if any(o["cls"] != c and o["t0"] < t - 0.5 and t - o["t_last"] <= 0.4 and float(np.hypot(*(o["xy"] - p))) <= self.relabel_cells
             for o in tracks):
        cand = False
    if cand and p is not None and "own" in R:
      if any(oc == c and float(np.hypot(*(op - p))) <= self.own_flicker_cells for oc, op in own):
        cand = False
    return {"cls": c, "xy": p if p is not None else np.zeros(2, np.float32), "t_last": t, "t0": t,
            "confirmed": i == 0, "candidate": cand and i > 0, "our_half": our_half}

  def _confirmed(self, out, tr):
    R = self.rules
    card = self._card(self.names[tr["cls"]])
    fam = "goblin" if ("goblin" in R and card in ("goblins", "spear-goblins")) else card
    if "group" not in R or (fam not in V2_GROUP_MIN and fam != "goblin"):
      if fam == "goblin" and tr.get("our_half"):
        card = "goblin-barrel"
      self._emit(out, tr["t0"], card)
      return
    g = next((g for g in self.pending if g["fam"] == fam and not g["done"] and tr["t0"] - g["t0"] <= MULTI_WINDOW_S), None)
    if g is None:
      g = {"fam": fam, "t0": tr["t0"], "n": 0, "cards": set(), "our_half": False, "xy": tr["xy"].copy(),
           "emitted": False, "done": False}
      self.pending.append(g)
    g["n"] += 1; g["cards"].add(card); g["our_half"] |= bool(tr.get("our_half"))   # decided at the end of the frame

  def _ram_died(self, g):
    for o in self.tracks + self.gone:
      if self.names[o["cls"]] in ("battle-ram", "battle-ram-evolution") and g["t0"] - o["t_last"] <= 2.0 \
         and float(np.hypot(*(o["xy"] - g["xy"]))) <= 3.0:
        return True
    return False


# ---------------------------------------------------------------- detector v3 (2026-11-16)
# From the miss analysis on the user's 8 recorded games (252 true opponent plays; v2 misses 75 of the 176 troop /
# building plays): 25 of the 75 were seen as the right enemy unit and dropped by a v2 rule.
V3_RULES = V2_RULES + ("deploy",)


class OppPlayDetectorV3(OppPlayDetectorV2):
  """v2 plus:
  * deploy: Miner / Goblin Drill may first be seen on our half (game rule; 9 of the 75 misses were Miners);
  * relabel only when the older unit is gone: a new unit next to an older enemy unit of another class counts as
    that unit re-labelled only if the older unit is NOT matched on this frame.  When both are on screen together
    it is a second unit (Witch behind a Giant, Balloon over a tank: 6 of the 75 misses).
  v1 / v2 are unchanged."""

  def __init__(self, unit_list, enemy_bel=1, match_cells=2.5, hold_s=HOLD_S, confirm_hits=CONFIRM_HITS,
               relabel_cells=1.5, own_flicker_cells=1.5, rules=V3_RULES):
    super().__init__(unit_list, enemy_bel=enemy_bel, match_cells=match_cells, hold_s=hold_s, confirm_hits=confirm_hits,
                     relabel_cells=relabel_cells, own_flicker_cells=own_flicker_cells, rules=rules)
    self._deferred = []         # (new track, look-alike older tracks) of the current frame

  def _new_track(self, c, p, t, i, present, spawned_by, tracks, own):
    relabel = "relabel" in self.rules
    if relabel:
      self.rules.discard("relabel")
    try:
      tr = super()._new_track(c, p, t, i, present, spawned_by, tracks, own)
    finally:
      if relabel:
        self.rules.add("relabel")
    if relabel and tr["candidate"] and p is not None:
      olds = [o for o in tracks if o["cls"] != c and o["t0"] < t - 0.5 and t - o["t_last"] <= 0.4
              and float(np.hypot(*(o["xy"] - p))) <= self.relabel_cells]
      if olds:
        tr["candidate"] = False             # decided at the end of the frame, when every detection has been matched
        self._deferred.append((tr, olds))
    return tr

  def update(self, t, cls, bel, xy=None):
    self._deferred = []
    out = super().update(t, cls, bel, xy)
    for tr, olds in self._deferred:
      if all(o["t_last"] == t for o in olds):   # every neighbour is still seen as itself -> this is another unit
        tr["candidate"] = True
    self._deferred = []
    return out


def make_detector(unit_list, version=1, **kw):
  """version 1 = the detector the opp training caches were built with (kept bit-identical); 2 = OppPlayDetectorV2;
  3 = OppPlayDetectorV3."""
  if version == 1:
    return OppPlayDetector(unit_list, **kw)
  if version == 2:
    return OppPlayDetectorV2(unit_list, **kw)
  if version == 3:
    return OppPlayDetectorV3(unit_list, **kw)
  raise ValueError(f"unknown detector version {version}")


class OppLiveFeatures:
  """Live runner helper: per observed frame -> opponent feature vector (same code as the training cache)."""

  def __init__(self, unit_list, version=1):
    self.det = make_detector(unit_list, version)
    self.tr = OppTracker()
    self.events = []

  def update(self, t_wall, game_t, cls, bel, xy):
    ev = self.det.update(t_wall, cls, bel, xy)
    self.events += ev
    self.tr.step(t_wall, game_t, [c for _, _, c in ev])
    return self.tr.features()

  def update_from_unit_infos(self, t_wall, game_t, unit_infos):
    cls, bel, xy = [], [], []
    for u in unit_infos or ():
      p = u.get("xy")
      if p is None or np.ndim(p) != 1 or len(p) != 2 or not np.all(np.isfinite(np.asarray(p, np.float64))):
        continue
      cls.append(u.get("cls") if u.get("cls") is not None else -1)
      bel.append(1 if u.get("bel") == 1 else 0)
      xy.append((float(p[0]), float(p[1])))
    return self.update(t_wall, game_t, np.array(cls, np.int64), np.array(bel, np.int64),
                       np.array(xy, np.float32).reshape(-1, 2))


def elixir_rate(game_t):
  if game_t < 120:
    return 1 / 2.8
  if game_t < 240:
    return 2 / 2.8
  return 3 / 2.8


class OppTracker:
  """Streaming opponent state; call ``step(t_wall, game_t, new_cards)`` once per frame."""

  def __init__(self):
    self.elixir = 5.0
    self.t = None
    self.plays = []             # (t_wall, card)
    self.seen = []              # revealed cards in order of first appearance

  def step(self, t_wall, game_t, new_cards=()):
    if self.t is not None:
      dt = max(0.0, t_wall - self.t)
      self.elixir = min(10.0, self.elixir + dt * elixir_rate(game_t))
    self.t = t_wall
    for card in new_cards:
      self.elixir = max(0.0, self.elixir - cost_of(card))
      self.plays.append((t_wall, card))
      if card not in self.seen:
        self.seen.append(card)

  def features(self):
    return opp_feature_vector(self.elixir, self.plays, self.seen, self.t or 0.0)


N_ATTR = len(ATTR_NAMES)
N_LAST = 4
CARD_VOCAB_SIZE = 192           # hashed card ids for the learned embedding (0 = none)


def card_attr(card):
  for name in (card, {"skeletons": "skeleton", "goblins": "goblin", "bats": "bat", "barbarians": "barbarian",
                      "wall-breakers": "wall-breaker", "archers": "archer", "minions": "minion",
                      "rascals": "rascal-boy", "elixir-golem": "elixir-golem-big", "phoenix": "phoenix-big",
                      "guards": "guard", "elite-barbarians": "elite-barbarian", "royal-recruits": "royal-recruit",
                      "royal-hogs": "royal-hog"}.get(card, "")):
    if name in U:
      from unit_attributes import row
      return np.asarray(row(U[name]), np.float32)
  return np.zeros(N_ATTR, np.float32)


_CARD_IDS = {}


def card_id(card):
  """Stable small id for a card name (sorted over the attribute table), 0 = none."""
  if not _CARD_IDS:
    cards = sorted({card_of(u) for u in U if playable(u)})
    for k, c in enumerate(cards):
      _CARD_IDS[c] = k + 1
  return _CARD_IDS.get(card, CARD_VOCAB_SIZE - 1)


# layout of the float vector (ids are stored as floats and cast in the model)
F_ELIXIR = 11                                   # one-hot of round(elixir)
F_LAST = N_LAST * (N_ATTR + 2)                  # attrs, age/20 clipped, valid flag
F_HAND = N_ATTR + 2                             # mean attrs of revealed-not-recent cards, count/8, any flag
F_IDS = N_LAST + 4                              # card ids: last four plays, up to four other revealed cards
F_TOTAL = F_ELIXIR + 1 + F_LAST + F_HAND + F_IDS


def opp_feature_vector(elixir, plays, seen, now):
  v = np.zeros(F_TOTAL, np.float32)
  v[int(round(min(10.0, max(0.0, elixir))))] = 1.0
  v[F_ELIXIR] = elixir / 10.0
  o = F_ELIXIR + 1
  last = plays[-N_LAST:][::-1]
  for k, (tp, card) in enumerate(last):
    b = o + k * (N_ATTR + 2)
    v[b:b + N_ATTR] = card_attr(card)
    v[b + N_ATTR] = min(1.0, max(0.0, now - tp) / 20.0)
    v[b + N_ATTR + 1] = 1.0
  o += F_LAST
  recent = {c for _, c in last}
  hand = [c for c in seen if c not in recent]
  if hand:
    v[o:o + N_ATTR] = np.mean([card_attr(c) for c in hand], 0)
    v[o + N_ATTR] = len(hand) / 8.0
    v[o + N_ATTR + 1] = 1.0
  o += F_HAND
  for k, (_, card) in enumerate(last):
    v[o + k] = card_id(card)
  for k, card in enumerate(hand[-4:]):
    v[o + N_LAST + k] = card_id(card)
  return v


def episode_opp_features(times, game_times, frames_cls_bel, unit_list, version=1):
  """Offline: per-frame feature matrix (n_frames, F_TOTAL) and the detected events.

  frames_cls_bel: per frame (cls, bel) or (cls, bel, xy)."""
  frames = [(t, *f) for t, f in zip(times, frames_cls_bel)]
  events = detect_opp_plays(frames, unit_list, version=version)
  by_idx = {}
  for i, _, card in events:
    by_idx.setdefault(i, []).append(card)
  tr = OppTracker()
  feats = np.zeros((len(frames), F_TOTAL), np.float32)
  for i, t in enumerate(times):
    tr.step(t, game_times[i], by_idx.get(i, ()))
    feats[i] = tr.features()
  return feats, events
