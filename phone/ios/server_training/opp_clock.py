"""Clock-anchored opponent play detector (v4, 2026-11-17).

When a troop / building is placed, KataCR's ``clock`` class (the deploy clock drawn next to the new unit) appears on
the first frame the unit is shown (~1.4 s after the replay time of the play on the user's recorded games), at
(deploy cell + (0.54, 0.71)) with conf ~0.94.  The clock is used as the evidence that a card was played; the unit
boxes around it only name the card.

Fed per frame with the raw detector boxes after the combo NMS (conf >= 0.1):

  det = OppPlayDetectorV4(unit_list, variant="clock")      # "clock" | "full" | "none"; deck_lock=True for +deck
  plays = det.update(t, cls, bel, conf, xy, own_plays=own, tracked=(cls_t, bel_t, xy_t))
  -> [(t_seen, card, x, y)]   (t_known = t of this update; x, y = deploy cell)

Clock path
  * onset: a clock box (conf >= c_clock) with no clock box within onset_cells during the previous onset_quiet_s;
    onsets within cluster_cells / cluster_s form one cluster (multi-unit cards show several clocks).
  * side: OURS when within own_cells / own_s of one of ``own_plays`` ((t, card, x, y), same clock, deploy cells);
    else the opponent's when its clock boxes are mostly labelled enemy or it lies on the enemy half; else ignored.
  * card: raw boxes of playable troop / building classes (side label ignored) within id_cells of (clock + (0, id_dy))
    during [t_c - t_pre, t_c + t_id] that are new at that place (no box of the class within new_cells during the
    new_quiet_s before t_c - t_pre) vote one hit per frame; votes of a unit that a spawner card in the same cluster
    spawns (opp_features.SPAWNED_BY: witch -> skeletons, furnace -> fire spirits, ...) are credited to the spawner;
    goblins + spear goblins = Goblin Gang, goblins on our half = Goblin Barrel.  The leading card is emitted as soon
    as it has >= early_hits frame hits, >= share_min of all hits and >= margin x the hits of the runner-up, or at
    t_c + t_id if it has >= min_hits and passes both ratios; otherwise the cluster is closed without a card.  t_seen = clock onset, position = clock - clock_dxy.
Fallback (``tracked`` = the tracker's unit list of the frame): opp_features.OppPlayDetectorV3 on the tracked units.
  "clock": spell cards only;  "full": every card, de-duplicated against clock-path plays (same card within dedup_s /
  dedup_cells); a troop / building play needs an opponent clock cluster within gate_cells and gate_dt of its first
  sighting when gate == "all", or only for cards not yet emitted by the clock path when gate == "unseen".
deck_lock: once deck_n distinct cards were each emitted >= deck_confirm times, only those cards are voted / emitted.
opp_features.py is imported for the card tables and is not modified.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

try:
  import opp_features as of
except ImportError:  # pragma: no cover
  from . import opp_features as of

SPELL_CARDS = {"fireball", "the-log", "zap", "arrows", "poison", "rocket", "lightning", "earthquake", "giant-snowball",
               "barbarian-barrel", "tornado", "freeze", "rage", "graveyard", "goblin-barrel", "royal-delivery", "void",
               "goblin-curse", "vines", "clone", "mirror"}

# frozen 2026-11-17 after tuning on the DEV games only (08PY92C2CQGP, 089Y9898YYQY, 00YYYY9R99J0, 00YYYY9QPUPV):
# changed from the starting values: c_clock 0.3 -> 0.5, t_id 1.5 -> 2.5, single strong-conf hit rule -> margin 2.0,
# fallback gate for cards not yet seen via a clock ("unseen").
DEFAULTS = dict(
  c_clock=0.5, onset_cells=2.0, onset_quiet_s=1.5, cluster_cells=2.5, cluster_s=0.4,
  own_cells=2.5, own_s=1.5,
  id_cells=2.0, id_dy=-0.9, t_pre=0.2, t_id=2.5, new_cells=2.0, new_quiet_s=1.0,
  early_hits=3, min_hits=2, share_min=0.0, margin=2.0, spawner_credit=1,
  clock_dxy=(0.54, 0.71), cooldown_s=3.0,
  dedup_s=3.0, dedup_cells=3.0, gate="unseen", gate_cells=3.5, gate_dt=(-2.0, 0.5),
  deck_n=8, deck_confirm=2,
)


def _parents():
  par = {}
  for unit, spawners in of.SPAWNED_BY.items():
    par.setdefault(of.card_of(unit), set()).update(of.card_of(s) for s in spawners)
  return par


class OppPlayDetectorV4:
  def __init__(self, unit_list, variant="clock", deck_lock=False, **kw):
    self.names = list(unit_list)
    self.p = {**DEFAULTS, **kw}
    self.variant, self.deck_lock = variant, deck_lock
    self.clock_id = self.names.index("clock")
    self.n = len(self.names)
    self.card = [("spear-goblins" if nm == "spear-goblin" else of.card_of(nm)) for nm in self.names]
    self.votable = np.array([of.playable(nm) and nm not in of.V2_NEVER_PLAY and of.U[nm][0] in ("r", "b")
                             for nm in self.names] + [False])
    self.parent = _parents()
    self.clock_hist = []         # (t, x, y) clock boxes >= c_clock of previous frames
    self.unit_hist = []          # (t, cls, x, y, conf) votable boxes of previous frames
    self.clusters = []           # open clusters
    self.recent = []             # decided clusters still joinable (cluster_s)
    self.log = []                # every decided cluster (diagnostics, fallback gate)
    self.last_play = {}          # card -> t_seen of the last emitted play
    self.emitted = []            # (t_seen, card, x, y, source)
    self.count = Counter()       # card -> number of emissions
    self.fb = of.OppPlayDetectorV3(unit_list) if variant in ("clock", "full") else None
    self.fb_frames = []          # (t, cls, bel, xy) tracked frames of the last seconds (fallback positions)

  # ------------------------------------------------------------------ helpers
  def deck(self):
    return [c for c, k in self.count.items() if k >= self.p["deck_confirm"]]

  def _allowed(self, card):
    if not self.deck_lock:
      return True
    d = self.deck()
    return len(d) < self.p["deck_n"] or card in d

  def _cell(self, c):
    return c["xy"] - np.asarray(self.p["clock_dxy"])

  def _emit(self, out, t_seen, card, cell, source, floor=False):
    if not self._allowed(card):
      return False
    if t_seen - self.last_play.get(card, -1e9) < self.p["cooldown_s"]:
      return False
    f = int if floor else (lambda v: int(round(v)))
    x, y = f(float(np.clip(cell[0], 0, 17))), f(float(np.clip(cell[1], 0, 31)))
    out.append((t_seen, card, x, y))
    self.emitted.append((t_seen, card, x, y, source))
    self.last_play[card] = t_seen
    self.count[card] += 1
    return True

  def _is_ours(self, c, own_plays):
    cell = self._cell(c)
    return any(abs(o[0] - c["t0"]) <= self.p["own_s"] and np.hypot(o[2] - cell[0], o[3] - cell[1]) <= self.p["own_cells"]
               for o in own_plays)

  def _tally(self, c):
    """card -> hits after spawner credit and goblin merging."""
    hits = {k: set(v) for k, v in c["votes"].items()}
    if self.p["spawner_credit"]:
      for k in list(hits):
        for par in self.parent.get(k, ()):
          if par in hits and par != k:
            hits[par] |= hits.pop(k)
            break
    if "goblins" in hits and "spear-goblins" in hits:
      hits["goblin-gang"] = hits.pop("goblins") | hits.pop("spear-goblins")
    return {k: len(v) for k, v in hits.items() if self._allowed(k) or k == "goblin-gang"}

  def _decide(self, c, final):
    P = self.p
    h = self._tally(c)
    if not h:
      return None
    order = sorted(h, key=lambda k: (h[k], c["vsum"].get(k, 0.0)), reverse=True)
    best = order[0]
    if h[best] / sum(h.values()) < P["share_min"]:
      return None
    if len(order) > 1 and h[best] < P["margin"] * h[order[1]]:
      return None
    if h[best] >= P["early_hits"] or (final and h[best] >= P["min_hits"]):
      return best
    return None

  def _vote(self, c, tt, k, p, cf):
    P = self.p
    if not (c["t0"] - P["t_pre"] - 1e-9 <= tt <= c["t0"] + P["t_id"] + 1e-9):
      return
    if np.hypot(p[0] - c["xy"][0], p[1] - (c["xy"][1] + P["id_dy"])) > P["id_cells"]:
      return
    card = self.card[k]
    t_lo, t_hi = c["t0"] - P["t_pre"] - P["new_quiet_s"], c["t0"] - P["t_pre"] - 1e-9
    for (th, kh, xh, yh, _) in self.unit_hist:
      if kh == k and t_lo <= th < t_hi and np.hypot(xh - p[0], yh - p[1]) <= P["new_cells"]:
        return
    c["votes"].setdefault(card, set()).add(round(tt, 4))
    c["vsum"][card] = c["vsum"].get(card, 0.0) + cf

  # ------------------------------------------------------------------ main
  def update(self, t, cls, bel, conf, xy, own_plays=(), tracked=None):
    P = self.p
    cls = np.asarray(cls, np.int64).reshape(-1); bel = np.asarray(bel).reshape(-1)
    conf = np.asarray(conf, np.float64).reshape(-1); xy = np.asarray(xy, np.float64).reshape(-1, 2)
    out = []
    # 1) clock onsets
    self.clock_hist = [h for h in self.clock_hist if t - h[0] <= P["onset_quiet_s"]]
    ck = np.where((cls == self.clock_id) & (conf >= P["c_clock"]))[0]
    ck = ck[np.argsort(-conf[ck], kind="stable")]
    onsets = []
    for j in ck:
      p = xy[j]
      if any(np.hypot(h[1] - p[0], h[2] - p[1]) <= P["onset_cells"] for h in self.clock_hist):
        continue
      if any(np.hypot(o[0][0] - p[0], o[0][1] - p[1]) <= P["onset_cells"] for o in onsets):
        continue
      onsets.append((p.copy(), int(bel[j])))
    self.clock_hist += [(t, xy[j][0], xy[j][1]) for j in ck]
    # 2) clusters
    for p, b in onsets:
      c = next((c for c in self.clusters + self.recent if t - c["t0"] <= P["cluster_s"] + 1e-9
                and np.hypot(*(c["xy"] - p)) <= P["cluster_cells"]), None)
      if c is None:
        c = {"t0": t, "pts": [p], "bels": [b], "xy": p.copy(), "votes": {}, "vsum": {}, "state": "open", "card": None}
        self.clusters.append(c)
        for (tt, k, x, y, cf) in self.unit_hist:          # boxes of the t_pre before the onset vote too
          if tt >= t - P["t_pre"] - 1e-9:
            self._vote(c, tt, k, (x, y), cf)
      else:
        c["pts"].append(p); c["bels"].append(b)
        if c["state"] == "open":
          c["xy"] = np.mean(c["pts"], 0)
    # 3) votes of this frame
    sel = np.where((cls >= 0) & (cls < self.n))[0]
    sel = sel[self.votable[cls[sel]]]
    for c in self.clusters:
      for j in sel:
        self._vote(c, t, int(cls[j]), xy[j], float(conf[j]))
    keep_s = P["new_quiet_s"] + P["t_pre"] + 0.5
    self.unit_hist = [h for h in self.unit_hist if t - h[0] <= keep_s]
    self.unit_hist += [(t, int(cls[j]), float(xy[j][0]), float(xy[j][1]), float(conf[j])) for j in sel]
    # 4) decide clusters
    for c in self.clusters:
      final = t - c["t0"] >= P["t_id"] - 1e-9
      best = self._decide(c, final)
      if best is None:
        if final:
          c["state"] = "ours" if self._is_ours(c, own_plays) else "nocard"
        continue
      cell = self._cell(c)
      if self._is_ours(c, own_plays):
        c["state"] = "ours"
      elif not (np.mean(c["bels"]) >= 0.5 or cell[1] < of.ENEMY_DEPLOY_MAX_Y):
        c["state"] = "ignored"
      else:
        card = "goblin-barrel" if best == "goblins" and cell[1] >= of.ENEMY_DEPLOY_MAX_Y else best
        c["card"] = card
        c["state"] = "emitted" if self._emit(out, c["t0"], card, cell, "clock") else "suppressed"
    closed = [c for c in self.clusters if c["state"] != "open"]
    self.log += closed
    self.recent = [c for c in self.recent + closed if t - c["t0"] <= P["cluster_s"] + 1e-9]
    self.clusters = [c for c in self.clusters if c["state"] == "open"]
    # 5) fallback on tracked units
    if self.fb is not None and tracked is not None:
      tc, tb, tx = np.asarray(tracked[0]), np.asarray(tracked[1]), np.asarray(tracked[2], np.float32).reshape(-1, 2)
      self.fb_frames = [f for f in self.fb_frames if t - f[0] <= 8.0] + [(t, tc, tb, tx)]
      for _, t0, card in self.fb.update(t, tc, tb, tx):
        spell = card in SPELL_CARDS
        if self.variant == "clock" and not spell:
          continue
        pos = self._fb_pos(t0, card)
        if any(e[1] == card and abs(e[0] - t0) <= P["dedup_s"] and np.hypot(e[2] - pos[0], e[3] - pos[1]) <= P["dedup_cells"]
               for e in self.emitted):
          continue
        if not spell and (P["gate"] == "all" or (P["gate"] == "unseen" and not any(e[1] == card and e[4] == "clock" for e in self.emitted))):
          if not self._gate_ok(t0, pos):
            continue
        self._emit(out, t0, card, pos, "fallback", floor=True)
    return out

  def _gate_ok(self, t0, pos):
    lo, hi = self.p["gate_dt"]
    for c in self.log + self.clusters:
      if c["state"] in ("ours", "ignored"):
        continue
      cell = self._cell(c)
      if lo <= c["t0"] - t0 <= hi and np.hypot(cell[0] - pos[0], cell[1] - pos[1]) <= self.p["gate_cells"]:
        return True
    return False

  def _fb_pos(self, t0, card):
    """position of a fallback play: mean of the tracked enemy units of the card on the first frame >= t0 that has
    one (build_streams.py convention)."""
    for (tt, tc, tb, tx) in self.fb_frames:
      if tt < t0 - 1e-6:
        continue
      sel = [j for j in range(len(tc)) if tb[j] == 1 and 0 <= tc[j] < self.n
             and (self.card[tc[j]] == card or self.names[tc[j]] == card
                  or (card in ("goblin-barrel", "goblin-gang") and "goblin" in self.names[tc[j]]))]
      if sel:
        return tx[sel].mean(0)
    return np.array([8.5, 8.0])
