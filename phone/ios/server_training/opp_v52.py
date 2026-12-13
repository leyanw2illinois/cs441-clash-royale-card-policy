"""Opponent play detector v5.2 (2026-11-19): V5.1 made robust to the live frame rate (copy of opp_v51.py, frozen).

V5.2 changes vs V5.1 (identical output while the median frame interval is <= rate_dead_zone, i.e. at ~5 fps):
  * the detector tracks its median frame interval dt over the last rate_n intervals (gaps > gap_s excluded) and
    k = dt / rate_ref (0.2 s, the DEV rate) when dt > rate_dead_zone, else 1;
  * evidence windows that must contain several frames are widened to k x their seconds (spell_win, raw_hold;
    cluster_s optional, off: no DEV gain) and frame-count requirements are scaled to the same evidence time: spell hits
    1 + round((h - 1) / k), raw-path hits max(raw_h_min, 1 + round((h_known - 1) / k)); a spell accepted on fewer
    frames than at 5 fps needs max conf >= spell_conf_lowfps;
  * gaps > gap_s (frames not processed, e.g. while the bot verifies its own play) are left out of the rate estimate.
    An optional raw-path re-sync after a gap (gap_resync) is OFF: on DEV with 1.5-3 s gaps after every own tap it
    removed 7 false plays but also 6 true ones (plays made during the gap), policy metric within noise.

V5.1 description:

V5.1 changes vs V5 (all chosen on DEV leave-one-game-out, see analysis_opp_v51_20261119/):
  * side: a clock is the opponent's only when its boxes are mostly labelled enemy (V5 also took own-labelled clocks
    on the enemy half: own ice golems at the bridge draw a 2nd own clock ~3.5 cells up -> "opponent" ice golem);
  * clocks that stay at one spot for >= static_clock_s are not deploy clocks (static screen-edge phantom);
  * own spells: -2.5..4 s around the fed tap (offline the tap = replay t + troop elixir-drop delta, spells show earlier);
  * the same spell card is reported at most once per spell_dedup_s (fireball / goblin barrel flight = several onsets);
  * the-log / barbarian-barrel only when the box rolls >= roll_min cells toward our side (own logs roll away);
  * deadline emission needs P >= theta_final 0.5 (was 0.1);  raw-box path only for cards already in the deck
    (h_known 3 frames, conf >= 0.4; never for unknown cards).
Unchanged interface: OppPlayDetectorV51(unit_list).update(t, cls, bel, conf, xy, own_plays) -> [(t_seen, card, x, y)].

V5 description (still valid except for the items above):: clock-anchored probabilistic card naming + deck / cycle state, a raw-box
path for plays without a clock, and a spell path.  NEW file; opp_features.py / opp_clock.py are imported, not changed.

Input, one call per frame, in time order (streaming, no look-ahead):

  det = OppPlayDetectorV52(unit_list)                       # unit_list = KataCR label_list.unit_list (155 classes)
  rows = det.update(t, cls, bel, conf, xy, own_plays=own)
    t      frame time in seconds (any monotonic clock; own_plays must use the same clock)
    cls    (n,) int    detector class index into unit_list, for every box kept by the combo NMS (conf >= 0.1)
    bel    (n,) int    1 = enemy, 0 = own (the detector's side label; ignored near a clock)
    conf   (n,) float  box confidence
    xy     (n, 2)      arena cell of the BOX CENTRE: KataCR pixel2cell((x1 + x2) / 2, (y1 + y2) / 2), x 0..18 left to
                       right, y 0..32 with y = 0 at the enemy king tower (opponent half = small y)
    own_plays          the bot's own plays known so far: (t_tap, card, x, y) = tap time on the same clock, card name,
                       deploy cell; used to drop own clocks / own spells / own units
  -> list of (t_seen, card, x, y): t_seen = clock onset (clock path) or first box (raw / spell path), card = a
     card name of the event policy's card table, (x, y) = int deploy cell; t_known = t of this update.
  det.events: every emitted row as a dict (+ source, posterior, "replaces" = index of an earlier wrong row for
  corrections; a correction is ALSO returned as a normal row with the original t_seen).

Clock path (the deploy clock is shown for ~96 % of troop / building plays, at deploy cell + (0.54, 0.71)):
  onset / clustering as opp_clock.OppPlayDetectorV4.  Side: OURS when an own play (tap) lies 0.3-2.4 s before the
  onset within 2.5 cells (or within 6 cells when that card's unit shows up at the clock) and its unit appears, or
  nothing appears within own_wait and the clock is labelled own; else the opponent's when the clock is labelled enemy
  or lies on the enemy half.  For every opponent clock cluster the card is named from raw boxes of ANY side and ANY
  confidence >= 0.1 that appear NEW (not there 0.3-1.6 s before) inside an ellipse above the clock:
    score(c) = beta x max conf of c's natural classes (0 if none; Goblin Gang = goblins AND spear goblins,
               Skeleton Army vs Skeletons by the number of skeleton boxes)          (naming = "loglin", frozen)
             + log prior(c)
  (naming = "nb" = naive Bayes over class levels with learned confusion tables: worse on DEV, kept for the report)
  prior(c) = P(c in deck) x P(c in hand) x P(clock | c) x placement^place_temp, normalised, plus a null hypothesis
  "no opponent play" (rate by arena half).  P(in deck): 1 once revealed (deck weight >= deck_known_w), the free
  slots shared by corpus popularity (opponents of Hog 2.6 players), eps_full outside a complete deck (8 cards with
  weight >= deck_full_w); P(in hand): cyc[r] for the r-th most recent opponent play (4-card cycle), hand_base else;
  P(clock | c) and the null rate fitted on DEV, popularity / placement from the public corpus (opp_v5_tables.json).
  Emitted as soon as P(c | E) >= theta_early, else at t_max with P >= theta_final, else never.  Until t_fix the
  posterior keeps updating; another card with P >= theta_fix emits a correction ("replaces") and repairs deck / cycle.
Raw-box path (plays without a clock: hero cards, late Miner / Goblin Drill clocks): own greedy tracker on raw ENEMY
  boxes (no ByteTrack, conf >= 0.1); a new single-unit card (RAW_SKIP excluded) is a play when no clock cluster
  explains it and it is not spawned / own / pre-existing / a static phantom: >= h_known frames with conf >= c_known
  when the card is already in the deck, >= h_unknown frames with conf >= c_unknown otherwise, never outside a
  complete deck.  (Goblin Barrel comes from the spell path: its own class.)
Spell path: onset of a spell-class box (any side; no box of the class within 6 cells in the last 2 s), reported when
  it reaches spell_conf and spell_hits frames within spell_win (spell_hits - 1 once the spell is in the deck), for
  the spells in tables["spell_ok"] (fitted per spell on DEV: precision >= spell_prec_min, or no DEV truth and
  <= spell_fp_max_unseen false onsets); own spells dropped via own_plays (same card, -1..4 s after the tap).
Every reported card also updates the opponent deck / cycle / elixir state (spells and raw plays with lower weight).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

try:
  import opp_features as of
except ImportError:  # pragma: no cover
  from . import opp_features as of

HERE = Path(__file__).resolve().parent

# ------------------------------------------------------------------ frozen parameters (one dict)
PARAMS = dict(
  tables=str(HERE / "opp_v52_tables.json"),
  # clock onset / clusters (opp_clock v4 values)
  c_clock=0.5, onset_cells=2.0, onset_quiet_s=1.5, cluster_cells=2.5, cluster_s=0.4, clock_dxy=(0.54, 0.71),
  # side of a clock
  own_cells=2.5, own_lag=(0.3, 2.4), enemy_max_y=16.5,
  # evidence region around a clock (ellipse centred above the clock) and "new box" test
  reg_dx=2.2, reg_dy0=-1.4, reg_ry=3.0, t_pre=0.2, new_cells=1.5, new_win=(1.6, 0.3), lvl_hi=0.7,
  delay_bins=(0.0, 0.2, 0.4, 0.8, 1.2, 1.6, 2.0, 2.5, 3.0),
  army_n=6, army_r=3.5,
  # naming
  theta_early=0.9, theta_final=0.5, min_wait=0.0, t_max=2.5, t_fix=3.0, theta_fix=0.9,
  naming="loglin", beta=8.0, gang_bonus=0.05, army_pen=0.5,
  m_nat=2.0, m_conf=8.0, m_bg=1.0, m_clock=4.0, conf_min=2.0, ll_temp=1.0,
  # prior
  deck_n=8, eps_full=0.02, pop_a=0.5, hand_base=0.5, cyc=(0.03, 0.06, 0.12, 0.25), deck_theta=0.5,
  use_null=True, own_cells_far=6.0, deck_known_w=0.9, deck_full_w=1.5, w_raw_known=0.6, w_raw_unknown=0.5, w_spell=0.5, own_wait=0.4,
  ui_min_y=-1.2, ui_corner=(15.0, 0.5),
  # V5.1 precision rules (each switchable; values from DEV leave-one-game-out)
  side_need_bel=True, ghost=False, ghost_dx=1.0, ghost_dy=(2.5, 4.5), static_clock_s=4.0, static_cells=1.0,
  static_win=10.0, spell_dedup_s=3.0, roll_dir=True, roll_min=1.0, roll_cards=("the-log", "barbarian-barrel"),
  use_cycle=True, use_deck=True, use_pop=True,
  use_elixir=False, elx_slack=1.5, eps_elx=0.3,
  use_place=True, place_m=5.0, place_temp=0.5,
  # raw-box path
  raw_on=True, raw_hold=1.0, raw_match=2.0, raw_new_cells=3.0, raw_new_s=2.5, raw_clock_cells=3.5,
  raw_clock_dt=(-2.5, 1.0), h_known=3, c_known=0.4, h_unknown=99, c_unknown=0.85, raw_cooldown=4.0,
  raw_own_cells=1.5, raw_own_play_cells=4.0, raw_own_play_s=(0.0, 5.0), raw_spawn_s=3.0, raw_spawn_cells=6.0,
  raw_group_s=1.2,
  # spell path
  spell_on=True, spell_quiet_s=2.0, spell_quiet_cells=6.0, spell_win=0.8, spell_own_s=(-2.5, 4.0), start_gate_s=1.5,
  rate_ref=0.2, rate_dead_zone=0.33, cluster_s_scale=False, gap_resync=False, rate_n=9, gap_s=1.5, spell_conf_lowfps=0.85, raw_h_min=2,
  spell_known_relax=1, spell_conf=0.85, spell_hits=2, spell_prec_min=0.2, spell_fp_max_unseen=1, spell_collect=False,
)

# fallback spell list when the tables carry none (the frozen list is tables["spell_ok"], fitted on DEV)
SPELL_OK = {}
SPELLS = {"fireball", "the-log", "zap", "arrows", "poison", "rocket", "lightning", "earthquake", "giant-snowball",
          "barbarian-barrel", "tornado", "freeze", "rage", "graveyard", "goblin-barrel", "royal-delivery", "void",
          "goblin-curse", "vines", "clone", "mirror"}

# card names = the event policy's card table (event_policy frozen/pre_v3.pt vocab, 123 cards); checked in tests
POLICY_CARDS = (
  "archer-queen archers arrows baby-dragon balloon bandit barbarian-barrel barbarian-hut barbarians bats battle-healer "
  "battle-ram berserker bomb-tower bomber boss-bandit bowler cannon cannon-cart clone dark-prince dart-goblin "
  "earthquake electro-dragon electro-giant electro-spirit electro-wizard elite-barbarians elixir-collector "
  "elixir-golem executioner fire-spirit fireball firecracker fisherman flying-machine freeze furnace giant "
  "giant-skeleton giant-snowball goblin-barrel goblin-cage goblin-curse goblin-demolisher goblin-drill goblin-gang "
  "goblin-giant goblin-hut goblin-machine goblins goblinstein golden-knight golem graveyard guards heal-spirit "
  "hog-rider hunter ice-golem ice-spirit ice-wizard inferno-dragon inferno-tower knight lava-hound lightning "
  "little-prince lumberjack magic-archer mega-knight mega-minion mighty-miner miner mini-pekka minion-giant "
  "minion-horde minions mirror monk mortar mother-witch musketeer night-witch pekka phoenix poison prince princess "
  "rage ram-rider rascals rocket ronin royal-delivery royal-ghost royal-giant royal-hogs royal-recruits rune-giant "
  "skeleton-army skeleton-barrel skeleton-dragons skeleton-king skeletons sparky spear-goblins spirit-empress "
  "suspicious-bush tesla the-log three-musketeers tombstone tornado valkyrie vines void wall-breakers witch wizard "
  "x-bow zap zappies").split()
_PC = set(POLICY_CARDS)
# detector class -> policy card where opp_features.card_of gives a name the policy does not have
CANON_FIX = {"spear-goblin": "spear-goblins", "skeleton-dragon": "skeleton-dragons", "zappy": "zappies"}
# extra cards whose units are these detector classes (multi-unit cards without a class of their own)
EXTRA_NAT = {"goblin-gang": ("goblin", "spear-goblin"), "skeleton-army": ("skeleton", "skeleton-evolution"),
             "minion-horde": ("minion",), "three-musketeers": ("musketeer",)}
COST = {
  "archer-queen": 5, "archers": 3, "arrows": 3, "baby-dragon": 4, "balloon": 5, "bandit": 3, "barbarian-barrel": 2,
  "barbarian-hut": 6, "barbarians": 5, "bats": 2, "battle-healer": 4, "battle-ram": 4, "berserker": 2,
  "bomb-tower": 4, "bomber": 2, "boss-bandit": 6, "bowler": 5, "cannon": 3, "cannon-cart": 5, "clone": 3,
  "dark-prince": 4, "dart-goblin": 3, "earthquake": 3, "electro-dragon": 5, "electro-giant": 7, "electro-spirit": 1,
  "electro-wizard": 4, "elite-barbarians": 6, "elixir-collector": 6, "elixir-golem": 3, "executioner": 5,
  "fire-spirit": 1, "fireball": 4, "firecracker": 3, "fisherman": 3, "flying-machine": 4, "freeze": 4, "furnace": 4,
  "giant": 5, "giant-skeleton": 6, "giant-snowball": 2, "goblin-barrel": 3, "goblin-cage": 4, "goblin-curse": 2,
  "goblin-demolisher": 4, "goblin-drill": 4, "goblin-gang": 3, "goblin-giant": 6, "goblin-hut": 5,
  "goblin-machine": 5, "goblins": 2, "goblinstein": 5, "golden-knight": 4, "golem": 8, "graveyard": 5, "guards": 3,
  "heal-spirit": 1, "hog-rider": 4, "hunter": 4, "ice-golem": 2, "ice-spirit": 1, "ice-wizard": 3,
  "inferno-dragon": 4, "inferno-tower": 5, "knight": 3, "lava-hound": 7, "lightning": 6, "little-prince": 3,
  "lumberjack": 4, "magic-archer": 4, "mega-knight": 7, "mega-minion": 3, "mighty-miner": 4, "miner": 3,
  "mini-pekka": 4, "minion-horde": 5, "minions": 3, "mirror": 2, "monk": 5, "mortar": 4, "mother-witch": 4,
  "musketeer": 4, "night-witch": 4, "pekka": 7, "phoenix": 4, "poison": 4, "prince": 5, "princess": 3, "rage": 2,
  "ram-rider": 5, "rascals": 5, "rocket": 6, "royal-delivery": 3, "royal-ghost": 3, "royal-giant": 6,
  "royal-hogs": 5, "royal-recruits": 7, "skeleton-army": 3, "skeleton-barrel": 3, "skeleton-dragons": 4,
  "skeleton-king": 4, "skeletons": 1, "sparky": 6, "spear-goblins": 2, "suspicious-bush": 2, "tesla": 4,
  "the-log": 2, "three-musketeers": 9, "tombstone": 3, "tornado": 3, "valkyrie": 4, "void": 3, "wall-breakers": 2,
  "witch": 5, "wizard": 4, "x-bow": 6, "zap": 2, "zappies": 4}
SPAWNERS = {  # spawned unit card -> spawner cards (a new unit of the card near / with such a spawner is not a play)
  "skeletons": ("witch", "tombstone", "skeleton-king", "graveyard", "skeleton-barrel", "giant-skeleton"),
  "goblins": ("goblin-hut", "goblin-drill", "goblin-giant", "goblin-barrel", "goblin-gang"),
  "spear-goblins": ("goblin-hut", "goblin-giant", "goblin-gang"), "barbarians": ("barbarian-hut", "battle-ram"),
  "fire-spirit": ("furnace",), "bats": ("night-witch",), "golem": (), "elixir-golem": (),
}


# the raw-box path never reports these (multi-unit cards and units that spawners / deaths / splits also produce:
# they come with a deploy clock when played; their clock-less sightings on DEV were spawns, not plays)
RAW_SKIP = {"skeletons", "skeleton-army", "goblins", "spear-goblins", "goblin-gang", "barbarians", "elite-barbarians",
            "fire-spirit", "bats", "minions", "minion-horde", "guards", "royal-recruits", "rascals", "wall-breakers",
            "archers", "three-musketeers", "royal-hogs", "golem", "lava-hound", "phoenix", "elixir-golem",
            "skeleton-dragons", "zappies"}


def canon(name):
  """detector class name -> policy card name (None if the class is not a playable card of the table)."""
  c = CANON_FIX.get(name, of.card_of(name))
  return c if c in _PC else None


def _sm_log(counts, prior, m):
  """smoothed log probabilities of level counts toward prior probabilities."""
  n = float(sum(counts))
  return [math.log((counts[i] + m * prior[i]) / (n + m)) for i in range(len(counts))]


class NamingTables:
  """Smoothed log tables from the raw counts of opp_v5_tables.json (or a dict of the same layout)."""

  def __init__(self, raw, P):
    self.raw = raw
    self.bins = list(raw["bins"])
    nb = len(self.bins)
    g = raw["glob_nat"]                        # [bin][level] counts pooled over cards (strongest natural class)
    self.glob = [[(x + 1.0) / (sum(gb) + 3.0) for x in gb] for gb in g]
    self.nat = {c: {k: [_sm_log(v[b], self.glob[b], P["m_nat"]) for b in range(nb)] for k, v in d.items()}
                for c, d in raw["nat"].items()}  # card -> natural class -> [bin][level]
    self.nat_default = [[math.log(p) for p in self.glob[b]] for b in range(nb)]
    bgn = raw["bg_n"]                          # [bin] number of clusters
    self.bg = {}
    for k, cb in raw["bg"].items():            # class -> [bin][level] counts among clusters of other cards
      self.bg[k] = [_sm_log(cb[b], [1 - 2e-3, 1e-3, 1e-3], P["m_bg"]) for b in range(nb)]
    self.bg_default = [[math.log(1 - 2e-3), math.log(1e-3), math.log(1e-3)] for _ in range(nb)]
    self.bg_pres = {k: [1.0 - math.exp(v[b][0]) for b in range(nb)] for k, v in self.bg.items()}
    # learned confusions: card -> class -> [bin] presence counts, card n
    self.conf = {}
    for c, d in raw["conf"].items():
      n = raw["conf_n"][c]
      self.conf[c] = {}
      for k, cb in d.items():
        if max(cb) < P["conf_min"]:
          continue
        pos, neg = [], []
        for b in range(nb):
          bpr = self.bg_pres.get(k, [1e-3] * nb)[b]
          q = (cb[b] + P["m_conf"] * bpr) / (n[b] + P["m_conf"])
          q = min(max(q, 1e-4), 1 - 1e-4)
          pos.append(math.log(q / max(bpr, 1e-4))); neg.append(math.log((1 - q) / max(1 - bpr, 1e-4)))
        self.conf[c][k] = (pos, neg)
    cr = raw["clock_rate"]                     # card -> [n plays with a clock, n plays]; kind -> rate
    kr = raw["kind_clock_rate"]
    self.clock = {}
    for c in POLICY_CARDS:
      kind = "spell" if c in SPELLS else "unit"
      r0 = kr[kind]
      a, n = cr.get(c, [0, 0])
      self.clock[c] = (a + P["m_clock"] * r0) / (n + P["m_clock"])
    nd = raw["n_decks"]
    self.pop = {c: (raw["deck_count"].get(c, 0) + P["pop_a"]) / (nd + 2 * P["pop_a"]) for c in POLICY_CARDS}
    self.null = raw.get("null_rate", [0.0, 0.0])
    self.place = raw.get("place", {})
    self.place_all = {}
    for c, d in self.place.items():
      for b, n in d.items():
        self.place_all[b] = self.place_all.get(b, 0) + n
    self.place_tot = float(sum(self.place_all.values())) or 1.0

  def bin_of(self, dt):
    b = 0
    for i, v in enumerate(self.bins):
      if dt + 1e-9 >= v:
        b = i
    return b

  def place_ll(self, card, cell, m):
    if cell is None:
      return 0.0
    key = f"{int(np.clip(cell[0], 0, 17)) // 3},{int(np.clip(cell[1], 0, 31)) // 4}"
    pa = (self.place_all.get(key, 0) + 1.0) / (self.place_tot + 48.0)
    d = self.place.get(card, {})
    n = float(sum(d.values()))
    pc = (d.get(key, 0) + m * pa) / (n + m)
    return math.log(pc / pa)


def load_tables(path=None):
  return json.load(open(path or PARAMS["tables"]))


class OppPlayDetectorV52:
  def __init__(self, unit_list, tables=None, **kw):
    self.p = P = {**PARAMS, **kw}
    self.names = list(unit_list)
    self.n = len(self.names)
    self.clock_id = self.names.index("clock")
    raw = tables if tables is not None else load_tables(P["tables"])
    self.T = NamingTables(raw, P) if raw is not None and raw.get("nat") is not None else None
    self.spell_ok = dict(raw.get("spell_ok", SPELL_OK)) if raw is not None else dict(SPELL_OK)
    kinds = [of.U[nm][0] if nm in of.U else "?" for nm in self.names]
    self.kind = kinds
    self.canon = [canon(nm) for nm in self.names]
    self.evid = np.array([k in ("r", "b") for k in kinds] + [False])          # naming evidence classes
    self.unit_ok = np.array([k in ("r", "b") and self.canon[i] is not None and nm not in of.V2_NEVER_PLAY
                             for i, (k, nm) in enumerate(zip(kinds, self.names))] + [False])
    self.spell_cls = np.array([k == "s" and self.canon[i] in SPELLS for i, k in enumerate(kinds)] + [False])
    self.nat = {c: set() for c in POLICY_CARDS}                               # card -> natural class names
    for i, nm in enumerate(self.names):
      c = self.canon[i]
      if c is not None and kinds[i] in ("r", "b"):
        self.nat[c].add(nm)
    for c, ks in EXTRA_NAT.items():
      self.nat[c].update(ks)
    self.cands = [c for c in POLICY_CARDS]
    # state
    self.t = None
    self.p0 = self.p
    self.dts, self.k, self.gap = [], 1.0, False
    self.t_first = None
    self.static_hist = []
    self.clock_hist, self.unit_hist = [], []
    self.clusters, self.recent, self.log = [], [], []
    self.deck = {}                 # card -> confirmation weight
    self.plays = []                # opponent play history [(t_seen, card, event index)]
    self.elixir, self.el_t = 5.0, None
    self.events = []
    self.tracks, self.dead = [], []
    self.spell_hist = []           # (t, cls, x, y)
    self.spell_open = []
    self.spell_log = []
    self.spell_last = {}
    self.last_card_t = {}

  # ================================================================== deck / prior
  def known(self):
    return [c for c, w in self.deck.items() if w >= self.p["deck_known_w"] - 1e-9]

  def deck_full(self):
    return sum(1 for w in self.deck.values() if w >= self.p["deck_full_w"] - 1e-9) >= self.p["deck_n"]

  def _p_in_deck(self):
    P = self.p
    K = set(self.known())
    if not P["use_deck"]:
      K = set()
    out = {}
    if self.T is None:
      return {c: 1.0 for c in self.cands}
    pop = self.T.pop if P["use_pop"] else {c: 1.0 for c in self.cands}
    unk = [c for c in self.cands if c not in K]
    slots = max(0, P["deck_n"] - len(K))
    full = P["use_deck"] and self.deck_full()
    s = sum(pop[c] for c in unk) or 1.0
    for c in self.cands:
      if c in K:
        out[c] = 1.0
      elif full:
        out[c] = P["eps_full"] * pop[c] / s * len(unk)
      else:
        out[c] = max(min(1.0, max(slots, 0.5) * pop[c] / s), P["eps_full"] * pop[c] / s * len(unk))
    return out

  def _hand(self, t_ref):
    P = self.p
    h = {}
    if not P["use_cycle"]:
      return h
    last = [c for (ts, c, _) in sorted(self.plays, key=lambda r: r[0]) if ts < t_ref - 1e-6][-4:][::-1]
    for r, c in enumerate(last):
      if c not in h:
        h[c] = P["cyc"][r]
    return h

  def _elixir_at(self, t):
    if self.el_t is None:
      return 5.0
    return min(10.0, self.elixir + max(0.0, t - self.el_t) * of.elixir_rate(t))

  def prior(self, t_ref, cell=None, spell_ok=True):
    P = self.p
    pin = self._p_in_deck()
    hand = self._hand(t_ref)
    el = self._elixir_at(t_ref)
    lp = {}
    for c in self.cands:
      v = pin[c] * hand.get(c, P["hand_base"])
      if self.T is not None:
        v *= self.T.clock[c] if spell_ok else 1.0
      if P["use_elixir"] and COST.get(c, 3) > el + P["elx_slack"]:
        v *= P["eps_elx"]
      lp[c] = math.log(max(v, 1e-12))
      if P["use_place"] and self.T is not None:
        lp[c] += P["place_temp"] * self.T.place_ll(c, cell, P["place_m"])
    return lp

  # ================================================================== naming
  def levels(self, cl):
    lv = {}
    for k, cf in cl["ev"].items():
      lv[k] = 2 if cf >= self.p["lvl_hi"] else 1
    return lv

  def loglik(self, cl, t):
    """card -> evidence score of the cluster up to t (log scale, compared across cards).
    naming = "loglin" (frozen choice, DEV LOGO): beta x max confidence of the card's natural classes (0 if none);
    "nb": naive Bayes over class levels with the fitted tables (kept for the comparison in the report)."""
    if self.p["naming"] == "loglin":
      return self._loglin(cl)
    T = self.T
    b = T.bin_of(t - cl["t0"])
    lv = self.levels(cl)
    army = cl["army"] >= self.p["army_n"]
    out = {}
    for c in self.cands:
      ll = 0.0
      nat = self.nat[c]
      tnc = T.nat.get(c, {})
      for k in nat:
        lvk = lv.get(k, 0)
        ll += tnc.get(k, T.nat_default)[b][lvk] - T.bg.get(k, T.bg_default)[b][lvk]
      cc = T.conf.get(c, {})
      for k, lvk in lv.items():
        if k in nat:
          continue
        e = cc.get(k)
        if e is not None:
          ll += e[0][b]
      for k, e in cc.items():
        if k not in nat and lv.get(k, 0) == 0:
          ll += e[1][b]
      if c == "skeleton-army":
        ll += 3.0 if army else -3.0
      elif c in ("skeletons",):
        ll += -3.0 if army else 0.0
      out[c] = ll
    return out

  def _loglin(self, cl):
    P = self.p
    ev = cl["ev"]
    army = cl["army"] >= P["army_n"]
    out = {}
    for c in self.cands:
      e = 0.0
      for k in self.nat[c]:
        v = ev.get(k, 0.0)
        if v > e:
          e = v
      out[c] = e
    # Goblin Gang = goblins AND spear goblins: mean of the two (a lone kind is Goblins / Spear Goblins)
    out["goblin-gang"] = 0.5 * (ev.get("goblin", 0.0) + ev.get("spear-goblin", 0.0)) + \
        (P["gang_bonus"] if "goblin" in ev and "spear-goblin" in ev else 0.0)
    if "goblin" in ev and "spear-goblin" in ev:
      out["goblin-gang"] = max(out["goblin-gang"], max(ev["goblin"], ev["spear-goblin"]) + P["gang_bonus"])
    if army:
      out["skeletons"] -= P["army_pen"]
    else:
      out["skeleton-army"] -= P["army_pen"]
    b = P["beta"]
    return {c: b * v for c, v in out.items()}

  def posterior(self, cl, t):
    """card -> P(card | evidence); key None = 'not an opponent play' (null hypothesis, prior by arena half)."""
    lp = self.prior(cl["t0"], cl["cell"])
    m0 = max(lp.values())
    zp = math.log(sum(math.exp(v - m0) for v in lp.values())) + m0
    p0 = 0.0
    if self.p["use_null"] and self.T is not None:
      p0 = self.T.null[1 if cl["cell"][1] >= self.p["enemy_max_y"] else 0]
    ll = self.loglik(cl, t)
    a = self.p["ll_temp"]
    s = {c: math.log(max(1.0 - p0, 1e-12)) + lp[c] - zp + a * ll[c] for c in self.cands}
    if p0 > 0:
      s[None] = math.log(p0)
    m = max(s.values())
    z = sum(math.exp(v - m) for v in s.values())
    return {c: math.exp(v - m) / z for c, v in s.items()}

  # ================================================================== state updates
  def _register(self, t_seen, card, idx, w):
    self.plays.append((t_seen, card, idx))
    if w >= self.p["deck_theta"]:
      self.deck[card] = self.deck.get(card, 0.0) + w
    if self.el_t is None:
      self.elixir, self.el_t = 5.0, t_seen
    self.elixir = max(0.0, self._elixir_at(t_seen) - COST.get(card, 3))
    self.el_t = max(self.el_t, t_seen)
    self.last_card_t[card] = max(self.last_card_t.get(card, -1e9), t_seen)

  def _emit(self, out, t, t_seen, card, cell, source, p, replaces=None):
    x, y = int(round(float(np.clip(cell[0], 0, 17)))), int(round(float(np.clip(cell[1], 0, 31))))
    idx = len(self.events)
    self.events.append({"t_seen": t_seen, "t_known": t, "card": card, "x": x, "y": y, "source": source, "p": p,
                        "replaces": replaces})
    out.append((t_seen, card, x, y))
    if replaces is not None:
      old, wold = self.events[replaces]["card"], self.events[replaces]["p"]
      if wold >= self.p["deck_theta"] and self.deck.get(old, 0) > 0:
        self.deck[old] -= wold
        if self.deck[old] <= 1e-6:
          del self.deck[old]
      self.plays = [(ts, c, i) for (ts, c, i) in self.plays if i != replaces]
      self.elixir = min(10.0, self.elixir + COST.get(old, 3))
    self._register(t_seen, card, idx, p)
    return idx

  # ================================================================== main
  def _rate(self, t):
    """effective parameters for this frame: windows / hit counts scaled to the recent frame interval."""
    P0 = self.p0
    gap = self.t is not None and t - self.t > P0["gap_s"]
    if self.t is not None and not gap:
      self.dts = (self.dts + [t - self.t])[-P0["rate_n"]:]
    dt = float(np.median(self.dts)) if len(self.dts) >= 3 else P0["rate_ref"]
    k = dt / P0["rate_ref"] if dt > P0["rate_dead_zone"] else 1.0
    self.k = k
    self.gap = gap and k > 1.0 and P0["gap_resync"]   # off by DEV choice (cost 6 true plays for 7 false ones)
    if k == 1.0:
      return P0
    P = dict(P0)
    P["spell_win"] = P0["spell_win"] * k
    if P0["cluster_s_scale"]:
      P["cluster_s"] = max(P0["cluster_s"], P0["cluster_s"] * k)
    P["raw_hold"] = P0["raw_hold"] * k
    P["h_known"] = max(P0["raw_h_min"], 1 + int(round((P0["h_known"] - 1) / k)))
    return P

  def _spell_hits(self, h):
    if self.k == 1.0:
      return h
    return max(1, 1 + int(round((h - 1) / self.k)))

  def update(self, t, cls, bel, conf, xy, own_plays=()):
    self.p = P = self._rate(t)
    cls = np.asarray(cls, np.int64).reshape(-1); bel = np.asarray(bel).reshape(-1)
    conf = np.asarray(conf, np.float64).reshape(-1); xy = np.asarray(xy, np.float64).reshape(-1, 2)
    ok = (cls >= 0) & (cls < self.n) & (xy[:, 1] >= P["ui_min_y"]) & \
        ~((xy[:, 0] > P["ui_corner"][0]) & (xy[:, 1] < P["ui_corner"][1]))     # static phantoms on the timer panel
    cls, bel, conf, xy = cls[ok], bel[ok], conf[ok], xy[ok]
    out = []
    if self.t_first is None:
      self.t_first = t
    if t - self.t_first < P["start_gate_s"]:          # pre-battle / first frames: phantom spells at the screen corners
      cls, bel, conf, xy = cls[:0], bel[:0], conf[:0], xy[:0]
    self._clock_path(t, cls, bel, conf, xy, own_plays, out)
    if P["spell_on"]:
      self._spell_path(t, cls, bel, conf, xy, own_plays, out)
    if P["raw_on"]:
      self._raw_path(t, cls, bel, conf, xy, own_plays, out)
    self.t = t
    return out

  # ------------------------------------------------------------------ clock path
  def _own_cards(self, t0, cell, own_plays, cells=None):
    P = self.p
    lo, hi = P["own_lag"]
    r = P["own_cells"] if cells is None else cells
    return [o[1] for o in own_plays if lo <= t0 - o[0] <= hi and math.hypot(o[2] - cell[0], o[3] - cell[1]) <= r]

  def _is_ours(self, t0, cell, own_plays):
    return bool(self._own_cards(t0, cell, own_plays))

  def _inside(self, c, x, y):
    P = self.p
    dx, dy = x - c["xy"][0], y - c["xy"][1]
    return (dx / P["reg_dx"]) ** 2 + ((dy - P["reg_dy0"]) / P["reg_ry"]) ** 2 <= 1.0

  def _add_box(self, c, tb, k, x, y, cf):
    P = self.p
    if tb < c["t0"] - P["t_pre"] - 1e-9 or not self._inside(c, x, y):
      return
    nm = self.names[k]
    for (ko, xo, yo) in c["old"]:
      if ko == k and math.hypot(xo - x, yo - y) <= P["new_cells"]:
        return
    if cf > c["ev"].get(nm, 0.0):
      c["ev"][nm] = cf

  def _clock_path(self, t, cls, bel, conf, xy, own_plays, out):
    P = self.p
    # 1) onsets (opp_clock v4)
    self.clock_hist = [h for h in self.clock_hist if t - h[0] <= P["onset_quiet_s"]]
    ck = np.where((cls == self.clock_id) & (conf >= P["c_clock"]))[0]
    ck = ck[np.argsort(-conf[ck], kind="stable")]
    if P["static_clock_s"]:                    # clock boxes that stay at one spot for seconds are not deploy clocks
      ca = np.where(cls == self.clock_id)[0]
      self.static_hist = [h for h in self.static_hist if t - h[0] <= P["static_win"]] + [(t, xy[j][0], xy[j][1]) for j in ca]
    onsets = []
    for j in ck:
      p = xy[j]
      if P["ghost"] and any(abs(xy[k][0] - p[0]) <= P["ghost_dx"] and P["ghost_dy"][0] <= xy[k][1] - p[1] <= P["ghost_dy"][1]
                            for k in ck if k != j):
        continue                                 # second clock box drawn ~3.5 cells above a deploy clock (same frame)
      if P["static_clock_s"] and self._static_clock(t, p):
        continue
      if any(math.hypot(h[1] - p[0], h[2] - p[1]) <= P["onset_cells"] for h in self.clock_hist):
        continue
      if any(math.hypot(o[0][0] - p[0], o[0][1] - p[1]) <= P["onset_cells"] for o in onsets):
        continue
      onsets.append((p.copy(), int(bel[j])))
    self.clock_hist += [(t, xy[j][0], xy[j][1]) for j in ck]
    # 2) clusters
    w0, w1 = P["new_win"]
    for p, b in onsets:
      c = next((c for c in self.clusters + self.recent if t - c["t0"] <= P["cluster_s"] + 1e-9
                and math.hypot(*(c["xy"] - p)) <= P["cluster_cells"]), None)
      if c is None:
        c = {"t0": t, "pts": [p], "bels": [b], "xy": p.copy(), "ev": {}, "army": 0, "state": "open", "card": None,
             "eidx": None, "p": 0.0, "hist": []}
        c["cell"] = c["xy"] - np.asarray(P["clock_dxy"])
        c["old"] = [(k, x, y) for (tt, k, x, y, cf) in self.unit_hist
                    if t - w0 <= tt <= t - w1 and self._near_region(c, x, y)]
        self.clusters.append(c)
        for (tt, k, x, y, cf) in self.unit_hist:
          if tt >= t - P["t_pre"] - 1e-9:
            self._add_box(c, tt, k, x, y, cf)
      else:
        c["pts"].append(p); c["bels"].append(b)
        if c["state"] == "open" and c["eidx"] is None:
          c["xy"] = np.mean(c["pts"], 0); c["cell"] = c["xy"] - np.asarray(P["clock_dxy"])
    # 3) evidence of this frame
    sel = np.where(self.evid[cls])[0]
    sk = [j for j in sel if self.names[cls[j]] in ("skeleton", "skeleton-evolution")]
    live = [c for c in self.clusters if c["state"] in ("open", "emitted")]
    for c in live:
      for j in sel:
        self._add_box(c, t, int(cls[j]), float(xy[j][0]), float(xy[j][1]), float(conf[j]))
      if sk:
        n = sum(1 for j in sk if math.hypot(xy[j][0] - c["xy"][0], xy[j][1] - c["xy"][1] + 1.0) <= P["army_r"])
        c["army"] = max(c["army"], n)
    keep_s = w0 + 0.5
    self.unit_hist = [h for h in self.unit_hist if t - h[0] <= keep_s]
    self.unit_hist += [(t, int(cls[j]), float(xy[j][0]), float(xy[j][1]), float(conf[j])) for j in sel]
    # 4) side + naming
    for c in live:
      dt = t - c["t0"]
      if c["state"] == "open" and c.get("side") in (None, "own?"):
        oc = self._own_cards(c["t0"], c["cell"], own_plays)
        far = self._own_cards(c["t0"], c["cell"], own_plays, P["own_cells_far"])
        if not oc and any(k in c["ev"] for o in far for k in self.nat.get(o, ())):
          oc = far                               # own play a few cells away whose unit shows up at the clock
        if oc:
          # an own play matches in time / place: ours if its unit shows up, else the opponent's when the clock is
          # labelled enemy and nothing of ours appeared within own_wait
          if any(k in c["ev"] for o in oc for k in self.nat.get(o, ())):
            c["side"] = "own"
          elif dt >= P["own_wait"] - 1e-9:
            c["side"] = "opp" if np.mean(c["bels"]) >= 0.5 else "own"
          else:
            c["side"] = "own?"
            continue
        elif np.mean(c["bels"]) >= 0.5 or (not P["side_need_bel"] and c["cell"][1] < P["enemy_max_y"]):
          c["side"] = "opp"
        else:
          c["side"] = "ignored"
        if c["side"] != "opp":
          c["state"] = c["side"]
          continue
      if self.T is None:                       # collect mode (table fitting): evidence snapshots only
        c.setdefault("snap", []).append((round(dt, 4), dict(c["ev"]), c["army"]))
        if dt >= P["t_fix"] - 1e-9:
          c["state"] = "nocard"
        continue
      post = self.posterior(c, t)
      best = max((k for k in post if k is not None), key=post.get)
      pb = post[best]
      c["hist"].append((round(dt, 3), best, round(pb, 4)))
      if c["state"] == "open":
        if (dt >= P["min_wait"] - 1e-9 and pb >= P["theta_early"]) or (dt >= P["t_max"] - 1e-9 and pb >= P["theta_final"]):
          c["card"], c["p"] = best, pb
          c["eidx"] = self._emit(out, t, c["t0"], best, c["cell"], "clock", pb)
          c["state"] = "emitted"
        elif dt >= P["t_max"] - 1e-9:
          c["state"] = "nocard"
      elif c["state"] == "emitted":
        if best != c["card"] and pb >= P["theta_fix"]:
          old = c["eidx"]
          c["card"], c["p"] = best, pb
          c["eidx"] = self._emit(out, t, c["t0"], best, c["cell"], "clock_fix", pb, replaces=old)
        if dt >= P["t_fix"] - 1e-9:
          c["state"] = "done"
    closed = [c for c in self.clusters if c["state"] not in ("open", "emitted")]
    self.log += closed
    self.recent = [c for c in self.recent + closed if t - c["t0"] <= P["cluster_s"] + 1e-9]
    self.clusters = [c for c in self.clusters if c["state"] in ("open", "emitted")]

  def _static_clock(self, t, p):
    P = self.p
    ts = sorted({round(h[0], 3) for h in self.static_hist
                 if math.hypot(h[1] - p[0], h[2] - p[1]) <= P["static_cells"] and h[0] < t - 1e-9})
    if not ts:
      return False
    fr = np.median(np.diff(ts)) if len(ts) > 1 else 0.2
    return len(ts) * min(fr, 0.5) >= P["static_clock_s"]

  def _near_region(self, c, x, y):
    P = self.p
    dx, dy = x - c["xy"][0], y - c["xy"][1]
    return (dx / (P["reg_dx"] + 1.5)) ** 2 + ((dy - P["reg_dy0"]) / (P["reg_ry"] + 1.5)) ** 2 <= 1.0

  # ------------------------------------------------------------------ spell path
  def _spell_path(self, t, cls, bel, conf, xy, own_plays, out):
    P = self.p
    sel = np.where(self.spell_cls[cls])[0]
    self.spell_hist = [h for h in self.spell_hist if t - h[0] <= P["spell_quiet_s"] + P["spell_win"] + 0.5]
    for j in sel:
      k = int(cls[j]); card = self.canon[k]
      if card not in self.spell_ok and not P["spell_collect"]:
        continue
      x, y = float(xy[j][0]), float(xy[j][1])
      o = next((o for o in self.spell_open if o["k"] == k and math.hypot(o["x"] - x, o["y"] - y) <= P["spell_quiet_cells"]
                and t - o["t0"] <= P["spell_win"] + 1e-9), None)
      if o is not None:
        if t > o["t_last"]:
          o["hits"] += 1; o["t_last"] = t
        o["cf"] = max(o["cf"], float(conf[j]))
        o["dy"] = max(o["dy"], y - o["y"]); o["dy_min"] = min(o["dy_min"], y - o["y"])
      elif not any(h[1] == k and t - h[0] <= P["spell_quiet_s"] and math.hypot(h[2] - x, h[3] - y) <= P["spell_quiet_cells"]
                   for h in self.spell_hist):
        self.spell_open.append({"k": k, "card": card, "t0": t, "t_last": t, "x": x, "y": y, "hits": 1,
                                "cf": float(conf[j]), "done": False, "dy": 0.0, "dy_min": 0.0})
    self.spell_hist += [(t, int(cls[j]), float(xy[j][0]), float(xy[j][1])) for j in sel]
    K = set(self.known())
    full = self.deck_full()
    for o in self.spell_open:
      if o["done"]:
        continue
      cmin, hmin = self.spell_ok.get(o["card"], (9.0, 99))
      if o["card"] in K:
        hmin = max(1, hmin - P["spell_known_relax"])
      if full and o["card"] not in K:
        hmin = 99
      h5 = hmin
      hmin = self._spell_hits(hmin)
      if hmin < h5:                              # fewer frames than at 5 fps: ask for a stronger box
        cmin = max(cmin, P["spell_conf_lowfps"])
      if P["spell_collect"]:                   # table fitting: log every onset, report nothing
        if t - o["t0"] > P["spell_win"] + 1e-9:
          o["done"] = True
          lo, hi = P["spell_own_s"]
          o["own"] = any(op[1] == o["card"] and lo <= o["t0"] - op[0] <= hi for op in own_plays)
          self.spell_log.append(o)
        continue
      if o["cf"] >= cmin and o["hits"] >= hmin and P["roll_dir"] and o["card"] in P["roll_cards"] and o["dy"] < P["roll_min"]:
        if t - o["t0"] > P["spell_win"] + 1e-9:  # a rolling spell of the opponent moves toward our side (y up)
          o["done"] = True
        continue
      if o["cf"] >= cmin and o["hits"] >= hmin and t - self.spell_last.get(o["card"], -1e9) < P["spell_dedup_s"]:
        o["done"] = True                         # the same spell again within seconds = the same cast (flight / roll)
        continue
      if o["cf"] >= cmin and o["hits"] >= hmin:
        self.spell_last[o["card"]] = t
        o["done"] = True
        lo, hi = P["spell_own_s"]
        if any(op[1] == o["card"] and lo <= o["t0"] - op[0] <= hi for op in own_plays):
          o["state"] = "own"
          continue
        self._emit(out, t, o["t0"], o["card"], (o["x"], o["y"]), "spell", P["w_spell"])
      elif t - o["t0"] > P["spell_win"] + 1e-9:
        o["done"] = True
    self.spell_open = [o for o in self.spell_open if not o["done"]]

  # ------------------------------------------------------------------ raw-box path
  def _clock_explains(self, t0, x, y):
    P = self.p
    lo, hi = P["raw_clock_dt"]
    for c in self.clusters + self.log[-40:]:
      if c.get("side") in ("own",) or c["state"] in ("own", "ignored"):
        if lo <= c["t0"] - t0 <= hi and math.hypot(c["xy"][0] - x, c["xy"][1] - 0.9 - y) <= P["raw_clock_cells"]:
          return True
        continue
      if lo <= c["t0"] - t0 <= hi and math.hypot(c["xy"][0] - x, c["xy"][1] - 0.9 - y) <= P["raw_clock_cells"]:
        return True
    return False

  def _raw_path(self, t, cls, bel, conf, xy, own_plays, out):
    P = self.p
    self.dead = [d for d in self.dead if t - d["t_last"] <= P["raw_new_s"]]
    alive = []
    for tr in self.tracks:
      (alive if t - tr["t_last"] <= P["raw_hold"] else self.dead).append(tr)
    self.tracks = alive
    sel = np.where(self.unit_ok[cls] & (bel == 1))[0]
    own_boxes = [(int(cls[j]), xy[j]) for j in np.where(bel != 1)[0]]
    used = set()
    new = []
    for j in sel[np.argsort(-conf[sel], kind="stable")]:
      k = int(cls[j]); p = xy[j]
      best, bd = None, 1e9
      for i, tr in enumerate(self.tracks):
        if tr["k"] != k or i in used:
          continue
        d = math.hypot(tr["xy"][0] - p[0], tr["xy"][1] - p[1])
        if d <= P["raw_match"] + 4.0 * (t - tr["t_last"]) and d < bd:
          best, bd = i, d
      if best is not None:
        used.add(best)
        tr = self.tracks[best]
        if t > tr["t_last"]:
          tr["hits"] += 1
        tr["xy"] = p.copy(); tr["t_last"] = t; tr["cf"] = max(tr["cf"], float(conf[j]))
        continue
      fresh = not any(d["k"] == k and math.hypot(d["xy"][0] - p[0], d["xy"][1] - p[1]) <= P["raw_new_cells"]
                      for d in self.dead + self.tracks)
      fresh = fresh and not any(o[0] == k and math.hypot(o[1][0] - p[0], o[1][1] - p[1]) <= P["raw_own_cells"]
                                for o in own_boxes)
      new.append({"k": k, "xy": p.copy(), "xy0": p.copy(), "t0": t, "t_last": t, "hits": 1, "cf": float(conf[j]),
                  "cand": fresh and t > 0 and self.t is not None and not self.gap, "done": False})
    self.tracks += new
    K = set(self.known())
    full = self.deck_full()
    for tr in self.tracks:
      if not tr["cand"] or tr["done"]:
        continue
      card = self.canon[tr["k"]]
      if card in RAW_SKIP:
        tr["done"] = True
        continue
      x0, y0 = tr["xy0"]
      known = card in K
      if full and not known:
        continue
      need_h, need_c = (P["h_known"], P["c_known"]) if known else (P["h_unknown"], P["c_unknown"])
      if tr["hits"] < need_h or tr["cf"] < need_c:
        continue
      tr["done"] = True
      if self._clock_explains(tr["t0"], x0, y0):
        continue
      if y0 > P["enemy_max_y"] and card not in ("miner", "goblin-drill"):
        continue
      lo, hi = P["raw_own_play_s"]
      if any(op[1] == card and lo <= tr["t0"] - op[0] <= hi and math.hypot(op[2] - x0, op[3] - y0) <= P["raw_own_play_cells"]
             for op in own_plays):
        continue
      if self._spawned(card, tr["t0"], x0, y0):
        continue
      if tr["t0"] - self.last_card_t.get(card, -1e9) < P["raw_cooldown"]:
        continue
      self._emit(out, t, tr["t0"], card, (x0 - 0.5, y0 + 0.3), "raw", P["w_raw_known"] if known else P["w_raw_unknown"])

  def _spawned(self, card, t0, x, y):
    P = self.p
    sp = SPAWNERS.get(card, ())
    if not sp:
      return False
    for tr in self.tracks + self.dead:
      if self.canon[tr["k"]] in sp and t0 - tr["t_last"] <= P["raw_spawn_s"] and \
         math.hypot(tr["xy"][0] - x, tr["xy"][1] - y) <= P["raw_spawn_cells"]:
        return True
    return any(c in self.known() for c in sp) and card in ("skeletons", "goblins", "spear-goblins", "fire-spirit", "barbarians") \
        and any(c2 in sp and t0 - ts <= 10.0 for (ts, c2, _) in self.plays)
