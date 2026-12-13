"""Clock-anchored automatic labels for real battle frames (v1 rules, 2026-11-17).  Offline, rawboxes only (no images).

Per game (13 games: 8 of 11-07, 5 BBD of 10-14), from the raw detector dump (rawboxes.npz: per-model boxes conf >= 0.05,
combo-NMS flags) and the replay truth (card, side, time, cell for every play):

1. teacher labels: boxes kept by the ORIGINAL combo NMS (orig_kept_combo, conf > 0.1) with conf >= 0.5, class and side
   from the detector.  Unit-class boxes in the two top-corner regions that combo_detect.py masks after tracking
   (region_masked) are not used as labels (they are spurious 'pekka' / 'mega-knight' on the corner UI; the UI classes
   there -- bar-level, emote -- are kept).
2. relabel tracks: every true play of a single-unit troop / building (both sides, opponent plays first) is seeded from
   the deploy clock (clock boxes conf >= 0.3 within 3 cells of the truth cell, clock onset in
   [t + delta_game - 0.5, t + delta_game + 1.0]; clock = deploy cell + (0.54, 0.71), unit centre = clock + (-0.04, -0.9)
   cells, measured on these games) or, without a clock, from the truth cell (unit centre = cell + (0.5, -0.2)).  Seed =
   a candidate box (any unit class, any side, conf >= 0.05, combo-NMS over the recorded >= 0.05 set) near the expected
   position in the first frames after the onset, true-class boxes first, never a box of a unit that was already on the
   field (generic class-agnostic tracker, >= 3 boxes of conf >= 0.2 before onset - 0.3 s) or of another play's track.
   Followed frame to frame: nearest candidate of similar size (w and h within x0.5..x2 of the track's recent boxes)
   within 1.5 cells; stop when lost > 0.6 s, when two non-overlapping candidates are equally close (< 0.2 cells
   apart), when the nearest is another play's box or a pre-existing unit's box, when it is a confident (>= 0.6) box of
   another unit of either deck not seen on the track in its first 1.5 s (after 1 s of age), or after 20 s.
   Every track box gets class = the card's KataCR class (hero -> base; evolution slot -> the teacher class if it already
   is X or X-evolution, else X) and bel = the true side; teacher unit boxes overlapping it (IoU >= 0.4) are removed.
3. multi-unit cards and spells: no relabel.
4. cards without a KataCR class (goblin-demolisher, berserker, ronin): frames where their track has a box are dropped.
5. frames in [onset, onset + 3 s] (spirits 1 s) of a single-unit play whose track has no box in that frame are dropped.
6. frames with a confident (>= 0.5) teacher unit box of a class no card of either deck can produce (directly, as its
   evolution only if the deck slot is an evolution, or by spawning) are dropped, unless that box was replaced by a track.
7. only episode steps (fitted battle start..end); every processed frame is kept with its time and game tag.
Changes after QA (2026-11-17, all in P / constants below): candidates = pre-NMS boxes with an NMS among unit classes
only, minus boxes lying on a UI overlay (clock / text / elixir / emote) or in the top-right timer panel; generic tracker
gate tightened (IoU >= 0.3 or <= 0.25 x box size); our plays: the placement ghost is not "pre-existing"; clock window
per card (miner -0.5..+2.5 s, goblin-drill -0.5..+4.5 s, they surface late); flying units seeded 3.6 cells above the
clock; buildings followed within 0.8 cells and lost after 2 s, fast units within 2.2 cells; seed taken only after the
0.8 s golden deploy silhouette (frames before it dropped as "deploy"); heroes: seed at the clock / cell (pillar of
light instead of / beside the clock); seed must be size-plausible (x0.5..2 of the class's median teacher box),
persist (>= 3 boxes in 1 s, spirits 2) and not be a confidently recognised other unit of the decks; tracks stop on
such a unit at any age; level-badge colour: a box whose badges are only of the other side is never taken, enemy
tracks stop after 0.6 s without a red badge and their badge-less tail is trimmed; enemy tracks ignore boxes in our
card-name banner region (x +-3, y -4..+1 cells of our play, -1.3..+0.7 s around its clock); an implausible-class teacher
box >= 80 % inside a track box is removed with the track (part of the same unit).
Output: <out>/_labels/<tag>.pkl (frames, tracks, plays) and <out>/_labels/labels_summary.json.
Usage: build_labels.py OUT_DIR
"""
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rs_common as R  # noqa: E402
from rs_common import L, NAMES, U2I, CLOCK, of  # noqa: E402

P = dict(teacher_conf=0.5, cand_conf=0.05, clock_conf=0.3, clock_win=(-0.5, 1.0), clock_cells=3.0,
         clock_dxy=(0.54, 0.71), unit_from_clock=(-0.04, -0.9), unit_from_cell=(0.5, -0.2),
         seed_cells_clock=1.2, seed_cells_cell=1.5, seed_win_clock=1.0, seed_win_cell=1.5, seed_win_slow=2.0,
         follow_cells=1.5, size_ratio=2.0, lost_s=0.6, tie_cells=0.2, dup_iou=0.3, max_age=20.0,
         pre_conf=0.2, pre_n=3, pre_gap=0.3, pre_window=10.0, other_conf=0.6, cell_seed_delay=0.5, on_clock=0.6, persist_n=3, persist_s=1.0, badge_conf=0.3, badge_gap=0.6, hero_seed_delay=0.7, deploy_s=0.8, banner_t=(-1.3, 0.7), hero_from_clock=(0.0, -0.4),
         supp_iou=0.4, supp_inside=0.8, ui_tr_x=440.0, ui_tr_y=100.0, nms_iou=0.6, follow_fast=2.2, follow_bld=0.8,
         lost_bld=2.0, fly_from_clock=(0.0, -3.6), fly_from_cell=(0.5, -2.9), vis_s=3.0, vis_spirit_s=1.0, gen_lost=0.6, ghost_s=3.0, ghost_cells=1.5)

SPELL_CLS = set(L.spell_unit_list) | {"the-log", "barbarian-barrel", "royal-delivery", "mirror", "zap-evolution"}
NON_UNIT = set(L.other_unit_list) | set(L.tower_unit_list) | set(L.background_item_list) | set(L.object_unit_list) \
  | SPELL_CLS | {"selected", "text", "emote", "elixir"}
IS_UNIT = np.array([n not in NON_UNIT for n in NAMES] + [False])
# single-unit troops / buildings (card names, base form).  Cards without a KataCR class are listed in NO_CLASS.
SINGLE = {"wizard", "miner", "balloon", "giant-skeleton", "mini-pekka", "cannon", "ice-golem", "dart-goblin", "pekka",
          "firecracker", "little-prince", "dark-prince", "musketeer", "bomb-tower", "witch", "tombstone", "ice-wizard",
          "knight", "lumberjack", "furnace", "bandit", "electro-wizard", "hog-rider", "ice-spirit", "electro-spirit",
          "heal-spirit", "battle-ram", "magic-archer", "monk", "mega-knight", "valkyrie", "x-bow", "inferno-tower",
          "princess", "elixir-golem", "tesla", "goblin-drill", "skeleton-barrel", "goblin-demolisher", "berserker",
          "ronin", "fisherman", "hunter", "prince", "royal-ghost", "night-witch", "mother-witch", "golden-knight",
          "skeleton-king", "archer-queen", "mighty-miner", "sparky", "giant", "royal-giant", "golem", "lava-hound",
          "electro-giant", "goblin-giant", "executioner", "bowler", "baby-dragon", "inferno-dragon", "electro-dragon",
          "mega-minion", "flying-machine", "zappy", "cannon-cart", "ram-rider", "goblin-cage", "goblin-hut",
          "barbarian-hut", "elixir-collector", "mortar", "phoenix", "skeleton-dragon", "battle-healer", "goblin-brawler",
          "bomber", "royal-hogs"} - {"royal-hogs"}
CARD_CLS = {"elixir-golem": "elixir-golem-big", "phoenix": "phoenix-big"}
SPIRITS = {"ice-spirit", "electro-spirit", "heal-spirit", "fire-spirit"}
SLOW_SEED = {"miner", "goblin-drill"}          # emerge after travelling underground
# card -> extra unit classes it can put on the arena (beyond of.card_of(cls) == card)
EXTRA = {"goblin-gang": {"goblin", "spear-goblin"}, "little-prince": {"royal-guardian"},
         "royal-delivery": {"royal-recruit"}, "battle-ram": {"barbarian"}, "barbarian-barrel": {"barbarian"},
         "giant-skeleton": {"bomb"}, "balloon": {"bomb"}, "bomb-tower": {"bomb"}, "miner": {"dirt"},
         "goblin-drill": {"dirt"}, "skeleton-army": {"skeleton"}, "tesla": {"tesla-evolution-shock"}}
for _u, _sp in of.SPAWNED_BY.items():
  for _s in _sp:
    EXTRA.setdefault(_s, set()).add(_u)


def card_class(card):
  n = CARD_CLS.get(card, card)
  return U2I.get(n)


def deck_classes(deck):
  """classes either deck can produce: own card classes (+ X-evolution only for evolution slots) + spawned units."""
  ok = set()
  for c in deck:
    base, kind = R.split_card(c)
    for i, n in enumerate(NAMES):
      if n.endswith("-evolution") and n not in ("tesla-evolution-shock",):
        if of.card_of(n) == base and kind == "evo":
          ok.add(i)
        continue
      if of.card_of(n) == base or n == CARD_CLS.get(base, base):
        ok.add(i)
    for n in EXTRA.get(base, ()):
      if n in U2I:
        if n == "skeleton" and kind == "evo" and base in ("witch", "tombstone", "graveyard"):
          ok.add(U2I["skeleton-evolution"])
        ok.add(U2I[n])
  return ok


UI_IDS = [U2I[n] for n in ("clock", "text", "elixir", "emote")]
BAR_IDS = [U2I["bar"], U2I["bar-level"]]
SIZE = {}       # class -> median (w, h) of confident teacher boxes over all games (filled in main)
FAST = {"hog-rider", "battle-ram", "bandit", "mega-knight", "lumberjack", "ram-rider", "royal-ghost", "ice-spirit",
        "electro-spirit", "heal-spirit", "prince", "dark-prince", "goblin-demolisher", "berserker", "skeleton-barrel",
        "balloon"}
# the clock of an underground deploy appears when the unit surfaces (measured: miner +1.6..2.0 s, drill +1.2..4 s)
CLOCK_WIN = {"miner": (-0.5, 2.5), "goblin-drill": (-0.5, 4.5)}
MOBILE_B = {"furnace"}       # redesigned: walks


def inside(a, b):
  """fraction of box a inside box b."""
  x0, y0 = max(a[0], b[0]), max(a[1], b[1])
  x1, y1 = min(a[2], b[2]), min(a[3], b[3])
  inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
  aa = (a[2] - a[0]) * (a[3] - a[1])
  return inter / aa if aa > 0 else 0.0


def unit_nms(rows, B):
  rows = sorted(rows, key=lambda r: -B[r, 5])
  keep = []
  for r in rows:
    if all(iou(B[r, 1:5], B[k, 1:5]) < P["nms_iou"] for k in keep):
      keep.append(r)
  return np.array(keep, int)


def iou(a, b):
  x0, y0 = max(a[0], b[0]), max(a[1], b[1])
  x1, y1 = min(a[2], b[2]), min(a[3], b[3])
  inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
  ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
  return inter / ua if ua > 0 else 0.0


def generic_tracks(T, cand_rows, B):
  """class-agnostic greedy frame-to-frame association of candidate unit boxes -> gid per row, per gid [(t, conf)]."""
  gid = {}
  hist = defaultdict(list)
  active = []   # [gid, last_t, box(4), w, h]
  nid = 0
  for s, rows in enumerate(cand_rows):
    t = T[s]
    active = [a for a in active if t - a[1] <= P["gen_lost"] + 1e-6]
    rows = sorted(rows, key=lambda r: -B[r, 5])
    pairs = []
    for r in rows:
      x0, y0, x1, y1 = B[r, 1:5]
      cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
      for ai, a in enumerate(active):
        ax, ay = (a[2][0] + a[2][2]) / 2, (a[2][1] + a[2][3]) / 2
        d = np.hypot(cx - ax, cy - ay)
        gap = max(1.0, (t - a[1]) / 0.2)
        if (iou(B[r, 1:5], a[2]) >= 0.3 or d <= min(0.25 * max(a[3], a[4]), 20.0) + 6.0 * gap) \
           and 0.5 <= w / a[3] <= 2 and 0.5 <= h / a[4] <= 2:
          pairs.append((d, r, ai))
    pairs.sort()
    used_r, used_a = set(), set()
    for d, r, ai in pairs:
      if r in used_r or ai in used_a:
        continue
      used_r.add(r); used_a.add(ai)
      a = active[ai]
      gid[r] = a[0]; a[1] = t; a[2] = B[r, 1:5].copy(); a[3] = B[r, 3] - B[r, 1]; a[4] = B[r, 4] - B[r, 2]
    for r in rows:
      if r in used_r:
        continue
      gid[r] = nid
      active.append([nid, t, B[r, 1:5].copy(), B[r, 3] - B[r, 1], B[r, 4] - B[r, 2]])
      nid += 1
    for r in rows:
      hist[gid[r]].append((t, float(B[r, 5]), float(B[r, 12]), float(B[r, 13])))
  return gid, hist


def build_game(f):
  G = R.load_game(f)
  T, B, st = G["T"], G["B"], G["bstep"]
  n = len(T)
  cls = B[:, 6].astype(int); conf = B[:, 5]; bel = B[:, 7].astype(int)
  cx, cy = B[:, 12].astype(float), B[:, 13].astype(float)
  cuts = np.searchsorted(st, np.arange(n + 1))
  rows_of = [np.arange(cuts[s], cuts[s + 1]) for s in range(n)]
  is_unit = IS_UNIT[np.clip(cls, 0, len(NAMES))]
  bcx, bcy = (B[:, 1] + B[:, 3]) / 2, (B[:, 2] + B[:, 4]) / 2
  corner = (B[:, 11] > 0) | ((bcx > P["ui_tr_x"]) & (bcy < P["ui_tr_y"]))   # top-corner UI (timer / x2 badge)
  cand = (conf >= P["cand_conf"]) & is_unit & ~corner
  # UI overlays (deploy clock, card-name text banner, elixir-cost drop, emote) of each frame
  ui = np.isin(cls, UI_IDS) & (B[:, 9] > 0) & (conf >= P["clock_conf"])
  uibox = [B[r[ui[r]], 1:5] for r in rows_of]
  # pre-NMS boxes, NMS among unit classes only; boxes lying on a UI overlay are not unit candidates
  cand_rows = [np.array([k for k in unit_nms(r[cand[r]], B)
                         if not any(inside(B[k, 1:5], q) >= P["on_clock"] for q in uibox[s])], int)
               for s, r in enumerate(rows_of)]
  # level badges / health bars (side colour) of each frame
  isbar = np.isin(cls, BAR_IDS) & (B[:, 9] > 0) & (conf >= P["badge_conf"])
  bars = [(bcx[r[isbar[r]]], bcy[r[isbar[r]]], bel[r[isbar[r]]]) for r in rows_of]

  def badge_sides(r):
    """sides of the level badges / bars sitting on top of box r (11-10 build_detector_realset geometry)."""
    x0, y0, x1, y1 = B[r, 1:5]
    h = y1 - y0
    bx, by, bb = bars[st[r]]
    m = (bx >= x0 - 5) & (bx <= x1 + 5) & (by >= y0 - 0.6 * h) & (by <= y0 + 0.35 * h)
    return set(bb[m].tolist())
  teacher = (B[:, 14] > 0) & (conf >= P["teacher_conf"]) & ~(is_unit & corner)
  gid, ghist = generic_tracks(T, cand_rows, B)
  decks = {0: G["team_deck"], 1: G["opp_deck"]}
  deck_kind = {side: {R.split_card(c)[0]: R.split_card(c)[1] for c in d} for side, d in decks.items()}
  allowed = deck_classes(decks[0] + decks[1])
  card_classes = {}

  def classes_of_card(card, side):
    """the card's own unit classes: its KataCR class, + X-evolution for an evolution slot."""
    k = (card, side)
    if k not in card_classes:
      i = card_class(card)
      out = set() if i is None else {i}
      if i is not None and deck_kind[side].get(card, "") == "evo" and NAMES[i] + "-evolution" in U2I:
        out.add(U2I[NAMES[i] + "-evolution"])
      card_classes[k] = out
    return card_classes[k]

  gtimes = {g: np.array([(t, x, y) for t, c, x, y in h if c >= P["pre_conf"]]).reshape(-1, 3) for g, h in ghist.items()}

  def preexisting(r, t_on, ghost_xy=None):
    """the box's generic track had >= pre_n confident boxes in [t_on - 10, t_on - 0.3].  For OUR plays (ghost_xy =
    deploy spot) boxes of the last ghost_s before the onset within ghost_cells of the spot are not counted: our own
    screen shows the dragged card / placement ghost there before the unit spawns."""
    g = gid.get(int(r))
    if g is None:
      return False
    a = gtimes[g]
    m = (a[:, 0] >= t_on - P["pre_window"]) & (a[:, 0] < t_on - P["pre_gap"])
    if ghost_xy is not None:
      m &= ~((a[:, 0] >= t_on - P["ghost_s"]) & (np.hypot(a[:, 1] - ghost_xy[0], a[:, 2] - ghost_xy[1]) <= P["ghost_cells"]))
    return int(m.sum()) >= P["pre_n"]

  # ---- plays
  plays = []
  for k, e in enumerate(G["events"]):
    t, side, card, x, y = e[0], int(e[1]), e[2], e[4], e[5]
    if card is None:
      continue
    base, _ = R.split_card(card)
    kind = deck_kind[side].get(base, "")
    plays.append({"k": k, "t": float(t), "side": side, "card": base, "kind": kind, "cell": (float(x), float(y)),
                  "spell": base in SPELLS_ALL, "single": base in SINGLE and base not in SPELLS_ALL,
                  "cls": card_class(base)})
  plays.sort(key=lambda p: (-p["side"], p["t"]))   # opponent first
  # our own screen shows a card-name banner ("Skeletons lvl.11") and an elixir-cost drop around our deploy point from
  # release to just after the clock; KataCR has no class for the banner.  Regions (cells): x +-3, y -4..+1 of our
  # play cell during [t + delta - 1.3, t + delta + 0.7].  Opponent tracks do not take boxes inside them.
  banner = defaultdict(list)
  for p in plays:
    if p["side"] != 0:
      continue
    ts = p["t"] + G["delta"]
    for s in range(int(np.searchsorted(T, ts + P["banner_t"][0])), n):
      if T[s] > ts + P["banner_t"][1]:
        break
      x, y = p["cell"]
      banner[s].append((x + 0.5 - 3, x + 0.5 + 3, y - 4, y + 1))

  def in_banner(r):
    return any(a <= cx[r] <= b and c <= cy[r] <= d for a, b, c, d in banner.get(int(st[r]), ()))

  claimed = {}            # row -> track id
  used_clock = []         # (t_on, x, y)
  tracks = []
  clk_rows = np.where((cls == CLOCK) & (B[:, 9] > 0) & (conf >= P["clock_conf"]))[0]
  for p in plays:
    p["track"] = None
    if not p["single"]:
      continue
    ts = p["t"] + G["delta"]
    x, y = p["cell"]
    dx, dy = P["clock_dxy"]
    bt = T[st[clk_rows]]
    cw = CLOCK_WIN.get(p["card"], P["clock_win"])
    fly = of.U.get(CARD_CLS.get(p["card"], p["card"]), ("", 0))[1] == 1
    m = (bt >= ts + cw[0]) & (bt <= ts + cw[1]) & \
        (np.hypot(cx[clk_rows] - dx - x, cy[clk_rows] - dy - y) <= P["clock_cells"])
    cr = clk_rows[m]
    cr = [r for r in cr if not any(abs(T[st[r]] - u[0]) <= 1.2 and np.hypot(cx[r] - u[1], cy[r] - u[2]) <= 2.0
                                   for u in used_clock)]
    src = "cell"
    if cr:
      t_on = min(T[st[r]] for r in cr)
      first = [r for r in cr if T[st[r]] <= t_on + 0.25]
      r0 = max(first, key=lambda r: conf[r])
      near = [r for r in cr if T[st[r]] <= t_on + 0.45 and np.hypot(cx[r] - cx[r0], cy[r] - cy[r0]) <= 2.0]
      ck = (float(np.mean(cx[near])), float(np.mean(cy[near])))
      used_clock.append((t_on, ck[0], ck[1]))
      ufc = P["fly_from_clock"] if fly else P["unit_from_clock"]
      exp = np.array([ck[0] + ufc[0], ck[1] + ufc[1]])
      src = "clock"
      seed_cells, win = P["seed_cells_clock"], P["seed_win_clock"]
    else:
      t_on = ts
      ck = None
      ufc = P["fly_from_cell"] if fly else P["unit_from_cell"]
      exp = np.array([x + ufc[0], y + ufc[1]])
      seed_cells, win = P["seed_cells_cell"], P["seed_win_cell"]
    if p["card"] in SLOW_SEED:
      win = max(win, P["seed_win_slow"])
    p.update(t_on=float(t_on), source=src, clock=ck)
    true_cls = classes_of_card(p["card"], p["side"])
    ghost = exp if p["side"] == 0 else None
    building = of.U.get(CARD_CLS.get(p["card"], p["card"]), ("",))[0] == "b" and p["card"] not in MOBILE_B
    follow_cells = P["follow_bld"] if building else (P["follow_fast"] if p["card"] in FAST else P["follow_cells"])
    lost_s = P["lost_bld"] if building else P["lost_s"]
    side_bel = 1 if p["side"] == 1 else 0
    need_badge = p["side"] == 1          # enemy units carry a red level badge (84 % of confident enemy boxes)
    ref_wh = SIZE.get(card_class(p["card"]))

    def size_ok(r):
      if ref_wh is None:
        return True
      w, h = B[r, 3] - B[r, 1], B[r, 4] - B[r, 2]
      return 0.6 <= w / ref_wh[0] <= 1.7 and 0.6 <= h / ref_wh[1] <= 1.7

    def size_plausible(r):   # hard seed filter: within x0.5..x2 of the class's median teacher size
      if ref_wh is None:
        return True
      w, h = B[r, 3] - B[r, 1], B[r, 4] - B[r, 2]
      return 0.5 <= w / ref_wh[0] <= 2.0 and 0.5 <= h / ref_wh[1] <= 2.0

    def other(r):   # a confidently recognised OTHER unit of either deck
      return conf[r] >= P["other_conf"] and int(cls[r]) in allowed and int(cls[r]) not in true_cls

    hero = p["kind"] == "hero"
    if hero:   # heroes spawn under a ~0.7 s light pillar; the unit appears on the clock, or at the cell (no clock)
      if src == "clock":
        exp = np.array([ck[0] + P["hero_from_clock"][0], ck[1] + P["hero_from_clock"][1]])
      seed_cells, win = P["seed_cells_cell"], max(win, P["hero_seed_delay"] + 1.3)
    # every unit materialises from a golden silhouette (heroes: a light pillar) during ~0.8 s after the clock
    # onset; those frames are not labelled (rule 5 drops them as "deploy"), the seed is taken after it
    t_lo = t_on + P["deploy_s"]
    win = max(win, P["deploy_s"] + 1.0)
    s_lo = int(np.searchsorted(T, t_lo - 1e-6)); s_hi = int(np.searchsorted(T, t_on + win + 1e-6))

    def follow(seed):
      rows, stop = [int(seed)], "end"
      last_t, last_xy = T[st[seed]], np.array([cx[seed], cy[seed]])
      last_badge = last_t
      s = st[seed] + 1
      while s < n:
        t = T[s]
        if t - t_on > P["max_age"]:
          stop = "max_age"; break
        if t - last_t > lost_s + 1e-6:
          stop = "lost"; break
        ref = rows[-3:]
        rw = np.median([B[r, 3] - B[r, 1] for r in ref]); rh = np.median([B[r, 4] - B[r, 2] for r in ref])
        c = []
        for r in cand_rows[s]:
          if side_bel == 1 and in_banner(r):
            continue
          d = float(np.hypot(cx[r] - last_xy[0], cy[r] - last_xy[1]))
          w, h = B[r, 3] - B[r, 1], B[r, 4] - B[r, 2]
          if d <= follow_cells and 1 / P["size_ratio"] <= w / rw <= P["size_ratio"] \
             and 1 / P["size_ratio"] <= h / rh <= P["size_ratio"]:
            c.append((d, int(r)))
        if not c:
          s += 1; continue
        c.sort()
        d0, r0 = c[0]
        rivals = [(d, r) for d, r in c[1:] if iou(B[r, 1:5], B[r0, 1:5]) < P["dup_iou"]]
        if rivals and rivals[0][0] - d0 < P["tie_cells"]:
          stop = "ambiguous"; break
        if r0 in claimed:
          stop = "other_track"; break
        if preexisting(r0, t_on, ghost):
          stop = "preexisting"; break
        if other(r0):
          stop = "other_unit"; break
        bs = badge_sides(r0)
        if bs and side_bel not in bs:
          stop = "badge_side"; break
        if side_bel in bs:
          last_badge = t
        elif need_badge and t - last_badge > P["badge_gap"] + 1e-6:
          stop = "no_badge"; break
        rows.append(r0)
        last_t, last_xy = t, np.array([cx[r0], cy[r0]])
        s += 1
      if need_badge:   # trailing boxes without an own-side badge are not trusted (drift after death)
        while len(rows) > 1 and side_bel not in badge_sides(rows[-1]):
          rows.pop()
      return rows, stop

    # seed: earliest frame first, true-class boxes first, then nearest; the seed must persist (>= persist_n boxes
    # within persist_s) -- a lone box on the floor / an icon / an effect is not a seed
    best = None
    for s in range(s_lo, min(s_hi, n)):
      c = [r for r in cand_rows[s] if r not in claimed and not (side_bel == 1 and in_banner(r)) and np.hypot(cx[r] - exp[0], cy[r] - exp[1]) <= seed_cells
           and not preexisting(r, t_on, ghost) and not other(r) and not (badge_sides(r) == {1 - side_bel}) and size_plausible(r)]
      c.sort(key=lambda r: (cls[r] not in true_cls, not size_ok(r), np.hypot(cx[r] - exp[0], cy[r] - exp[1])))
      for r in c:
        rows, stop = follow(r)
        t0 = T[st[r]]
        early = [q for q in rows if T[st[q]] <= t0 + P["persist_s"] + 1e-6]
        if len(early) >= (2 if p["card"] in SPIRITS else P["persist_n"]) and \
           (not need_badge or any(side_bel in badge_sides(q) for q in early)):
          best = (rows, stop)
          break
      if best:
        break
    if best is None:
      p["seed"] = "none"
      continue
    p["seed"] = src
    tid = len(tracks)
    tr = {"id": tid, "play": p["k"], "card": p["card"], "side": p["side"], "kind": p["kind"], "source": src,
          "t_play": p["t"], "t_on": float(t_on), "rows": best[0], "stop": best[1], "noclass": p["cls"] is None}
    for r in tr["rows"]:
      claimed[r] = tid
    tr["n"] = len(tr["rows"])
    tr["t_last"] = float(T[st[tr["rows"][-1]]])
    tracks.append(tr)
    p["track"] = tid
  # ---- per-frame labels
  frames = []
  track_rows_by_step = defaultdict(list)
  for tr in tracks:
    for r in tr["rows"]:
      track_rows_by_step[int(st[r])].append((r, tr))
  vis = defaultdict(list)        # step -> plays whose unit should be visible
  for p in plays:
    if not p["single"] or "t_on" not in p:
      continue
    v = P["vis_spirit_s"] if p["card"] in SPIRITS else P["vis_s"]
    for s in range(int(np.searchsorted(T, p["t_on"] - 1e-6)), n):
      if T[s] > p["t_on"] + v + 1e-6:
        break
      vis[s].append(p)
  # risk flag (not a drop): a building play whose track has no box in [onset + 3 s, onset + 20 s] -- the building
  # may still stand there unlabelled (e.g. hero tombstone, hidden tesla)
  risk = defaultdict(list)
  for p in plays:
    if not p["single"] or "t_on" not in p or of.U.get(CARD_CLS.get(p["card"], p["card"]), ("",))[0] != "b" \
       or p["card"] in MOBILE_B:
      continue
    for s in range(int(np.searchsorted(T, p["t_on"] + P["vis_s"])), n):
      if T[s] > p["t_on"] + P["max_age"]:
        break
      risk[s].append(p)
  for s in range(n):
    rows = rows_of[s]
    trs = track_rows_by_step.get(s, [])
    drops = []
    labels = []
    relab = []
    rel_boxes = []
    for r, tr in trs:
      if tr["noclass"]:
        drops.append(f"noclass:{tr['card']}")
        continue
      base_i = card_class(tr["card"])
      new = base_i
      if tr["kind"] == "evo":
        ev = U2I.get(NAMES[base_i] + "-evolution")
        if cls[r] == base_i or (ev is not None and cls[r] == ev):
          new = int(cls[r])
      new_bel = 1 if tr["side"] == 1 else 0
      labels.append({"cls": int(new), "xyxy": [float(v) for v in B[r, 1:5]], "bel": new_bel, "src": "track",
                     "tid": tr["id"], "orig_cls": int(cls[r]), "orig_conf": float(conf[r]), "orig_bel": int(bel[r]),
                     "changed": bool(new != cls[r] or new_bel != bel[r] or conf[r] < P["teacher_conf"])})
      rel_boxes.append(B[r, 1:5])
      relab.append(tr["id"])
    track_set = {r for r, _ in trs}
    n_supp = 0
    for r in rows[teacher[rows]]:
      if r in track_set:
        continue
      if is_unit[r] and any(iou(B[r, 1:5], q) >= P["supp_iou"] or
                            (int(cls[r]) not in allowed and inside(B[r, 1:5], q) >= P["supp_inside"]) for q in rel_boxes):
        n_supp += 1
        continue
      if is_unit[r] and int(cls[r]) not in allowed:
        drops.append(f"implausible:{NAMES[cls[r]]}")
      labels.append({"cls": int(cls[r]), "xyxy": [float(v) for v in B[r, 1:5]], "bel": int(bel[r]), "src": "teacher",
                     "orig_conf": float(conf[r])})
    present = {tr["play"] for _, tr in trs}
    for p in vis.get(s, []):
      if p.get("track") is None or tracks[p["track"]]["play"] not in present:
        drops.append(f"{'deploy' if T[s] < p['t_on'] + P['deploy_s'] - 1e-6 else 'nobox'}:{p['card']}")
    flags = sorted({f"untracked_building:{p['card']}" for p in risk.get(s, [])
                    if p.get("track") is None or tracks[p["track"]]["play"] not in present})
    frames.append({"step": s, "T": float(T[s]), "labels": labels, "drops": sorted(set(drops)), "tracks": sorted(set(relab)),
                   "risk": flags,
                   "n_supp": n_supp})
  return G, plays, tracks, frames


SPELLS_ALL = R.SPELLS


def main():
  out = Path(sys.argv[1]) / "_labels"
  out.mkdir(parents=True, exist_ok=True)
  summ = {"params": P, "games": {}}
  acc = defaultdict(list)
  for f in R.episode_files():
    Bf = R.load_game(f)["B"]
    m = (Bf[:, 14] > 0) & (Bf[:, 5] >= 0.7)
    for k in np.unique(Bf[m, 6].astype(int)):
      q = Bf[m & (Bf[:, 6] == k)]
      acc[int(k)].append(np.stack([q[:, 3] - q[:, 1], q[:, 4] - q[:, 2]], 1))
  for k, v in acc.items():
    v = np.concatenate(v, 0)
    if len(v) >= 20:
      SIZE[k] = tuple(np.median(v, 0).tolist())
  for f in R.episode_files():
    G, plays, tracks, frames = build_game(f)
    tag = G["tag"]
    with open(out / f"{tag}.pkl", "wb") as fh:
      pickle.dump({"tag": tag, "name": G["name"], "sar": G["sar"], "delta": G["delta"], "team_deck": G["team_deck"],
                   "opp_deck": G["opp_deck"], "plays": plays, "tracks": tracks, "frames": frames,
                   "pts_of_step": G["pts_of_step"].tolist(), "frame_of_step": G["frame_of_step"].tolist()}, fh)
    dr = Counter()
    for fr in frames:
      for d in fr["drops"]:
        dr[d.split(":")[0]] += 1
    sg = [p for p in plays if p["single"]]
    g = {"frames": len(frames), "kept": sum(not fr["drops"] for fr in frames), "drop_rule_frames": dict(dr),
         "single_plays": len(sg), "seed": dict(Counter(p.get("seed", "none") for p in sg)),
         "tracks": len(tracks), "track_boxes": sum(t["n"] for t in tracks),
         "stops": dict(Counter(t["stop"] for t in tracks))}
    summ["games"][tag] = g
    print(tag, json.dumps(g), flush=True)
  (out / "labels_summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
  main()
