"""Ghost-opponent evaluation, pure pieces (numpy only; no crforge, torch or pyarrow).  Unit-tested on the Mac
(tests/test_gh_core.py).

A "ghost" is the opponent side of a real FirstLight replay, replayed open-loop in crforge: each recorded play is
submitted at its recorded tick and cell, whatever our bot does.  Our seat plays the replay's other side with our deck.

Pieces here:
- FirstLight payload -> our battle dict (event_policy/data.py format), so the frame comes from data.side_view, the
  same convention as every model's training data (our side at high y).
- Hold-out rule: crc32(battle key) & 0x7FFFFFFF, % 50 == 0 = the FirstLight validation side (train_big.py rule).
- Deal reconstruction: an initial deck order (4 in hand, 4 queued) under which every recorded play of the ghost is in
  hand when it is made (Clash cycle: the played card goes to the back of the queue, the queue head enters the hand).
- GhostScript: the per-game play queue.  A play becomes due at its recorded tick; if it cannot be made (card not in
  hand, too little elixir, cell closed, engine refusal) it waits and is retried every step until ``slack_ticks``
  after its recorded tick, then it is dropped.  Plays are tried oldest first, one command per step.
- Crowns from tower HP (so a game cut before crforge ends is scored the same way as one crforge finished).
"""
from __future__ import annotations

import itertools
import json
import zlib
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

GRID_W, GRID_H = 18, 32
TOWER_CARDS = {"tower-princess", "cannoneer", "dagger-duchess", "royal-chef"}
HOLDOUT_MOD = 50
SLACK_TICKS = 40                 # 2 s: how long a due ghost play may wait before it is dropped
AFTER_SCRIPT_TICKS = 40          # a crown counts as "after the script" if taken > 2 s after the ghost's last scheduled play
END_KEYS = ("end_tick", "end_ticks", "duration_ticks", "battle_ticks", "duration_20hz", "ticks",
            "duration_s", "duration_seconds", "duration", "battle_duration", "length_s")


# ------------------------------------------------------------------------------------------------------- names
def split_card(card: str) -> Tuple[str, int]:
  """'musketeer-ev1' -> ('musketeer', 1); '-hero' -> 2; plain -> 0 (as event_policy/data.split_card)."""
  for suf, v in (("-ev1", 1), ("-ev2", 1), ("-hero", 2)):
    if card.endswith(suf):
      return card[: -len(suf)], v
  return card, 0


def base(card: str) -> str:
  return split_card(card)[0]


def holdout_hash(key: str) -> int:
  return zlib.crc32(key.encode()) & 0x7FFFFFFF


def in_holdout(key: str, mod: int = HOLDOUT_MOD) -> bool:
  return holdout_hash(key) % mod == 0


# ------------------------------------------------------------------------------------------------------- corpus
def _deck_keys(side: dict) -> Optional[List[str]]:
  pls = side.get("players") or []
  if len(pls) != 1:
    return None
  deck = pls[0].get("deck") or []
  out = []
  for c in deck:
    k = c.get("card_key") if isinstance(c, dict) else c
    if not k:
      return None
    out.append(str(k))
  return out


def _end_tick(battle: dict) -> Tuple[Optional[int], Optional[str]]:
  """The replay's own end tick if the payload carries one (key names are guesses; gh_pool.py --inspect shows them)."""
  for k in END_KEYS:
    v = battle.get(k)
    if isinstance(v, (int, float)) and v > 0:
      tick = int(round(v * 20)) if (k.endswith("_s") or k.endswith("seconds") or v < 1000) and "tick" not in k else int(v)
      return tick, k
  return None, None


def payload_to_battle(tag: str, payload: dict) -> Tuple[Optional[dict], str]:
  """One FirstLight replay payload (payload_json) -> (battle dict in event_policy/data.py format, "ok") or
  (None, reason).  Events keep abilities (is_ability) so a side's ability use can be counted."""
  b = payload.get("battle") or {}
  team, opp = b.get("team") or {}, b.get("opponent") or {}
  dt, do = _deck_keys(team), _deck_keys(opp)
  if dt is None or do is None:
    return None, "not_1v1_or_no_deck"
  evs = []
  for e in payload.get("events") or []:
    side = e.get("side")
    if side not in ("team", "opponent"):
      continue
    sf = e.get("source_fields") or {}
    t = sf.get("data_t", e.get("tick"))
    if t is None:
      continue
    is_ab = e.get("kind") != "play_card"
    x, y = sf.get("data_x"), sf.get("data_y")
    evs.append({"side": side, "card": e.get("card_key") or "", "t_tick": int(t), "is_ability": bool(is_ab),
                "x": None if (is_ab or x is None) else int(x), "y": None if (is_ab or y is None) else int(y),
                "i": int(e.get("source_index") or 0)})
  evs.sort(key=lambda e: (e["t_tick"], e["i"]))
  if not any(not e["is_ability"] for e in evs):
    return None, "no_plays"
  end, end_src = _end_tick(b)
  if end is None:   # real corpus key (seen with gh_pool.py --inspect on 2026-12-07): payload.replay.duration.timeline_seconds
    dur = ((payload.get("replay") or {}).get("duration") or {}).get("timeline_seconds")
    if isinstance(dur, (int, float)) and dur > 0:
      end, end_src = int(round(dur * 20)), "replay.duration.timeline_seconds"
  out = {"battle_tag": tag, "team_deck": dt, "opp_deck": do, "events": evs,
         "team_crowns": team.get("crowns"), "opp_crowns": opp.get("crowns"), "result": b.get("result"),
         "battle_type": b.get("battle_type"), "game_mode": b.get("game_mode"),
         "end_tick": end, "end_src": end_src}
  return out, "ok"


# ------------------------------------------------------------------------------------------------------- deal
class Cycle:
  """Clash card cycle: 4 cards in hand (a set), 4 queued; a played card goes to the back of the queue."""

  def __init__(self, order: Sequence[str]):
    assert len(order) == 8
    self.hand = list(order[:4])
    self.queue = list(order[4:])

  @property
  def next(self) -> str:
    return self.queue[0]

  def can(self, card: str) -> bool:
    return card in self.hand

  def play(self, card: str) -> bool:
    if card not in self.hand:
      return False
    self.hand[self.hand.index(card)] = self.queue.pop(0)
    self.queue.append(card)
    return True


def reconstruct_orders(deck: Sequence[str], plays: Sequence[str]) -> Iterator[List[str]]:
  """Every deck order (first 4 = starting hand, then the queue front to back) under which every play is in hand when
  made, in a fixed order: starting hands in itertools.combinations order of ``deck``, queues in permutation order.
  Nothing when no order fits (a play not in the deck, a missed play in the record, mirror, ...).  Cards are base names."""
  deck = list(deck)
  if len(deck) != 8 or len(set(deck)) != 8 or any(p not in deck for p in plays):
    return
  for hand in itertools.combinations(deck, 4):
    rest = [c for c in deck if c not in hand]
    for q in itertools.permutations(rest):
      cyc = Cycle(list(hand) + list(q))
      if all(cyc.play(p) for p in plays):
        yield list(hand) + list(q)


def reconstruct_order(deck: Sequence[str], plays: Sequence[str]) -> Optional[List[str]]:
  """The first of reconstruct_orders, or None if no order fits."""
  return next(reconstruct_orders(deck, plays), None)


# ------------------------------------------------------------------------------------------------------- frames
def cell_to_opp_tile(x: int, y: int) -> Tuple[int, int]:
  """A cell in OUR (seat 0) frame -> seat 1's own action tile (col1, row1); inverse of simcore.opp_tile_to_cell."""
  return int(GRID_W - 1 - x), int(y)


# ------------------------------------------------------------------------------------------------------- entries
def make_entries(battle: dict, our_cards: Iterable[str], side_view, supported: Optional[set] = None,
                 hero_policy: str = "skip_if_used", stats: Optional[dict] = None) -> List[dict]:
  """Ghost entries of one battle: for each side whose base deck equals ``our_cards`` (base names), the OTHER side is
  the ghost.  side_view = event_policy/data.side_view (passed in to keep this module free of the vendored import).
  hero_policy: "skip_if_used" drops a ghost side that used any ability (no position in the corpus);
  "skip_deck" also drops a ghost deck with any -hero card.  supported: allowed base cards for the ghost (None = all)."""
  stats = stats if stats is not None else {}
  inc = lambda k: stats.__setitem__(k, stats.get(k, 0) + 1)
  want = sorted(set(our_cards))
  out = []
  for our_side, ghost_side in (("team", "opponent"), ("opponent", "team")):
    our_deck = battle["team_deck"] if our_side == "team" else battle["opp_deck"]
    ghost_deck = battle["opp_deck"] if our_side == "team" else battle["team_deck"]
    our_d = [c for c in our_deck if base(c) not in TOWER_CARDS]
    if sorted({base(c) for c in our_d}) != want or len(our_d) != 8:
      continue
    inc("sides_with_our_deck")
    g_full = [c for c in ghost_deck if base(c) not in TOWER_CARDS]
    g_base = [base(c) for c in g_full]
    if len(g_full) != 8 or len(set(g_base)) != 8:
      inc("skip_ghost_deck_not_8"); continue
    if "mirror" in g_base:
      inc("skip_mirror"); continue
    if supported is not None and any(c not in supported for c in g_base):
      inc("skip_unsupported_card"); continue
    n_abl = sum(1 for e in battle["events"] if e["side"] == ghost_side and e["is_ability"])
    if hero_policy == "skip_deck" and any(split_card(c)[1] == 2 for c in g_full):
      inc("skip_hero_deck"); continue
    if n_abl:
      inc("skip_ability_used"); continue
    v = side_view(battle, our_side)
    if v is None:
      inc("skip_side_view"); continue
    g_plays = [(int(round(t * 20)), c, x, y) for (t, who, c, var, x, y) in v["events"] if who == 1]
    if not g_plays:
      inc("skip_no_ghost_plays"); continue
    order = reconstruct_order(g_base, [p[1] for p in g_plays])
    if order is None:
      inc("skip_no_deal_order"); continue
    flags = {base(c): split_card(c)[1] for c in g_full}
    ghost_cr = battle["opp_crowns"] if ghost_side == "opponent" else battle["team_crowns"]
    our_cr = battle["team_crowns"] if our_side == "team" else battle["opp_crowns"]
    last_any = max(e["t_tick"] for e in battle["events"])
    out.append({
      "id": f"{battle['battle_tag']}:{our_side}", "tag": battle["battle_tag"], "our_side": our_side,
      "ghost_deck": order, "ghost_flags": [flags[c] for c in order],
      "plays": [[t, c, int(x), int(y)] for (t, c, x, y) in g_plays],     # cells in OUR frame (enemy king y = 0)
      "our_plays_n": sum(1 for e in v["events"] if e[1] == 0),
      "end_tick": battle.get("end_tick"), "end_src": battle.get("end_src"), "last_event_tick": int(last_any),
      "pro_crowns": [our_cr, ghost_cr], "result": battle.get("result"), "battle_type": battle.get("battle_type"),
    })
    inc("entries")
  return out


def own_half_share(entry: dict, spells: set) -> Tuple[int, int]:
  """Frame check: the ghost's non-spell plays should land on ITS half, i.e. y <= 15 in our frame."""
  ys = [p[3] for p in entry["plays"] if p[1] not in spells]
  return sum(1 for y in ys if y <= 15), len(ys)


def cut_tick(entry: dict, mode: str = "replay_end", pad_ticks: int = 60, max_tick: int = 7200) -> Tuple[int, str]:
  """Tick at which the game is scored.  replay_end: the replay's own end tick when known, else the last recorded event
  + pad; last_play: the ghost's last play + pad; none: crforge's own end (max_tick)."""
  if mode == "none":
    return max_tick, "none"
  if mode == "replay_end" and entry.get("end_tick"):
    return min(int(entry["end_tick"]), max_tick), "replay:" + str(entry.get("end_src"))
  if mode == "replay_end":
    return min(int(entry["last_event_tick"]) + pad_ticks, max_tick), "last_event+pad"
  return min(int(entry["plays"][-1][0]) + pad_ticks, max_tick), "last_ghost_play+pad"


# ------------------------------------------------------------------------------------------------------- script
class GhostScript:
  """The ghost's play queue for one game.  plays: [[tick, card, x, y], ...] in OUR cell frame, sorted by tick."""

  def __init__(self, plays: Sequence[Sequence], cut: int, slack: int = SLACK_TICKS):
    self.plays = [list(p) for p in plays if int(p[0]) < cut]
    self.slack = slack
    self.k = 0                                  # next play not yet due
    self.pending: List[int] = []                # indices due and not yet delivered / dropped
    self.status = ["future"] * len(self.plays)  # future | pending | delivered | dropped
    self.delay = [None] * len(self.plays)       # ticks from the recorded tick to delivery
    self.snapped = [False] * len(self.plays)
    self.tries = [0] * len(self.plays)
    self.why: List[Optional[str]] = [None] * len(self.plays)
    self.drop_reasons: Dict[str, int] = {}
    self.in_flight: Optional[int] = None        # play index submitted this step, awaiting the engine's answer

  @property
  def script_end(self) -> Optional[int]:
    return int(self.plays[-1][0]) if self.plays else None

  def advance(self, tick: int) -> None:
    """Make plays with recorded tick <= tick due; drop due plays older than tick - slack."""
    while self.k < len(self.plays) and int(self.plays[self.k][0]) <= tick:
      self.pending.append(self.k); self.status[self.k] = "pending"; self.k += 1
    keep = []
    for j in self.pending:
      if tick - int(self.plays[j][0]) > self.slack and j != self.in_flight:
        self.status[j] = "dropped"
        r = self.why[j] or "timeout"
        self.drop_reasons[r] = self.drop_reasons.get(r, 0) + 1
      else:
        keep.append(j)
    self.pending = keep

  def choose(self, hand: Sequence[Optional[str]], cell_ok, slot_open=None,
             snap_radius: int = 1) -> Optional[Tuple[int, int, int, int, bool]]:
    """The oldest pending play that can be made now -> (play index, hand slot, cell x, cell y, snapped) or None.
    hand: card names per slot (None = empty / pending); cell_ok(slot, x, y) -> bool (our frame); slot_open(slot) ->
    bool (False = the engine's mask closes the whole slot: too little elixir or the card not ready).  A closed cell is
    snapped to the nearest open cell within ``snap_radius`` tiles in the same lane (0 = never snap).
    Records why blocked plays wait (not_in_hand / slot_closed / cell_closed)."""
    for j in self.pending:
      card, x, y = self.plays[j][1], int(self.plays[j][2]), int(self.plays[j][3])
      if card not in hand:
        self.why[j] = "not_in_hand"; continue
      q = list(hand).index(card)
      if slot_open is not None and not slot_open(q):
        self.why[j] = "slot_closed"; continue
      if cell_ok(q, x, y):
        return j, q, x, y, False
      best = None
      for dx in range(-snap_radius, snap_radius + 1):
        for dy in range(-snap_radius, snap_radius + 1):
          nx, ny = x + dx, y + dy
          if (dx or dy) and 0 <= nx < GRID_W and 0 <= ny < GRID_H and (nx < GRID_W // 2) == (x < GRID_W // 2) \
              and cell_ok(q, nx, ny):
            d = dx * dx + dy * dy
            if best is None or d < best[0]:
              best = (d, nx, ny)
      if best is not None:
        return j, q, best[1], best[2], True
      self.why[j] = "cell_closed"
    return None

  def submitted(self, j: int, snapped: bool) -> None:
    self.in_flight = j
    self.tries[j] += 1
    self.snapped[j] = snapped

  def answer(self, tick: int, accepted: bool) -> None:
    """The engine's answer for the play submitted this step; tick = the tick it was submitted at."""
    j, self.in_flight = self.in_flight, None
    if j is None:
      return
    if accepted:
      self.status[j] = "delivered"
      self.delay[j] = int(tick - int(self.plays[j][0]))
      self.pending.remove(j)
    else:
      self.why[j] = "refused"

  def finish(self) -> dict:
    """Plays still pending or never due at the end count as undelivered."""
    n = len(self.plays)
    dl = [d for d in self.delay if d is not None]
    st = {s: self.status.count(s) for s in ("delivered", "dropped", "pending", "future")}
    return {"n_sched": n, "n_delivered": st["delivered"], "n_dropped": st["dropped"],
            "n_undelivered": st["pending"] + st["future"],
            "rate": round(st["delivered"] / n, 4) if n else None, "drop_reasons": dict(self.drop_reasons),
            "n_snapped": int(sum(1 for j in range(n) if self.snapped[j] and self.status[j] == "delivered")),
            "delay_med": float(np.median(dl)) if dl else None, "delay_max": int(max(dl)) if dl else None,
            "script_end_tick": self.script_end}


# ------------------------------------------------------------------------------------------------------- scoring
def crowns_from_towers(own_l, own_r, own_k, en_l, en_r, en_k) -> Tuple[int, int]:
  """(crowns for us, crowns against us) from the six tower HPs (a king down = 3)."""
  cf = 3 if en_k <= 0 else int(en_l <= 0) + int(en_r <= 0)
  ca = 3 if own_k <= 0 else int(own_l <= 0) + int(own_r <= 0)
  return cf, ca


def winner_of(cf: int, ca: int, done_winner: Optional[int] = None) -> int:
  """0 = us, 1 = ghost, 2 = draw.  A crforge result is used when the game ended inside crforge."""
  if done_winner is not None:
    return int(done_winner)
  return 0 if cf > ca else 1 if ca > cf else 2


def crowns_after_script(crown_ticks: Sequence[int], script_end: Optional[int], margin: int = AFTER_SCRIPT_TICKS) -> int:
  if script_end is None:
    return len(crown_ticks)
  return sum(1 for t in crown_ticks if t > script_end + margin)


# ------------------------------------------------------------------------------------------------------- bootstrap
def cluster_boot_paired(a: Dict[Tuple[str, int], float], b: Dict[Tuple[str, int], float], n_boot: int = 2000,
                        seed: int = 0) -> dict:
  """Paired difference mean(b - a) over keys (ghost id, rep) present in both; 95 % interval by resampling ghosts
  (each ghost's reps averaged first)."""
  keys = sorted(set(a) & set(b))
  if not keys:
    return {"n": 0, "n_ghosts": 0, "diff": None, "ci95": [None, None]}
  by_g: Dict[str, List[float]] = {}
  for k in keys:
    by_g.setdefault(k[0], []).append(float(b[k]) - float(a[k]))
  g = sorted(by_g)
  m = np.array([np.mean(by_g[x]) for x in g])
  w = np.array([len(by_g[x]) for x in g], float)
  point = float((m * w).sum() / w.sum())
  rng = np.random.default_rng(seed)
  bs = np.empty(n_boot)
  for i in range(n_boot):
    k = rng.integers(0, len(g), len(g))
    bs[i] = (m[k] * w[k]).sum() / w[k].sum()
  lo, hi = np.percentile(bs, [2.5, 97.5])
  r = lambda z: round(float(z), 3)
  return {"n": len(keys), "n_ghosts": len(g), "diff": r(point), "ci95": [r(lo), r(hi)]}


def dumps_entry(e: dict) -> str:
  return json.dumps(e, separators=(",", ":"))
