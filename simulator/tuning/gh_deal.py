"""The ghost seat's deal (gh_, 2026-12-07): pass the ghost deck to crforge in an order that crforge's shuffle turns into
the reconstructed deal order (gh_core.reconstruct_order), so the ghost's recorded plays are in hand when due.

crforge (https://github.com/voonhous/crforge, Apache-2.0) deals each deck in a seeded battle order, read from
core/src/main/java/org/crforge/core/battle/match/{DeckShuffle,LadderMatch}.java and
core/.../battle/unit/Standard1v1Battle.java, env/src/main/java/org/crforge/env/LadderEnv.java (server copies of
2026-12-07):
  LadderEnv.reset:   world.seed(seed); addPlayerData(1) twice (one draw of the battle source each);
                     startLadderMatch(deck0, deck1, playerWord0 = 0, playerWord1 = 0, ...)
  LadderMatch(...):  for side 0, 1: draw = world.getRandom().next(0x0fffffff);
                     hand.deal(DeckShuffle.order(deck, draw + playerWord[side]))
So side s's seed is the (3 + s)-th draw of BattleRandom(seed), whatever the decks are, and DeckShuffle.order returns the
deck INDICES in dealt order (first 4 = opening hand, then the queue).  For a deck with no forceToStartingHand /
omitFromStartingHand card that order depends only on the deck size and the seed, so a deck passed as X is dealt as
X[order[0]], X[order[1]], ...; putting want[k] at X[order[k]] deals ``want``.  A card with a starting-hand rule
(the Elixir Collector is omitFromStartingHand) makes the order depend on where it sits, so ``arrange`` tries each place
for it; and since the shuffle never deals such a card in the opening hand, ``ghost_plan`` walks the other deal orders
that fit the ghost's plays (gh_core.reconstruct_orders) until one can be dealt.

No port: the oracle calls crforge's own public classes (BattleRandom, DeckShuffle, BattleRecords.matchCard) through the
JVM the VectorBattle already started, so it always agrees with the jar in use.  The harness still checks every game's
opening hand and next card on both seats (deal_match / deal0_match)."""
from __future__ import annotations

import itertools
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

SHUFFLE_BOUND = 0x0FFFFFFF     # LadderMatch.SHUFFLE_BOUND
PLAYER_DATA_DRAWS = 2          # LadderEnv.reset: standard.addPlayerData(1) twice, before the decks are dealt
PLAYER_WORDS = (0, 0)          # LadderEnv.reset: startLadderMatch(deck0, deck1, 0, 0, ...)
MAX_ORDERS = 5000              # fitting deal orders tried per game before giving up (only decks with a ruled card)


def arrange(order_fn: Callable[[Sequence[str]], List[int]], ruled: Callable[[str], bool], want: Sequence[str],
            flags: Sequence[int]) -> Optional[Tuple[list, list]]:
  """The deck (and its slot flags, moved with their cards) to pass so that the shuffle deals ``want`` in that order,
  or None if no input order does.  order_fn(deck) -> deck indices in dealt order for this game's seed and side;
  ruled(card) -> True for a card with a starting-hand rule (its position in the input deck changes the order).
  DeckShuffle.order reads only each card's two starting-hand flags, so the order is found with probe decks: the ruled
  cards placed at every combination of indices and a non-ruled filler elsewhere."""
  want = list(want)
  n = len(want)
  rk = [k for k in range(n) if ruled(want[k])]
  filler = next((c for c in want if not ruled(c)), None)
  for idxs in itertools.permutations(range(n), len(rk)):
    probe = [filler] * n
    for j, k in enumerate(rk):
      probe[idxs[j]] = want[k]
    o = order_fn(probe)
    if sorted(o) != list(range(n)) or any(o.index(idxs[j]) != k for j, k in enumerate(rk)):
      continue
    deck, fl = [None] * n, [0] * n
    for k, i in enumerate(o):
      deck[i], fl[i] = want[k], flags[k]
    if [deck[i] for i in order_fn(deck)] == want:
      return deck, fl
  return None


def plan(arrange_fn: Callable[[List[str], List[int]], Optional[Tuple[list, list]]], orders: Iterable[List[str]],
         flag_of: Dict[str, int], max_orders: int = MAX_ORDERS) -> Optional[Tuple[list, list, list, int]]:
  """The first fitting deal order (kebab names, from ``orders``) that the shuffle can produce for this game:
  (deck to pass, its flags, the order it deals, index of that order in ``orders``) or None.
  arrange_fn(want, flags) works on the same names as ``orders``."""
  for t, want in enumerate(orders):
    if t >= max_orders:
      break
    r = arrange_fn(list(want), [flag_of[c] for c in want])
    if r is not None:
      return r[0], r[1], list(want), t
  return None


def ghost_plan(oracle, seed: int, entry: dict, to_cf: Dict[str, str], flag_code: Callable[[int], int],
               max_orders: int = MAX_ORDERS) -> Optional[Tuple[list, list, list, int]]:
  """Seat 1's deal for one game: (crforge deck to pass, its slot flags, the kebab order it deals, index of that order
  among the fitting orders: 0 = the pool's reconstructed order) or None.  oracle: DealOracle (or a stand-in with
  .arrange(seed, side, deck, flags)); flag_code maps a pool flag (0 / 1 evo / 2 hero) to the env's slot flag."""
  import gh_core as gc
  base = list(entry["ghost_deck"])
  flag_of = dict(zip(base, entry["ghost_flags"]))
  orders = itertools.chain([base], (o for o in gc.reconstruct_orders(base, [p[1] for p in entry["plays"]])
                                    if o != base))

  def fn(want, fl):
    r = oracle.arrange(seed, 1, [to_cf[c] for c in want], [flag_code(f) for f in fl])
    return r
  return plan(fn, orders, flag_of, max_orders)


class DealOracle:
  """crforge's deal order for a (seed, side, deck), computed with crforge's own classes.

  tables: the GameTables Java object of the VectorBattle (VectorBattle._tables); the JVM must be running."""

  def __init__(self, tables):
    import jpype
    J = jpype.JClass
    self._Random = J("org.crforge.core.battle.BattleRandom")
    self._Shuffle = J("org.crforge.core.battle.match.DeckShuffle")
    self._ArrayList = J("java.util.ArrayList")
    self._records = J("org.crforge.core.battle.data.BattleRecords")(tables)
    self._flag_cache = {}

  def shuffle_seed(self, seed: int, side: int) -> int:
    """The seed of side's DeckShuffle (LadderMatch.shuffleDraw(side) + the player's word)."""
    r = self._Random(int(seed))
    for _ in range(PLAYER_DATA_DRAWS):
      r.next(1)
    d = [int(r.next(SHUFFLE_BOUND)) for _ in range(2)]
    return d[side] + PLAYER_WORDS[side]

  def start_flags(self, name: str) -> Tuple[bool, bool]:
    """(forceToStartingHand, omitFromStartingHand) of a card, by crforge name."""
    if name not in self._flag_cache:
      c = self._records.matchCard(name)
      self._flag_cache[name] = (bool(c.forceToStartingHand()), bool(c.omitFromStartingHand()))
    return self._flag_cache[name]

  def ruled(self, name: str) -> bool:
    return any(self.start_flags(name))

  def order(self, seed: int, side: int, deck: Sequence[str]) -> List[int]:
    """Deck indices in the order crforge deals ``deck`` (crforge names) to ``side`` for battle seed ``seed``."""
    cards = self._ArrayList()
    for n in deck:
      cards.add(self._records.matchCard(n))
    return [int(i) for i in self._Shuffle.order(cards, self.shuffle_seed(seed, side))]

  def dealt(self, seed: int, side: int, deck: Sequence[str]) -> List[str]:
    """The cards of ``deck`` in the order crforge deals them (first 4 = opening hand, then next card, queue)."""
    return [deck[i] for i in self.order(seed, side, deck)]

  def arrange(self, seed: int, side: int, want: Sequence[str], flags: Sequence[int]) -> Optional[Tuple[list, list]]:
    """The deck (crforge names) and flags to pass so that crforge deals ``want``; None if the shuffle cannot."""
    sd = self.shuffle_seed(seed, side)
    cache = {}

    def order_fn(deck):
      key = tuple(self.ruled(c) and c for c in deck)       # the order reads only the starting-hand flags
      if key not in cache:
        cards = self._ArrayList()
        for c in deck:
          cards.add(self._records.matchCard(c))
        cache[key] = [int(i) for i in self._Shuffle.order(cards, sd)]
      return cache[key]
    return arrange(order_fn, self.ruled, want, flags)


def check(pool: str, n: int, seed0: int, reps: int = 2) -> None:
  """Server check: for the first n pool entries x reps, reset crforge with the arranged ghost deck and compare both
  seats' opening hands and next cards with the oracle (seat 1: the reconstructed order; seat 0: our deck as passed).
  Also lists ghost cards with a starting-hand rule."""
  import json
  import numpy as np
  import cardnames as cn
  import harness
  import simcore as sc
  from crforge_env import VectorBattle
  entries = [json.loads(l) for l in open(pool)][:n]
  v = VectorBattle(1, 1, install=str(harness.INSTALL), tables=str(harness.TABLES))
  s, voc = v.schema, list(v.vocabulary)
  EVO, HERO = int(s.slot_evolution), int(s.slot_hero)
  HAND = np.ravel(s.header["hand_card"]).astype(int)
  NXT = int(np.ravel(s.header["next_card"])[0])
  orc = DealOracle(v._tables)
  ruled = sorted({c for e in entries for c in e["ghost_deck"] if any(orc.start_flags(cn.KEBAB2CF[c]))} |
                 {c for c in sc.HOG26_CF if any(orc.start_flags(c))})
  print("cards with a starting-hand rule:", ruled)
  ok1 = ok0 = tot = moved = 0
  for g in range(len(entries) * reps):
    e, seed = entries[g // reps], seed0 + g
    pl = ghost_plan(orc, seed, e, cn.KEBAB2CF, lambda f: EVO if f == 1 else HERO if f == 2 else 0)
    if pl is None:
      print("no plan", e["id"], seed); continue
    d1, f1, wk, t = pl
    want = [cn.KEBAB2CF[c] for c in wk]
    moved += t > 0
    v.reset([seed], [list(sc.HOG26_CF)], [d1], slots1=[f1], slots0=[[0] * 8])
    o = v.observations[0]
    h = lambda q: [sc.card_k(voc[int(c)]) for c in o[q][HAND]]
    nx = lambda q: sc.card_k(voc[int(o[q][NXT])])
    w1 = [sc.card_k(c) for c in want]
    w0 = [sc.card_k(c) for c in orc.dealt(seed, 0, list(sc.HOG26_CF))]
    a1 = set(h(1)) == set(w1[:4]) and nx(1) == w1[4]
    a0 = set(h(0)) == set(w0[:4]) and nx(0) == w0[4]
    ok1 += a1; ok0 += a0; tot += 1
    if not (a1 and a0):
      print("MISMATCH", e["id"], seed, h(1), nx(1), w1[:5], h(0), nx(0), w0[:5])
  v.close()
  print(f"seat1 deal_match {ok1}/{tot}  seat0 {ok0}/{tot}  other fitting order used {moved}/{tot}")
  print("CHECK_DONE")


if __name__ == "__main__":
  import argparse
  import sys
  from pathlib import Path
  sys.path.insert(0, str(Path(__file__).resolve().parent))
  p = argparse.ArgumentParser()
  p.add_argument("--pool", default=str(Path(__file__).resolve().parent / "out" / "gh" / "pool_hog26.jsonl"))
  p.add_argument("--n", type=int, default=75)
  p.add_argument("--reps", type=int, default=2)
  p.add_argument("--seed0", type=int, default=440100)
  a = p.parse_args()
  check(a.pool, a.n, a.seed0, a.reps)
