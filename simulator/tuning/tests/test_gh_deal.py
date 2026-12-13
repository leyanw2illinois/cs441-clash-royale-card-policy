"""gh_deal (2026-12-07): passing the ghost deck pre-arranged so that a seeded shuffle deals the wanted order.  Mac, no
Java: a stand-in shuffle with the structure of crforge's DeckShuffle.order (forced cards first, held cards back until four
are drawn, seeded draws) replaces the real one; the server check is ``python gh_deal.py`` (crforge's own classes)."""
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_gh_harness_fake as TF   # noqa: E402  (sets sys.path, fakes crforge_env)
import gh_core as gc                # noqa: E402
import gh_deal as gd                # noqa: E402
import gh_harness as GH             # noqa: E402
import simcore as sc                # noqa: E402

RULES = {"elixir-collector": (False, True), "Elixir Collector": (False, True)}   # (force, omit)


def fake_order(flags, seed):
  """Deck indices in dealt order: the walk of DeckShuffle.order with random.Random(seed) as the generator."""
  rng = random.Random(seed)
  rest = list(range(len(flags)))
  order, held = [], []
  for k in range(len(rest) - 1, -1, -1):
    force, omit = flags[rest[k]]
    if force:
      order.append(rest.pop(k))
    elif omit:
      held.append(rest.pop(k))
  while rest and len(order) < 4:
    order.append(rest.pop(rng.randrange(len(rest))))
  for k in range(len(held) - 1, -1, -1):
    rest.append(held.pop(k))
  while rest:
    order.append(rest.pop(rng.randrange(len(rest))))
  return order


class FakeOracle:
  def order(self, seed, side, deck):
    return fake_order([RULES.get(c, (False, False)) for c in deck], seed * 2 + side)

  def dealt(self, seed, side, deck):
    return [deck[i] for i in self.order(seed, side, deck)]

  def ruled(self, c):
    return any(RULES.get(c, (False, False)))

  def arrange(self, seed, side, want, flags):
    return gd.arrange(lambda d: self.order(seed, side, d), self.ruled, want, flags)


class ShufflingVB(TF.FakeVB):
  """The fake env, but each deck is dealt in the stand-in shuffle's order (as crforge does), not as passed."""

  def reset(self, seeds, decks0, decks1, slots1=None, slots0=None, setup0=None, setup1=None):
    o = FakeOracle()
    super().reset(seeds, [o.dealt(s, 0, d) for s, d in zip(seeds, decks0)],
                  [o.dealt(s, 1, d) for s, d in zip(seeds, decks1)], slots1, slots0, setup0, setup1)


GHOST = ["giant", "musketeer", "mini-pekka", "arrows", "fireball", "skeletons", "bats", "valkyrie"]


class TestArrange(unittest.TestCase):
  def test_plain_deck_every_seed(self):
    o = FakeOracle()
    for seed in range(300):
      want = list(random.Random(seed).sample(GHOST, 8))
      deck, fl = o.arrange(seed, 1, want, list(range(8)))
      self.assertEqual(o.dealt(seed, 1, deck), want)
      self.assertEqual([fl[deck.index(c)] for c in want], list(range(8)))     # flags move with their cards

  def test_ruled_card(self):
    o = FakeOracle()
    deck8 = GHOST[:7] + ["elixir-collector"]
    n_ok = 0
    for seed in range(200):
      want = list(random.Random(seed).sample(deck8, 8))
      r = o.arrange(seed, 1, want, [0] * 8)
      if want.index("elixir-collector") < 4:
        self.assertIsNone(r)               # the shuffle never deals a held card in the opening hand
      elif r is not None:
        n_ok += 1
        self.assertEqual(o.dealt(seed, 1, r[0]), want)
    self.assertGreater(n_ok, 0)

  def test_plan_walks_fitting_orders(self):
    o = FakeOracle()
    deck8 = ["elixir-collector"] + GHOST[:7]
    plays = ["giant", "musketeer"]            # few plays: many orders fit, the first has the collector in hand
    first = gc.reconstruct_order(deck8, plays)
    self.assertLess(first.index("elixir-collector"), 4)
    e = {"ghost_deck": first, "ghost_flags": [0] * 8, "plays": [[10, p, 0, 0] for p in plays]}
    for seed in range(20):
      pl = gd.ghost_plan(o, seed, e, {c: c for c in deck8}, lambda f: f)
      self.assertIsNotNone(pl)
      deck, fl, want, t = pl
      self.assertGreater(t, 0)
      self.assertEqual(o.dealt(seed, 1, deck), want)
      cyc = gc.Cycle(want)
      self.assertTrue(all(cyc.play(p) for p in plays))

  def test_orders_generator(self):
    plays = ["giant", "bats", "arrows", "fireball", "valkyrie", "giant"]
    self.assertEqual(next(gc.reconstruct_orders(GHOST, plays)), gc.reconstruct_order(GHOST, plays))
    self.assertIsNone(gc.reconstruct_order(GHOST, ["giant", "bats", "arrows", "giant"]))   # giant back too soon
    self.assertEqual(list(gc.reconstruct_orders(GHOST, ["mirror"])), [])


class TestHarnessDeal(unittest.TestCase):
  def _run(self, oracle):
    import cardnames as cn
    voc = sorted(set(sc.HOG26_CF) | {cn.KEBAB2CF[c] for c in GHOST})
    rng = random.Random(5)
    E = []
    for e in range(4):
      cyc = gc.Cycle(rng.sample(GHOST, 8))
      plays, t = [], 120
      for _ in range(10):
        c = cyc.hand[rng.randrange(4)]
        cyc.play(c)
        plays.append([t, c, rng.randrange(18), rng.randrange(2, 14) if c not in ("arrows", "fireball") else 25])
        t += rng.randrange(40, 140)
      E.append(TF.entry(f"g{e}", plays, end_tick=plays[-1][0] + 200))
    arm = {"name": "fake", "tau": 0.5, "shield": False, "live": sc.LiveParams(lock_mean=1.0, opp_info="perfect"),
           "legal": "mask", "strict": False}
    with tempfile.TemporaryDirectory() as td:
      GH.run(arm, E, 2, 440000, Path(td), TF.FakePolicy(), sc.HOG26_CF, n_envs=4, threads=1,
             vb_factory=lambda n: ShufflingVB(n, voc), deal_oracle=oracle)
      with open(Path(td) / "games.jsonl") as f:
        return [json.loads(l) for l in f]

  def test_arranged_deal_matches(self):
    G = self._run(FakeOracle())
    self.assertEqual(len(G), 8)
    for g in G:
      self.assertTrue(g["gh"]["deal_match"], g["ghost"])
      self.assertTrue(g["gh"]["deal0_match"], g["ghost"])
      self.assertEqual(g["gh"]["deal_try"], 0)

  def test_unarranged_deal_misses(self):              # the bug this fixes: deck passed as reconstructed
    G = self._run(None)
    self.assertLess(sum(g["gh"]["deal_match"] for g in G), len(G))


if __name__ == "__main__":
  unittest.main()
