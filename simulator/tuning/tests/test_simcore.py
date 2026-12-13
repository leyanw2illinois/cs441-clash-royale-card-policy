"""Pure pieces: frames both ways, name maps, scheduler, perception, opponent-info channel.
  ~/venvs/katacr-mac/bin/python -m unittest discover -s tests -v      (from sim_tuning/)"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import simcore as sc  # noqa: E402


class Frames(unittest.TestCase):
  def test_own_tile_cell_roundtrip(self):
    for col in range(18):
      for row in range(32):
        x, y = sc.own_tile_to_cell(col, row)
        self.assertEqual(sc.cell_to_own_tile(x, y), (col, row))
    self.assertEqual(sc.own_tile_to_cell(3, 0), (3, 31))           # our back line = cell y 31
    self.assertEqual(sc.own_tile_to_cell(3, 14), (3, 17))          # last own row = first legal y (17)

  def test_opp_tile_cell_roundtrip(self):
    for col in range(18):
      for row in range(32):
        x, y = sc.opp_tile_to_cell(col, row)
        self.assertEqual(sc.cell_to_opp_tile(x, y), (col, row))
    self.assertEqual(sc.opp_tile_to_cell(14, 0), (3, 0))           # their right flank, their back line = our left, y 0

  def test_continuous(self):
    x, y = sc.own_pos_to_cont(3500, 6500)                           # our left princess tower
    self.assertAlmostEqual(x, 3.5); self.assertAlmostEqual(y, 25.5)
    X, Y = sc.cont_to_own_pos(x, y)
    self.assertAlmostEqual(X, 3500); self.assertAlmostEqual(Y, 6500)
    # the same battle point seen from the other seat: (x1, y1) = (18000 - x0, 32000 - y0)
    for X0, Y0 in ((3500, 6500), (12801, 7343), (9000, 29000)):
      a = sc.own_pos_to_cont(X0, Y0)
      b = sc.opp_pos_to_cont(18000 - X0, 32000 - Y0)
      self.assertAlmostEqual(a[0], b[0]); self.assertAlmostEqual(a[1], b[1])
    # tile centre -> cell containing the continuous point
    for col, row in ((0, 0), (17, 31), (5, 14)):
      x, y = sc.own_pos_to_cont((col + 0.5) * 1000, (row + 0.5) * 1000)
      self.assertEqual((int(x), int(y)), sc.own_tile_to_cell(col, row))

  def test_cell_mask(self):
    seg = np.zeros(576, np.uint8)
    seg[14 * 18 + 3] = 1                                             # row 14 col 3
    m = sc.seg_to_cell_mask(seg)
    self.assertTrue(m[17, 3]) and self.assertEqual(int(m.sum()), 1)

  def test_nearest_legal_same_lane(self):
    m = np.zeros((32, 18), bool)
    m[20, 8] = True; m[20, 9] = True
    self.assertEqual(sc.nearest_legal(m, 10, 25), (9, 20))
    self.assertEqual(sc.nearest_legal(m, 2, 25), (8, 20))
    m[20, 9] = False
    self.assertEqual(sc.nearest_legal(m, 12, 20), (8, 20))           # other lane only when the lane has none

  def test_bot_legal(self):
    self.assertFalse(sc.bot_legal("cannon")[16].any())
    self.assertTrue(sc.bot_legal("cannon")[17].all())
    self.assertTrue(sc.bot_legal("fireball").all())


class Names(unittest.TestCase):
  def test_cards(self):
    self.assertEqual([sc.card_k(c) for c in sc.HOG26_CF],
                     ["hog-rider", "musketeer", "cannon", "ice-golem", "ice-spirit", "skeletons", "fireball", "the-log"])
    self.assertEqual(sc.card_k("DarkWitch"), "night-witch")
    for c in sc.BEATDOWN_CF:
      self.assertEqual(sc.CARD_K2CF[sc.card_k(c)], c)

  def test_units(self):
    self.assertEqual(sc.unit_class("Bat"), "bat")
    self.assertEqual(sc.unit_class("BalloonBomb"), "bomb")
    self.assertEqual(sc.unit_class("DarkWitch"), "night-witch")
    self.assertEqual(sc.unit_class("Archer"), "archer")
    self.assertEqual(sc.unit_class("Knight_EV1"), "knight")
    self.assertEqual(sc.unit_class("EliteArcherHero"), "magic-archer")
    self.assertEqual(sc.unit_class("GoblinHero"), "goblin")
    self.assertIsNone(sc.unit_class("RageBottle"))
    self.assertEqual(sc.card_k("Musketeer_hero"), "musketeer")
    self.assertEqual(sc.card_k("Heal"), "heal-spirit")
    self.assertIsNone(sc.unit_class("PrincessTower"))
    with self.assertRaises(sc.UnmappedName):
      sc.unit_class("SomethingNew")

  def test_units_known_to_shield_tables(self):
    import importlib.util
    here = Path(__file__).resolve().parents[1]
    p = here / "vendor" / "ios" / "server_training" / "unit_attributes.py"
    if not p.is_file():
      self.skipTest("vendor not present")
    spec = importlib.util.spec_from_file_location("ua", p); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for row in ("Giant", "Balloon", "DarkWitch", "Bat", "DarkPrince", "Firecracker", "ElectroWizard", "BalloonBomb",
                "HogRider", "Musketeer", "Cannon", "IceGolemite", "IceSpirits", "Skeleton"):
      self.assertIn(sc.unit_class(row), m.U, row)


class Scheduler(unittest.TestCase):
  def test_cadence_lock_latency(self):
    p = sc.LiveParams()
    self.assertEqual((p.latency, p.submit_delay, p.first_look), (0.57, 0.83, (5.15, 5.7)))
    s = sc.LiveScheduler(p, np.random.default_rng(0))
    looks, plays = [], []
    t = 0.0
    while t < 35:
      if s.look_due(t):
        tp, free = s.take_look(t)
        self.assertAlmostEqual(tp, max(0, t - 0.57))
        looks.append(t)
        if free and t > 6 and not plays:
          lk = s.commit_play(t, {"card": "cannon"})
          self.assertTrue(3.2 <= lk <= 5.5)
          plays.append((t, lk))
      if s.submit_due(t):
        d = s.pop_submit()
        self.assertAlmostEqual(d["submit_t"], d["t_look"] + 0.83)
        self.assertGreaterEqual(t + 1e-9, d["submit_t"])
      t = round(t + 0.1, 10)
    self.assertTrue(5.15 <= looks[0] <= 5.8)                              # first frame captured at ~4.8 s
    gaps = np.diff(looks)
    self.assertTrue(np.all(gaps >= 0.5 - 1e-9) and np.all(gaps <= 0.7))   # 0.56 s on a 0.1 s step
    self.assertAlmostEqual(len(looks) / 30, 1 / 0.56, delta=0.2)
    p2 = sc.LiveParams.phase2(lock_mean=3.3)
    self.assertEqual((p2.latency, p2.submit_delay, p2.first_look, p2.lock_mean, p2.p_detect), (0.4, 0.3, (0.0, 0.56), 3.3, 0.85))
    self.assertEqual(p.p_detect, 0.95)

  def test_no_decision_while_locked(self):
    s = sc.LiveScheduler(sc.LiveParams(lock_sd=0.0), np.random.default_rng(1))
    s.commit_play(10.0, {})
    s.pop_submit()
    _, free = s.take_look(13.9)
    self.assertFalse(free)
    _, free = s.take_look(14.0)
    self.assertTrue(free)

  def test_lock_clip(self):
    s = sc.LiveScheduler(sc.LiveParams(), np.random.default_rng(2))
    L = np.array([s.sample_lock() for _ in range(5000)])
    self.assertTrue(L.min() >= 3.2 and L.max() <= 5.5)
    self.assertAlmostEqual(L.mean(), 4.0, delta=0.05)

  def test_unconstrained(self):
    p = sc.LiveParams.unconstrained()
    s = sc.LiveScheduler(p, np.random.default_rng(3))
    self.assertEqual(s.sample_lock(), 0.0)
    self.assertFalse(s.look_due(4.4))
    tp, free = s.take_look(7.0)
    self.assertEqual(tp, 7.0); self.assertTrue(free)
    s.commit_play(7.0, {})
    self.assertTrue(s.submit_due(7.0))

  def test_locked_time(self):
    s = sc.LiveScheduler(sc.LiveParams(), np.random.default_rng(0))
    self.assertAlmostEqual(s.locked_time([(10, 4.0), (20, 4.0), (98, 4.0)], 100.0), 10.0)


class Channel(unittest.TestCase):
  def test_rates_and_delay(self):
    ch = sc.OppInfoChannel(sc.LiveParams(), np.random.default_rng(0))
    n_t = sum(ch.on_play(10.0, "giant", 5, 10) is not None for _ in range(4000))
    n_s = sum(ch.on_play(10.0, "arrows", 5, 10) is not None for _ in range(4000))
    self.assertAlmostEqual(n_t / 4000, 0.6, delta=0.03)
    self.assertAlmostEqual(n_s / 4000, 0.25, delta=0.03)
    for rv, t, card, x, y in ch.queue:
      self.assertTrue(10.5 <= rv <= 12.5) and self.assertEqual(t, 10.0)
      self.assertTrue(abs(x - 5) <= 1 and abs(y - 10) <= 1)
    self.assertEqual(ch.pop_due(10.4), [])
    self.assertEqual(len(ch.pop_due(13.0)), n_t + n_s)

  def test_modes(self):
    ch = sc.OppInfoChannel(sc.LiveParams(opp_info="perfect"), np.random.default_rng(0))
    self.assertEqual(ch.on_play(3.0, "arrows", 4, 5), (3.0, 3.0, "arrows", 4, 5))
    ch = sc.OppInfoChannel(sc.LiveParams(opp_info="none"), np.random.default_rng(0))
    self.assertIsNone(ch.on_play(3.0, "giant", 4, 5))

  def test_perception(self):
    rng = np.random.default_rng(0)
    u = [("giant", 5.0, 20.0)] * 4000
    got = sc.perceive_units(u, 0.85, 0.4, rng)
    self.assertAlmostEqual(len(got) / 4000, 0.85, delta=0.03)
    self.assertAlmostEqual(float(np.std([g[1] for g in got])), 0.4, delta=0.03)
    self.assertEqual(sc.perceive_units([("giant", 5.0, 20.0)], 1.0, 0.0, rng), [("giant", 5.0, 20.0)])



class Decks(unittest.TestCase):
  def test_names_and_split(self):
    import json
    import cardnames as cn
    p = Path(__file__).resolve().parents[1] / "decks" / "opp_decks_vs_hog26.json"
    if not p.is_file():
      self.skipTest("deck pool not present")
    decks = json.load(open(p))["decks"]
    base = {cn.split_variant(c)[0] for d in decks for c in d["cards"]}
    self.assertEqual(sorted(b for b in base if b not in cn.KEBAB2CF), [])
    self.assertEqual(len(set(cn.KEBAB2CF.values())), len(cn.KEBAB2CF))
    self.assertEqual(cn.split_variant("musketeer-hero"), ("musketeer", 2))
    self.assertEqual(cn.split_of(["a-ev1", "b"]), cn.split_of(["b", "a"]))
    share = sum(d["count"] for d in decks if cn.split_of(d["cards"]) == "tune") / sum(d["count"] for d in decks)
    self.assertTrue(0.6 < share < 0.8, share)
    self.assertEqual(cn.archetype(["hog-rider", "x"]), "hog")
    self.assertEqual(cn.archetype(["x-bow", "hog-rider"]), "siege")
    self.assertEqual(cn.archetype(["golem", "night-witch"]), "beatdown")
    self.assertEqual(cn.archetype(["knight", "archers"]), "other")


if __name__ == "__main__":
  unittest.main()
