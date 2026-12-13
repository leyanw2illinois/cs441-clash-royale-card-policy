"""Phase 3 pure pieces: trainer v3, shield variant options, calibration statistics.
  ~/venvs/katacr-mac/bin/python -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor" / "ios"))
import calib_stats as cs  # noqa: E402
import run_cfg  # noqa: E402
import threat_shield as ts  # noqa: E402
from trainer_bot import COST, TrainerBotV3  # noqa: E402

MASK = np.ones(2307, np.uint8)
HOG = [{"name": "HogRider", "side": 1, "kind": 1, "x": 16500.0, "y": 16000.0, "hp": 100}]


def decode(a):
  return ((a - 1) // 576, ((a - 1) % 576) % 18, ((a - 1) % 576) // 18)        # slot, col, row


class TrainerV3(unittest.TestCase):
  def test_nothing_before_the_start_and_first_card_at_the_back(self):
    for seed in range(40):
      b = TrainerBotV3(np.random.default_rng(seed))
      self.assertTrue(12.5 <= b.t_start <= 14.5 and 0.55 <= b.p_resp <= 0.85)
      self.assertEqual(b.act(b.t_start - 0.1, 10.0, ["Giant", "DarkPrince", "DarkWitch", "Balloon"], MASK, HOG), 0)
      a = b.act(b.t_start + 0.1, 10.0, ["Giant", "DarkPrince", "DarkWitch", "Balloon"], MASK, [])
      self.assertGreater(a, 0)
      slot, col, row = decode(a)
      self.assertLessEqual(row, 4)                                             # first seen at y ~3 on the phone
      self.assertTrue((col <= 5) == (b.lane == "R"))                           # our right lane = its low columns
      self.assertEqual(b.log[-1]["kind"], "open")
      self.assertTrue(8.0 <= b.theta <= 9.5)

  def test_steady_spender_waits_for_its_threshold(self):
    b = TrainerBotV3(np.random.default_rng(1))
    hand = ["Giant", "DarkPrince", "DarkWitch", "Firecracker"]
    self.assertGreater(b.act(15.0, 10.0, hand, MASK, []), 0)
    self.assertEqual(b.act(15.5, b.theta - 0.5, hand, MASK, []), 0)            # below the threshold: wait
    self.assertGreater(b.act(16.0, b.theta + 0.1, hand, MASK, []), 0)

  def test_support_follows_the_lead_troop(self):
    rows = []
    for seed in range(60):
      b = TrainerBotV3(np.random.default_rng(seed))
      b.lane, b.p_keep, b.lanes = "R", 1.0, ["R"]
      lead = [{"name": "Giant", "side": 0, "kind": 1, "x": 3500.0, "y": 10500.0, "hp": 1}]
      a = b.act(30.0, 10.0, ["DarkWitch", "DarkWitch", "DarkWitch", "DarkWitch"], MASK, lead)
      rows.append(decode(a)[2])
      self.assertEqual(b.log[-1]["kind"], "support")
    self.assertTrue(5 <= min(rows) and max(rows) <= 9)                         # Night Witch 2-4 rows behind the Giant
    b = TrainerBotV3(np.random.default_rng(0)); b.lane, b.p_keep = "R", 1.0
    lead = [{"name": "Giant", "side": 0, "kind": 1, "x": 3500.0, "y": 10500.0, "hp": 1}]
    a = b.act(30.0, 10.0, ["Balloon"] * 4, MASK, lead)
    self.assertTrue(11 <= decode(a)[2] <= 14)                                  # Balloon at the bridge

  def test_answers_a_hog_in_its_lane_next_to_the_tower(self):
    n = resp = 0
    for seed in range(300):
      b = TrainerBotV3(np.random.default_rng(seed))
      b.theta = 99.0                                                           # isolate the defence
      for t in np.arange(20.0, 26.0, 0.5):
        a = b.act(float(t), 6.0, ["DarkPrince", "Giant", "Firecracker", "Arrows"], MASK, HOG)
        if a:
          self.assertEqual(b.log[-1]["kind"], "defend")
          slot, col, row = decode(a)
          self.assertGreaterEqual(col, 12)                                     # the Hog is at its x 16.5
          self.assertLessEqual(row, 14)
          resp += 1
          break
      n += 1
    self.assertTrue(0.6 < resp / n < 0.8, resp / n)                            # p_resp ~ U(0.55, 0.85)

  def test_no_answer_to_other_troops(self):
    other = [dict(HOG[0], name="IceGolemite")]
    for seed in range(30):
      b = TrainerBotV3(np.random.default_rng(seed)); b.theta = 99.0
      self.assertTrue(all(b.act(float(t), 6.0, ["DarkPrince"] * 4, MASK, other) == 0 for t in np.arange(20, 26, 0.5)))


class ShieldVariants(unittest.TestCase):
  def test_options_are_valid_constructor_arguments(self):
    self.assertEqual(sorted(run_cfg.SHIELDS), ["S0", "S1", "S2", "S3", "S4", "S5", "S6", "none"])
    for name, opts in run_cfg.SHIELDS.items():
      if opts is not None:
        sh = ts.ThreatShield(**opts)
        self.assertEqual(sh.fill_in_only, name in ("S3", "S5"))
        self.assertEqual(sh.placement_only, name in ("S4", "S6"))
        self.assertEqual(sh.params["min_value"], {"S1": 6.0, "S2": 9.0, "S5": 6.0}.get(name, 3.0))
    self.assertEqual(ts.ThreatShield(**run_cfg.SHIELDS["S6"]).force_min_value, 9.0)

  def test_vendored_shield_is_the_project_file(self):
    live = ROOT.parent / "katacr_phone_io" / "ios"
    if not live.is_dir():
      self.skipTest("project not present")
    for f in ("threat_shield.py", "placeable_cells.json"):
      self.assertEqual((ROOT / "vendor" / "ios" / f).read_bytes(), (live / f).read_bytes(), f)


class Lens(unittest.TestCase):
  def game(self):
    T = []
    for i in range(40):
      t = 10 + i * 0.6
      units = [("giant", 14.0, 5 + i * 0.4)] if i >= 5 else []
      if 25 <= i < 30:
        units = []                                                           # unseen for < 6 s: same instance
      T.append({"t": t, "elixir": 10 if i < 3 else 6, "units": units, "exe": None, "p": 0.1, "reason": None, "hist": i})
    T[20]["exe"] = {"card": "hog-rider", "x": 16, "y": 17, "cost": 4, "lat": 1.4}
    return {"name": "g", "end": 40.0, "dmg": 1000, "own": 0, "opp": 3, "failed": False, "ticks": T}

  def test_instances_and_threat_episodes(self):
    g = self.game()
    inst, ok = cs.instances(g)
    self.assertEqual([(round(t, 1), c) for t, c, _x, _y in inst], [(13.0, "giant")])
    eps = cs.threat_episodes(g, ok)                                          # on our half from tick 24; the 3.6 s
    self.assertEqual(len(eps), 2)                                            # without a sighting splits the episode
    self.assertEqual([(e["cost"], e["lane"]) for e in eps], [(5, "R"), (5, "R")])

  def test_stats_run(self):
    S = cs.stats([self.game(), self.game()], "t")
    self.assertEqual((S["n_used"], S["lost_0_3"], S["hog_plays_per_game"][0]), (2, 1.0, 1.0))
    self.assertAlmostEqual(S["leak_phone_method_per_game"][0], 3 * 0.6 / 2.8, places=2)   # three ticks at 10 elixir
    self.assertEqual(S["after_hog"]["n"], 2)


if __name__ == "__main__":
  unittest.main()
