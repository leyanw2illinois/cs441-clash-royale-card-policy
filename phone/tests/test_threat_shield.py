"""Opt-in threat shield of the event backend (ios/threat_shield.py, --event-threat-shield).

The shield must (a) stay inactive without a persistent enemy push on our half, (b) pick a high-value defender at the
threat, (c) say "wait_for" when one elixir short of the best defender, (d) never pick the Hog while active, (e) only
return legal cells, and (f) leave the backend byte-for-byte unchanged when it is off."""
import ast
import importlib.util
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ios"))
sys.path.insert(0, str(ROOT / "ios/server_training"))
import event_policy_backend as epb  # noqa: E402
import opp_features as of  # noqa: E402
import threat_shield as ts  # noqa: E402

sys.path.insert(0, str(ROOT / "tests"))
from test_event_policy_backend import FakePolicy, info, live  # noqa: E402

NAMES = sorted(of.U)
BACKUP = ROOT / "_backups/event_policy_backend.before_threat_shield_20261115.py"


def shield_after(units, ticks=2, **kw):
  sh = ts.ThreatShield(**kw)
  for k in range(ticks):
    sh.observe(units, 10.0 + 0.7 * k)
  return sh


def unit_infos(units, bel=1):
  return [{"cls": NAMES.index(n), "bel": bel, "xy": [x, y]} for n, x, y in units]


class TestActivation(unittest.TestCase):
  def test_inactive_without_enemies(self):
    d = ts.decide([], ["cannon", "musketeer", "skeletons", "hog-rider"], 7)
    self.assertEqual(d["kind"], "inactive")
    d = ts.decide([("giant", 8.0, 5.0)], ["cannon", "musketeer", "skeletons", "hog-rider"], 7)   # still on their half
    self.assertEqual(d["kind"], "inactive")
    d = ts.decide([("king-tower", 8.0, 28.0), ("fireball", 4.0, 20.0)], ["cannon"] * 4, 7)      # towers / spells
    self.assertEqual(d["kind"], "inactive")

  def test_own_deck_classes_are_ignored_by_default(self):
    units = [("hog-rider", 4.0, 20.0), ("musketeer", 4.0, 22.0)]
    self.assertEqual(ts.decide(units, ["cannon", "musketeer", "skeletons", "ice-spirit"], 7)["kind"], "inactive")
    d = ts.decide(units, ["cannon", "musketeer", "skeletons", "ice-spirit"], 7, ignore_own_deck_cards=False)
    self.assertEqual(d["kind"], "play")

  def test_persistence_filter(self):
    hand = ["cannon", "musketeer", "skeletons", "hog-rider"]
    sh = ts.ThreatShield()
    sh.observe([("giant", 14.0, 20.0)], 10.0)
    self.assertEqual(sh.decide(hand, 7)["kind"], "inactive")             # a one-off detection never triggers
    sh.observe([], 10.7)
    sh.observe([("giant", 14.0, 21.0)], 11.4)                            # second tick (cumulative): now trusted
    self.assertEqual(sh.decide(hand, 7)["kind"], "play")
    sh.reset()
    sh.observe([("giant", 14.0, 21.0)], 1.0)
    self.assertEqual(sh.decide(hand, 7)["kind"], "inactive")             # a new game starts from zero

  def test_small_threat_needs_value_or_a_tower(self):
    d = ts.decide([("bat", 9.0, 15.0), ("bat", 9.5, 15.2)], ["ice-spirit", "musketeer", "cannon", "hog-rider"], 7)
    self.assertEqual((d["kind"], d["reason"]), ("inactive", "threat_below_value"))     # 2 elixir in the middle
    d = ts.decide([("bat", 13.0, 21.0), ("bat", 13.5, 21.2)], ["ice-spirit", "musketeer", "cannon", "hog-rider"], 7)
    self.assertEqual((d["kind"], d["card"]), ("play", "ice-spirit"))   # next to our right princess tower


class TestCardChoiceAndCells(unittest.TestCase):
  HAND = ["cannon", "musketeer", "skeletons", "hog-rider"]

  def test_giant_balloon_right_lane(self):
    d = shield_after([("giant", 14.2, 19.0), ("balloon", 13.5, 17.5)]).decide(self.HAND, 7, {"musketeer": 0.5})
    self.assertEqual((d["kind"], d["lane"]), ("play", "right"))
    self.assertIn(d["card"], ("cannon", "musketeer"))
    if d["card"] == "cannon":
      self.assertEqual((d["x"], d["y"]), (10, 20))
    else:
      self.assertTrue(9 <= d["x"] <= 12 and 22 <= d["y"] <= 28)
    self.assertEqual(d["value"], 10.0)
    self.assertNotIn("hog-rider", d["eligible"])

  def test_split_push_defends_the_lane_with_more_elixir(self):
    units = [("giant", 6.0, 23.0), ("electro-wizard", 14.0, 15.5)]          # b5_r3_looks 57 s
    d = ts.decide(units, ["cannon", "the-log", "skeletons", "fireball"], 8)
    self.assertEqual((d["lane"], d["card"], d["x"], d["y"]), ("left", "cannon", 8, 22))
    self.assertEqual(d["lane_value"], 5.0)
    old = ts.decide(units, ["cannon", "the-log", "skeletons", "fireball"], 8, lane_rule="mean_x")
    self.assertEqual((old["lane"], old["x"], old["y"]), ("right", 10, 20))     # the spec rule: wrong side

  def test_cannon_moves_back_when_the_giant_is_deep(self):
    d = ts.decide([("giant", 13.0, 21.5)], self.HAND, 7)
    self.assertEqual((d["card"], d["x"], d["y"]), ("cannon", 9, 22))
    d = ts.decide([("giant", 4.0, 21.5)], self.HAND, 7)
    self.assertEqual((d["card"], d["x"], d["y"], d["lane"]), ("cannon", 8, 22, "left"))
    d = ts.decide([("giant", 4.0, 18.0)], self.HAND, 7)
    self.assertEqual((d["card"], d["x"], d["y"]), ("cannon", 7, 20))

  def test_musketeer_keeps_range_and_clearance(self):
    d = ts.decide([("balloon", 14.0, 18.0)], ["musketeer", "skeletons", "the-log", "hog-rider"], 7)
    self.assertEqual(d["card"], "musketeer")
    self.assertTrue(9 <= d["x"] <= 12 and 22 <= d["y"] <= 28)
    dist = ((d["x"] + 0.5 - 14.0) ** 2 + (d["y"] + 0.5 - 18.0) ** 2) ** 0.5
    self.assertGreaterEqual(dist, 4.0)
    self.assertLess(abs(dist - 5.5), 0.75)

  def test_musketeer_fallback_is_not_on_top_of_an_enemy(self):
    units = [("night-witch", 7.5, 25.6), ("giant", 6.0, 22.5), ("bat", 5.0, 27.0)]
    hand = ["musketeer", "hog-rider", "the-log", "fireball"]
    d = ts.decide(units, hand, 7)
    clear = min(((d["x"] + 0.5 - x) ** 2 + (d["y"] + 0.5 - y) ** 2) ** 0.5 for _n, x, y in units)
    self.assertEqual(d["card"], "musketeer")
    # 2026-11-15: the cell with the most clearance used to be (8, 28), a king-tower tile; with the placeable-cell
    # table the best cell a Musketeer can actually stand on is (8, 22), 2.5 cells clear (still not on an enemy)
    self.assertTrue(ts.is_placeable("musketeer", d["x"], d["y"]))
    self.assertGreater(clear, 2.0)
    old = ts.decide(units, hand, 7, snap_placeable=False)
    self.assertEqual((old["x"], old["y"]), (8, 28))
    self.assertFalse(ts.is_placeable("musketeer", 8, 28))
    self.assertEqual((ts.decide(units, hand, 7, fallback_rule="fixed")["x"], ts.decide(units, hand, 7, fallback_rule="fixed")["y"]),
                     (7, 26))                                       # the original spec cell: 1.3 cells from the witch

  def test_wait_for_the_best_card_one_elixir_short(self):
    d = shield_after([("giant", 14.0, 19.0)]).decide(["cannon", "ice-spirit", "skeletons", "hog-rider"], 2)
    self.assertEqual((d["kind"], d["card"]), ("wait_for", "cannon"))
    d = ts.decide([("giant", 14.0, 19.0)], ["cannon", "ice-spirit", "skeletons", "hog-rider"], 1)
    self.assertEqual((d["kind"], d["card"]), ("play", "skeletons"))   # two short: best affordable eligible card
    d = ts.decide([("giant", 14.0, 19.0)], ["cannon", "ice-spirit", "the-log", "hog-rider"], 0)
    self.assertEqual(d["kind"], "pass")

  def test_fireball_eligibility_and_centre(self):
    hand = ["fireball", "hog-rider", "ice-spirit", "skeletons"]
    lone = ts.decide([("giant", 4.0, 19.0)], hand, 9)
    self.assertNotIn("fireball", lone["eligible"])
    self.assertFalse(lone["fireball_circle"]["ok"])
    for solo in ("balloon", "dark-prince"):
      self.assertNotIn("fireball", ts.decide([(solo, 4.0, 19.0)], hand, 9)["eligible"])
    d = ts.decide([("night-witch", 4.0, 19.0), ("electro-wizard", 6.0, 19.0)], hand, 9)
    self.assertTrue(d["fireball_circle"]["ok"])
    self.assertEqual((d["fireball_circle"]["x"], d["fireball_circle"]["y"]), (5.0, 19.0))
    self.assertEqual((d["kind"], d["card"]), ("play", "fireball"))
    self.assertEqual((d["x"], d["y"]), (5, 20))                     # still walking (y < 22): one cell toward us
    d = ts.decide([("night-witch", 4.0, 23.0), ("electro-wizard", 6.0, 23.0)], hand, 9)
    self.assertEqual((d["card"], d["x"], d["y"]), ("fireball", 5, 23))
    far = ts.decide([("night-witch", 2.0, 19.0), ("electro-wizard", 8.0, 19.0)], hand, 9)
    self.assertNotIn("fireball", far["eligible"])                    # 6 cells apart: not one circle

  def test_log_needs_a_loggable_ground_unit(self):
    hand = ["the-log", "hog-rider", "fireball", "ice-spirit"]
    d = ts.decide([("firecracker", 14.0, 18.0)], hand, 7)
    self.assertEqual((d["card"], d["x"], d["y"]), ("the-log", 14, 20))
    knight = ts.decide([("knight", 4.0, 20.0)], hand, 7)
    self.assertGreaterEqual(knight["scores"]["the-log"], 3.0)       # score alone would allow it ...
    self.assertNotIn("the-log", knight["eligible"])                 # ... the target rule does not

  def test_ice_golem_spirit_and_skeleton_cells(self):
    d = ts.decide([("dark-prince", 3.2, 19.4)], ["ice-golem", "hog-rider", "the-log", "fireball"], 7)
    self.assertEqual((d["card"], d["x"], d["y"]), ("ice-golem", 5, 20))
    d = ts.decide([("bat", 13.0, 20.0), ("bat", 13.4, 20.3)], ["ice-spirit", "hog-rider", "the-log", "fireball"], 7)
    self.assertEqual((d["card"], d["x"], d["y"]), ("ice-spirit", 13, 22))
    d = ts.decide([("giant", 14.0, 20.0), ("firecracker", 13.0, 18.2)], ["skeletons", "hog-rider", "the-log", "ice-spirit"], 7)
    self.assertEqual((d["card"], d["x"], d["y"]), ("skeletons", 13, 18))   # on the ranged support unit

  def test_hog_is_never_chosen_and_cells_are_always_legal(self):
    rng = random.Random(0)
    deck = list(ts.OWN_DECK)
    enemies = ["giant", "balloon", "dark-prince", "night-witch", "bat", "firecracker", "electro-wizard", "knight",
               "minion", "golem", "wizard", "goblin", "royal-giant"]
    seen = {"play": 0}
    for _ in range(3000):
      units = [(rng.choice(enemies), rng.uniform(0, 17.99), rng.uniform(5, 31.99)) for _k in range(rng.randint(0, 6))]
      hand = rng.sample(deck, 4)
      d = ts.decide(units, hand, rng.randint(0, 10), {c: rng.random() for c in hand})
      self.assertIn(d["kind"], ("play", "wait_for", "pass", "inactive"))
      if d["kind"] in ("play", "wait_for"):
        self.assertNotEqual(d["card"], "hog-rider")
        self.assertIn(d["card"], hand)
      if d["kind"] == "play":
        seen["play"] += 1
        self.assertTrue(0 <= d["x"] <= 17 and 0 <= d["y"] <= 31)
        if d["card"] != "fireball":
          self.assertGreaterEqual(d["y"], 17)
        self.assertLessEqual(ts.card_cost(d["card"]), d["elixir"])
    self.assertGreater(seen["play"], 500)

  def test_deterministic(self):
    units = [("giant", 14.2, 19.0), ("balloon", 13.5, 17.5), ("bat", 12.0, 18.0), ("bat", 12.4, 18.2)]
    a = ts.decide(units, self.HAND, 6, {"cannon": 0.2})
    b = ts.decide(list(reversed(units)), self.HAND, 6, {"cannon": 0.2})
    self.assertEqual(a, b)

  def test_source_contains_no_device_or_torch_use(self):
    tree = ast.parse((ROOT / "ios/threat_shield.py").read_text())
    imports = {alias.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for alias in n.names}
    self.assertFalse({"torch", "requests", "urllib", "WDAClient", "RestrictedWDAClient"} & imports)


class TestBackendHook(unittest.TestCase):
  GIANT = [("giant", 14.0, 19.5)]

  def backend(self, shield, **kw):
    b = epb.EventPolicyBackend(FakePolicy(**kw), threat_shield=ts.ThreatShield() if shield else None,
                               unit_names=NAMES if shield else None)
    b.add_observation({}, None, 0.0); b.add_observation({}, None, 0.0)
    return b

  def run_ticks(self, b, units, n=2, elixir=7):
    out = []
    for k in range(n):
      b.observe_tick(info(time_s=30 + k, elixir=elixir), {"unit_infos": unit_infos(units)}, 500.0 + k)
      out.append(b.suggest())
    return out

  def test_shield_off_is_identical_to_the_backend_before_the_change(self):
    if not BACKUP.is_file():
      self.skipTest("backup of the previous backend not found")
    spec = importlib.util.spec_from_file_location("event_policy_backend_before_shield", BACKUP)
    old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    for kw in ({}, {"play": False}, {"card": "cannon", "x": 9, "y": 22}):
      a = epb.EventPolicyBackend(FakePolicy(**kw)); b = old.EventPolicyBackend(FakePolicy(**kw))
      for be in (a, b):
        be.add_observation({}, None, 0.0); be.add_observation({}, None, 0.0)
      for k in range(3):
        units = {"unit_infos": unit_infos(self.GIANT)}
        a.observe_tick(info(time_s=30 + k), units, 500.0 + k); b.observe_tick(info(time_s=30 + k), units, 500.0 + k)
        self.assertEqual(a.suggest(), b.suggest())
        self.assertEqual(a.last_decision, b.last_decision)
        self.assertNotIn("threat_shield", a.last_decision)

  def test_shield_overrides_a_model_wait(self):
    b = self.backend(True, play=False)
    first, = self.run_ticks(b, self.GIANT, n=1)
    self.assertIsNone(first)                                          # one tick only: not trusted yet
    self.assertEqual(b.last_decision["threat_shield"]["kind"], "inactive")
    second, = self.run_ticks(b, self.GIANT, n=1)
    self.assertIsNotNone(second)
    self.assertEqual(info()["cards"][second["slot"]], "cannon")
    self.assertEqual((second["x"], second["y"], second["delay"]), (10, 20, 0))
    self.assertEqual(second["threat_shield"]["card"], "cannon")
    self.assertFalse(second["threat_shield"]["model_play"])
    self.assertEqual(b.last_decision["reason"], "timing_below_threshold")   # the model decision itself is unchanged
    self.assertEqual(b.last_decision["threat_shield"]["kind"], "play")
    self.assertEqual(len(second["spatial_statistics"]["x_probabilities"]), 18)
    self.assertEqual(len(second["spatial_statistics"]["y_probabilities"]), 32)
    self.assertTrue(b._legal("cannon")[second["y"], second["x"]])

  def test_wait_for_suppresses_the_model_play(self):
    b = self.backend(True, play=True, card="ice-golem", x=3, y=20)
    out = self.run_ticks(b, self.GIANT, elixir=2)                    # Cannon best, one elixir short
    self.assertIsNone(out[-1])
    self.assertEqual(b.last_decision["threat_shield"]["kind"], "wait_for")
    self.assertTrue(b.last_decision["play"])

  def test_inactive_passes_the_model_suggestion_through(self):
    on, off = self.backend(True, card="hog-rider", x=3, y=20), self.backend(False, card="hog-rider", x=3, y=20)
    a, b = self.run_ticks(on, []), self.run_ticks(off, [])
    for x, y in zip(a, b):
      self.assertEqual({k: v for k, v in x.items() if k != "event_policy"}, {k: v for k, v in y.items() if k != "event_policy"})
    self.assertEqual(on.last_decision["threat_shield"]["kind"], "inactive")

  def test_reset_clears_the_persistence_counts(self):
    b = self.backend(True, play=False)
    self.run_ticks(b, self.GIANT)
    b.reset_episode()
    b.add_observation({}, None, 0.0); b.add_observation({}, None, 0.0)
    self.assertIsNone(self.run_ticks(b, self.GIANT, n=1)[0])

  def test_cli_flag_is_off_by_default_and_needs_the_event_backend(self):
    self.assertFalse(live.parse_args([]).event_threat_shield)
    with self.assertRaises(ValueError):
      live.parse_args(["--event-threat-shield"])



class TestPlaceableCells(unittest.TestCase):
  """2026-11-15: every cell the shield returns is one the card can be dropped on (placeable_cells.json)."""
  OWN = ["cannon", "musketeer", "ice-golem", "ice-spirit", "skeletons", "the-log", "fireball", "hog-rider"]

  def test_table_and_footprints(self):
    T = ts.PLACEABLE
    self.assertEqual(sorted(T), ["building", "spell_anywhere", "spell_own_half", "troop"])
    self.assertEqual((sum(map(sum, T["troop"])), sum(map(sum, T["building"]))), (222, 116))
    for x in range(18):
      for y in range(32):
        king = 7 <= x <= 10 and 27 <= y <= 30
        princess = (2 <= x <= 4 or 13 <= x <= 15) and 24 <= y <= 26
        back = y == 31 and not 6 <= x <= 11
        corner = (x, y) in ((0, 17), (17, 17))
        self.assertEqual(T["troop"][y][x], y >= 17 and not (king or princess or back or corner), (x, y))
        self.assertEqual(T["spell_own_half"][y][x], y >= 17)
        self.assertTrue(T["spell_anywhere"][y][x])
        if T["building"][y][x]:                       # a building cell is always a troop cell too
          self.assertTrue(T["troop"][y][x])
    self.assertEqual([ts.placeable_kind(c) for c in ("cannon", "musketeer", "skeletons", "the-log", "fireball", "hog-rider")],
                     ["building", "troop", "troop", "spell_own_half", "spell_anywhere", "troop"])

  def test_snap_cell(self):
    for card in self.OWN:
      for x in range(18):
        for y in range(32):
          c = ts.snap_cell(card, x, y)
          self.assertTrue(ts.is_placeable(card, *c), (card, x, y, c))
          if ts.is_placeable(card, x, y):
            self.assertEqual(c, (x, y))
          elif y >= 17 or card == "fireball":         # same lane first
            self.assertEqual(c[0] < 9, x < 9, (card, x, y, c))
    self.assertEqual(ts.snap_cell("musketeer", 9, 28), (11, 28))     # off the king tower, sideways
    self.assertEqual(ts.snap_cell("ice-spirit", 13, 24), (12, 24))   # off the right princess tower
    self.assertEqual(ts.snap_cell("skeletons", 9, 30), (9, 31))      # the model's favourite back cell -> back row
    self.assertEqual(ts.snap_cell("fireball", 3, 5), (3, 5))

  def test_decide_never_returns_a_non_placeable_cell(self):
    rng = random.Random(7)
    enemy = ["giant", "balloon", "night-witch", "dark-prince", "firecracker", "electro-wizard", "bat"]
    plays = moved = 0
    for _ in range(4000):
      units = [(rng.choice(enemy), rng.uniform(0, 18), rng.uniform(12, 31.9)) for _k in range(rng.randint(1, 5))]
      hand = rng.sample(self.OWN, 4)
      d = ts.decide(units, hand, rng.randint(0, 10))
      if d["kind"] == "play":
        plays += 1
        moved += "snapped_from" in d
        self.assertIn(d["card"], hand)
        self.assertTrue(ts.is_placeable(d["card"], d["x"], d["y"]), (units, hand, d["card"], d["x"], d["y"]))
        if d["card"] != "fireball":
          self.assertGreaterEqual(d["y"], 17)
        if "snapped_from" in d:
          self.assertFalse(ts.is_placeable(d["card"], *d["snapped_from"]))
    self.assertGreater(plays, 2000)
    self.assertGreater(moved, 0)

  def test_snap_reports_the_original_cell(self):
    # Ice Spirit goes two cells behind the lead unit: Bats in front of our right princess tower -> a tower tile
    units, hand = [("bat", 13.5, 22.4), ("bat", 13.2, 22.0)], ["ice-spirit", "the-log", "hog-rider", "fireball"]
    d = ts.decide(units, hand, 5)
    self.assertEqual((d["kind"], d["card"]), ("play", "ice-spirit"))
    self.assertEqual(d["snapped_from"], [13, 24])
    self.assertEqual((d["x"], d["y"]), (12, 24))
    self.assertTrue(ts.is_placeable("ice-spirit", d["x"], d["y"]))
    old = ts.decide(units, hand, 5, snap_placeable=False)
    self.assertEqual((old["x"], old["y"]), (13, 24))
    self.assertNotIn("snapped_from", old)


class TestCombineOptions(unittest.TestCase):
  """ThreatShield.combine: the default merge is the backend's rule; the options are opt-in variants."""
  PUSH = [("giant", 14.0, 20.0), ("night-witch", 13.0, 18.0)]            # value 9, right lane
  HAND = ["cannon", "musketeer", "skeletons", "hog-rider"]

  @staticmethod
  def model(play, card="hog-rider", x=16, y=17):
    return {"play": play, "card": card, "x": x, "y": y, "card_probs": {"cannon": 0.1, "musketeer": 0.2, "skeletons": 0.3,
                                                                           "hog-rider": 0.4}}

  def test_defaults_are_the_original_behaviour(self):
    sh = ts.ThreatShield()
    self.assertEqual((sh.fill_in_only, sh.placement_only, sh.force_min_value, sh.params["snap_placeable"]),
                     (False, False, None, True))
    sh = shield_after(self.PUSH)
    for play in (True, False):                       # shield play wins over the model, also over a model wait
      c = sh.combine(self.model(play), self.HAND, 7, 11.0)
      self.assertEqual((c["action"], c["card"], c["x"], c["y"], c["source"]), ("play", "cannon", 10, 20, "shield"))
    c = sh.combine(self.model(True), ["cannon", "ice-spirit", "the-log", "hog-rider"], 2, 11.0)
    self.assertEqual((c["action"], c["source"], c["shield"]["kind"]), ("wait", "shield", "wait_for"))
    idle = shield_after([])                          # inactive -> the model unchanged (Hog allowed)
    c = idle.combine(self.model(True), self.HAND, 7, 11.0)
    self.assertEqual((c["action"], c["card"], c["x"], c["y"], c["source"]), ("play", "hog-rider", 16, 17, "model"))
    self.assertEqual(idle.combine(self.model(False), self.HAND, 7, 11.0)["action"], "wait")

  def test_caller_legality_rule_turns_a_shield_play_into_pass(self):
    sh = shield_after(self.PUSH)
    never = lambda card: [[False] * 18 for _ in range(32)]
    c = sh.combine(self.model(True), self.HAND, 7, 11.0, legal=never)
    self.assertEqual((c["source"], c["card"], c["shield"]["kind"]), ("model", "hog-rider", "pass"))

  def test_fill_in_only(self):
    sh = shield_after(self.PUSH, fill_in_only=True)
    c = sh.combine(self.model(True), self.HAND, 7, 11.0)               # a model play is kept as it is
    self.assertEqual((c["card"], c["x"], c["y"], c["source"]), ("hog-rider", 16, 17, "model"))
    c = sh.combine(self.model(False), self.HAND, 7, 11.0)              # the model waits -> the shield acts
    self.assertEqual((c["action"], c["card"], c["source"]), ("play", "cannon", "shield"))

  def test_placement_only(self):
    sh = shield_after(self.PUSH, placement_only=True)
    c = sh.combine(self.model(True, "musketeer", 9, 30), self.HAND, 7, 11.0)   # same card, the shield's cell
    self.assertEqual((c["action"], c["card"], c["source"]), ("play", "musketeer", "shield_place"))
    self.assertTrue(ts.is_placeable("musketeer", c["x"], c["y"]) and 9 <= c["x"] <= 12 and 22 <= c["y"] <= 28)
    c = sh.combine(self.model(True), self.HAND, 7, 11.0)               # the Hog is never relocated
    self.assertEqual((c["card"], c["x"], c["y"], c["source"]), ("hog-rider", 16, 17, "model"))
    c = sh.combine(self.model(False), self.HAND, 7, 11.0)              # no forced plays
    self.assertEqual(c["action"], "wait")
    c = sh.combine(self.model(True, "skeletons", 9, 30), self.HAND, 0, 11.0)   # no elixir rule of its own
    self.assertEqual((c["card"], c["source"]), ("skeletons", "shield_place"))
    idle = shield_after([], placement_only=True)                       # no threat -> the model's own cell
    c = idle.combine(self.model(True, "musketeer", 9, 31), self.HAND, 7, 11.0)
    self.assertEqual((c["x"], c["y"], c["source"]), (9, 31, "model"))

  def test_placement_only_with_forced_play(self):
    sh = shield_after(self.PUSH, placement_only=True, force_min_value=9)
    c = sh.combine(self.model(False), self.HAND, 7, 11.0)              # value 9 >= 9 and the model waits
    self.assertEqual((c["action"], c["card"], c["source"]), ("play", "cannon", "shield"))
    sh = shield_after([("dark-prince", 14.0, 20.0)], placement_only=True, force_min_value=9)
    self.assertEqual(sh.combine(self.model(False), self.HAND, 7, 11.0)["action"], "wait")      # value 4 < 9

  def test_force_card(self):
    d = ts.decide(self.PUSH, self.HAND, 7, force_card="skeletons")
    self.assertEqual((d["kind"], d["card"], d["reason"]), ("play", "skeletons", "placement_only"))
    self.assertTrue(ts.is_placeable("skeletons", d["x"], d["y"]))
    for card in ("hog-rider", "fireball", "the-log", "ice-golem"):     # not relocatable / not in the hand
      self.assertEqual(ts.decide(self.PUSH, self.HAND, 7, force_card=card)["kind"], "pass", card)
    self.assertEqual(ts.decide([], self.HAND, 7, force_card="skeletons")["kind"], "inactive")

  def test_trigger_value_options(self):
    small = [("dark-prince", 14.0, 24.0)]                              # value 4, next to our right tower
    self.assertEqual(shield_after(small).decide(self.HAND, 7)["kind"], "play")
    self.assertEqual(shield_after(small, min_value=6.0, tower_radius=0.0).decide(self.HAND, 7)["kind"], "inactive")
    self.assertEqual(shield_after(self.PUSH, min_value=9.0, tower_radius=0.0).decide(self.HAND, 7)["kind"], "play")

if __name__ == "__main__":
  unittest.main()
