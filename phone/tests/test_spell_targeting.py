import sys
import types
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ios"))
import spell_targeting as S  # noqa: E402

IDX = {0: "king-tower", 1: "queen-tower", 2: "musketeer", 3: "wizard", 4: "minion", 5: "goblin",
       6: "fireball", 7: "skeleton", 8: "hog-rider"}


def u(cls, bel, x, y):
  return {"cls": cls, "bel": bel, "xy": [float(x), float(y)]}


def feed(tracker, frames, dt=0.4, t0=100.0):
  for i, units in enumerate(frames):
    tracker.update(units, t0 + i * dt)
  return t0 + (len(frames) - 1) * dt


class TrackerTests(unittest.TestCase):
  def test_follows_a_walking_unit_and_keeps_sides_apart(self):
    tr = S.UnitTracker(idx2unit=IDX)
    frames = [[u(8, 1, 14.5, 8 + 0.8 * i), u(2, 0, 14.5, 9 + 0.8 * i)] for i in range(5)]
    feed(tr, frames)
    enemy = tr.current(1)
    self.assertEqual(len(enemy), 1)
    self.assertEqual(len(enemy[0].pts), 5)
    self.assertEqual(enemy[0].name, "hog-rider")
    self.assertEqual(len(tr.current(0)), 1)

  def test_ignores_towers_spells_and_drops_stale_tracks(self):
    tr = S.UnitTracker(idx2unit=IDX, max_gap_s=1.0)
    tr.update([u(1, 1, 3.5, 6.5), u(6, 1, 9, 9), u(2, 1, 5, 5), {"cls": None, "bel": 1, "xy": [1, 1]}], 0.0)
    self.assertEqual([t.name for t in tr.current(1)], ["musketeer"])
    tr.update([], 2.0)
    self.assertEqual(tr.tracks, {})

  def test_far_jump_starts_a_new_track(self):
    tr = S.UnitTracker(idx2unit=IDX)
    tr.update([u(2, 1, 3, 5)], 0.0)
    tr.update([u(2, 1, 15, 25)], 0.4)
    self.assertEqual(len(tr.tracks), 2)


class MotionTests(unittest.TestCase):
  def test_constant_velocity_recovered_and_capped(self):
    tr = S.Track(1, 1, pts=[(t, 14.5, 8 + 1.5 * t) for t in np.arange(0, 1.21, 0.4)])
    p, v = S.MotionModel(kind="cv").fit(tr)
    np.testing.assert_allclose(v, [0, 1.5], atol=1e-6)
    np.testing.assert_allclose(p, [14.5, 8 + 1.5 * 1.2], atol=1e-6)
    fast = S.Track(2, 1, pts=[(t, 2.0, 10 * t) for t in np.arange(0, 1.21, 0.4)])
    _p, v = S.MotionModel(kind="cv", max_speed=3.0).fit(fast)
    self.assertAlmostEqual(float(np.hypot(*v)), 3.0)
    # cv_cap stops extrapolating after cap_s
    m = S.MotionModel(kind="cv_cap", cap_s=2.0)
    np.testing.assert_allclose(m.predict(tr, 5.0), [14.5, 8 + 1.8 + 1.5 * 2.0], atol=1e-6)

  def test_short_history_is_static(self):
    tr = S.Track(1, 1, pts=[(0.0, 5, 5), (0.4, 5, 6)])
    _p, v = S.DEFAULT_MOTION.fit(tr)
    np.testing.assert_allclose(v, [0, 0])
    np.testing.assert_allclose(S.MotionModel(kind="static").predict(tr, 3.0), [5, 6])


def standing(tracker, units, n=4):
  """n frames of the same (stationary) units."""
  return feed(tracker, [units] * n)


class FireballTests(unittest.TestCase):
  def test_cluster_is_targeted_and_empty_board_refused(self):
    tr = S.UnitTracker(idx2unit=IDX)
    now = standing(tr, [u(2, 1, 4.4, 10.2), u(3, 1, 5.4, 10.2), u(7, 0, 4.4, 9.2)])
    d = S.decide("fireball", (14, 9), tr.current(1), [], now=now, tap_in_s=1.3, idx2unit=IDX)
    self.assertEqual(d.action, "move")
    self.assertLessEqual(abs(d.best_cell[0] + S.CELL_TO_XY[0] - 4.9), 1.5)
    self.assertLessEqual(abs(d.best_cell[1] + S.CELL_TO_XY[1] - 10.2), 1.5)
    self.assertGreaterEqual(d.best_value, S.FIREBALL.min_value)
    empty = S.UnitTracker(idx2unit=IDX)
    now = standing(empty, [u(7, 0, 4.4, 9.2)])
    d = S.decide("fireball", (14, 9), empty.current(1), [], now=now, idx2unit=IDX)
    self.assertEqual(d.action, "refuse")
    self.assertIsNone(d.cell)

  def test_policy_cell_kept_when_close_to_best(self):
    tr = S.UnitTracker(idx2unit=IDX)
    now = standing(tr, [u(2, 1, 4.4, 10.2), u(3, 1, 5.4, 10.2)])
    best = S.decide("fireball", (0, 0), tr.current(1), [], now=now, idx2unit=IDX).best_cell
    d = S.decide("fireball", best, tr.current(1), [], now=now, idx2unit=IDX)
    self.assertEqual((d.action, d.cell), ("keep", best))

  def test_moving_target_is_led(self):
    tr = S.UnitTracker(idx2unit=IDX)
    # a Wizard walking down the right lane at 1 tile/s
    feed(tr, [[u(3, 1, 14.4, 6.0 + 0.4 * i), u(2, 1, 15.4, 6.0 + 0.4 * i)] for i in range(5)])
    cells, values, n = S.cell_values("fireball", tr.current(1), [], now=101.6, tap_in_s=1.3, idx2unit=IDX)
    best = cells[int(np.argmax(values))]
    self.assertEqual(n, 2)
    self.assertGreater(best[1] + S.CELL_TO_XY[1], 7.6 + 1.5)   # ahead of where it is now

  def test_one_frame_flicker_is_not_a_target(self):
    tr = S.UnitTracker(idx2unit=IDX)
    tr.update([u(3, 1, 5, 10), u(2, 1, 5.5, 10)], 0.0)
    self.assertEqual(S.targets_from_tracks(tr.current(1), S.FIREBALL, S.DEFAULT_MOTION, 0.0), [])

  def test_king_tower_penalty_and_princess_chip(self):
    towers = [u(0, 1, *S.ENEMY_KING_XY), u(1, 1, 14.5, 6.5), u(1, 0, 3.5, 25.5)]
    terms = S.tower_terms(towers, S.FIREBALL, IDX)
    self.assertEqual(len(terms), 2)
    values = sorted(v for _p, v, _r in terms)
    self.assertLess(values[0], 0)
    self.assertAlmostEqual(values[1], 207 / 3052 * 10, places=3)

  def test_air_hit_by_fireball_not_by_log(self):
    tr = S.UnitTracker(idx2unit=IDX)
    standing(tr, [u(4, 1, 14.4, 12), u(4, 1, 15.4, 12)])
    self.assertEqual(len(S.targets_from_tracks(tr.current(1), S.FIREBALL, S.DEFAULT_MOTION, 101.2)), 2)
    self.assertEqual(S.targets_from_tracks(tr.current(1), S.THE_LOG, S.DEFAULT_MOTION, 101.2), [])


class LogTests(unittest.TestCase):
  def test_log_stays_on_our_half_and_hits_the_lane(self):
    tr = S.UnitTracker(idx2unit=IDX)
    # goblins standing at the right bridge
    now = standing(tr, [u(5, 1, 14.4, 14.2), u(5, 1, 15.0, 14.6), u(5, 1, 13.8, 14.4), u(2, 1, 14.4, 12.0)])
    d = S.decide("the-log", (3, 20), tr.current(1), [], now=now, tap_in_s=1.3, idx2unit=IDX, min_y=17)
    self.assertNotEqual(d.action, "refuse")
    self.assertGreaterEqual(d.cell[1], 17)
    self.assertLessEqual(abs(d.cell[0] + S.CELL_TO_XY[0] - 14.4), 1.5)
    # nothing in reach of a Log rolled from our half: units deep in the enemy back
    tr2 = S.UnitTracker(idx2unit=IDX)
    now = standing(tr2, [u(5, 1, 4.4, 1.0)])
    self.assertEqual(S.decide("the-log", (3, 20), tr2.current(1), [], now=now, idx2unit=IDX, min_y=17).action,
                     "refuse")


class LiveTests(unittest.TestCase):
  def test_live_wrapper(self):
    live = S.LiveSpellTargeting("log", idx2unit=IDX)
    self.assertTrue(live.applies("the-log"))
    self.assertFalse(live.applies("fireball"))
    with self.assertRaises(RuntimeError):
      live.decide("the-log", (14, 17), decision_monotonic=0.0, min_y=17)
    for i in range(4):
      live.observe([u(5, 1, 14.4, 14.2), u(5, 1, 15.0, 14.6), u(5, 1, 13.8, 14.4), u(1, 1, 14.5, 6.5)], 10 + 0.4 * i)
    self.assertEqual(len(live.towers), 1)
    d = live.decide("the-log", (14, 17), decision_monotonic=11.2 + 2.0, min_y=17)
    self.assertGreaterEqual(d.tap_in_s, 2.3)         # time already spent counts
    live.reset()
    self.assertIsNone(live.now)
    with self.assertRaises(ValueError):
      S.LiveSpellTargeting("rocket", idx2unit=IDX)

  def test_runner_flag_default_off_and_gate_hook(self):
    import training_camp_live as live
    self.assertIsNone(live.parse_args([]).spell_targeting)
    self.assertEqual(tuple(live.SPELL_TARGETING_CHOICES), tuple(S.CHOICES))
    hook = live.ResidentBattleLoop._spell_targeting_refuses
    cand = {"slot": 1, "x": 3, "y": 20, "delay": 0}
    # default: no rule -> no change, nothing logged
    loop = types.SimpleNamespace(runtime=types.SimpleNamespace(spell_rule=None), allow_full_arena=False)
    row = {}
    self.assertFalse(hook(loop, row, "the-log", cand))
    self.assertEqual(row, {})
    rule = S.LiveSpellTargeting("both", idx2unit=IDX)
    loop = types.SimpleNamespace(runtime=types.SimpleNamespace(spell_rule=rule), allow_full_arena=False)
    import time
    base = time.monotonic()           # the hook reads the real monotonic clock
    rule.observe([u(7, 0, 4, 25)], base - 3.0)
    row = {}
    self.assertTrue(hook(loop, row, "the-log", cand))            # nothing to hit -> refuse
    self.assertEqual(row["spell_targeting"]["action"], "refuse")
    row = {}
    self.assertFalse(hook(loop, row, "hog-rider", cand))         # other cards untouched
    self.assertEqual(row, {})
    for i in range(4):
      rule.observe([u(5, 1, 14.4, 14.2), u(5, 1, 15.0, 14.6), u(5, 1, 13.8, 14.4), u(2, 1, 14.4, 12.0)],
                   base - 1.6 + 0.4 * i)
    row = {}
    self.assertFalse(hook(loop, row, "the-log", cand))
    self.assertEqual(row["spell_targeting"]["action"], "move")
    self.assertGreaterEqual(row["spell_candidate"]["y"], live.MIN_LIVE_OWN_Y)
    self.assertEqual(row["spell_candidate"]["delay"], 0)
    self.assertEqual(cand["x"], 3)                                  # input not mutated
    # an aiming error fails closed (refuse + logged), never throws the spell
    broken = types.SimpleNamespace(applies=lambda card: True,
                                   decide=lambda *a, **k: (_ for _ in ()).throw(ValueError("boom")))
    loop = types.SimpleNamespace(runtime=types.SimpleNamespace(spell_rule=broken), allow_full_arena=False)
    row = {}
    self.assertTrue(hook(loop, row, "fireball", cand))
    self.assertEqual(row["spell_targeting"]["action"], "refuse")
    self.assertIn("boom", row["spell_targeting"]["error"])


if __name__ == "__main__":
  unittest.main()
