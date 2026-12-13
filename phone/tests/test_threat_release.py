import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ios"))
import threat_release as R  # noqa: E402


def enemy(name, x, y, **kw):
  return {"name": name, "side": "opponent", "is_tower": False, "xy_cell": [x, y], **kw}


def cand(x, y, delay=12, p_play=0.3):
  probs = [p_play / 9] * 9 + [(1 - p_play) / 12] * 12
  px = [0.0] * 18
  py = [0.0] * 32
  px[x], py[y] = 0.6, 0.6
  px[3], py[22] = 0.3, 0.3          # second choice: left lane, in front of the tower
  return {"slot": 2, "x": x, "y": y, "delay": delay, "delay_statistics": {"probabilities": probs},
          "spatial_statistics": {"x_probabilities": px, "y_probabilities": py}}


def threatened(rule, units, frames=2, t0=10.0, dt=0.5):
  for k in range(frames):
    rule.observe(units, t0 + k * dt)
  return t0 + (frames - 1) * dt


class ObserveTests(unittest.TestCase):
  def test_needs_persistent_enemy_troop_on_our_side(self):
    rule = R.ThreatRelease()
    rule.observe([enemy("dark-prince", 6.6, 19.5)], 0.0)
    self.assertEqual(rule.threatened_lanes(), [])            # one frame is not enough
    rule.observe([enemy("dark-prince", 6.7, 20.3)], 0.5)
    self.assertEqual(rule.threatened_lanes(), ["L"])
    rule.observe([], 1.0)
    self.assertEqual(rule.threatened_lanes(), [])

  def test_ignores_towers_spells_own_units_far_side_and_gaps(self):
    rule = R.ThreatRelease()
    units = [enemy("queen-tower", 3.5, 25.0, is_tower=True), enemy("fireball", 4, 20),
             {"name": "musketeer", "side": "ours", "xy_cell": [3, 22]}, enemy("giant", 3.5, 12.0)]
    threatened(rule, units, frames=3)
    self.assertEqual(rule.threatened_lanes(), [])
    rule.observe([enemy("hog-rider", 14.5, 18)], 0.0)
    rule.observe([enemy("hog-rider", 14.5, 21)], 5.0)          # 5 s apart: not consecutive
    self.assertEqual(rule.threatened_lanes(), [])

  def test_accepts_raw_state_units(self):
    rule = R.ThreatRelease(idx2unit={97: "night-witch"})
    threatened(rule, [{"cls": 97, "bel": 1, "xy": [14.0, 20.0]}])
    self.assertEqual(rule.threatened_lanes(), ["R"])


class ApplyTests(unittest.TestCase):
  def test_releases_the_models_own_defender_in_the_threatened_lane(self):
    rule = R.ThreatRelease()
    t = threatened(rule, [enemy("dark-prince", 6.6, 20.0)])
    c = cand(5, 23)
    out, proof = rule.apply(c, "musketeer", live_delay_bound=8, now=t)
    self.assertTrue(proof["applied"])
    self.assertEqual((out["delay"], out["x"], out["y"], out["slot"]), (0, 5, 23, 2))
    self.assertEqual(c["delay"], 12)                           # input not mutated
    self.assertEqual(proof["lane"], "L")

  def test_never_touches_attackers_spells_or_an_already_immediate_play(self):
    rule = R.ThreatRelease()
    t = threatened(rule, [enemy("dark-prince", 6.6, 20.0)])
    for card in ("hog-rider", "fireball", "the-log"):
      out, proof = rule.apply(cand(5, 23), card, live_delay_bound=8, now=t)
      self.assertFalse(proof["applied"])
      self.assertEqual(out["delay"], 12)
    _out, proof = rule.apply(cand(5, 23, delay=3), "musketeer", live_delay_bound=8, now=t)
    self.assertEqual(proof["reason"], "nothing_to_release")

  def test_cell_must_be_near_the_threat_in_its_lane(self):
    rule = R.ThreatRelease("timing", max_distance=8.0)
    t = threatened(rule, [enemy("dark-prince", 6.6, 20.0)])
    for cell in ((14, 23), (8, 31)):                            # other lane / deep behind the King Tower
      out, proof = rule.apply(cand(*cell), "musketeer", live_delay_bound=8, now=t)
      self.assertFalse(proof["applied"])
      self.assertEqual(proof["reason"], "cell_not_near_threat")

  def test_lane_mode_rereads_the_models_own_probabilities(self):
    rule = R.ThreatRelease("lane", max_distance=8.0)
    t = threatened(rule, [enemy("dark-prince", 6.6, 20.0)])
    out, proof = rule.apply(cand(8, 31), "musketeer", live_delay_bound=8, now=t)
    self.assertTrue(proof["applied"])
    # product of the model's own x / y marginals over legal cells near the
    # threat: x = 8 (its favourite x, still the left lane) with y = 22
    self.assertEqual((out["x"], out["y"]), (8, 22))
    self.assertEqual(proof["policy_cell"], [8, 31])
    self.assertGreaterEqual(out["y"], R.OWN_HALF_MIN_Y)

  def test_cooldown_and_probability_floor(self):
    rule = R.ThreatRelease(cooldown_s=4.0)
    t = threatened(rule, [enemy("dark-prince", 6.6, 20.0)])
    self.assertTrue(rule.apply(cand(5, 23), "skeletons", live_delay_bound=8, now=t)[1]["applied"])
    rule.observe([enemy("dark-prince", 6.6, 21.0)], t + 1.0)
    _o, proof = rule.apply(cand(5, 23), "ice-golem", live_delay_bound=8, now=t + 1.0)
    self.assertEqual(proof["reason"], "lane_cooldown")
    floor = R.ThreatRelease(min_p_play=0.2)
    t = threatened(floor, [enemy("dark-prince", 6.6, 20.0)])
    _o, proof = floor.apply(cand(5, 23, p_play=0.1), "musketeer", live_delay_bound=8, now=t)
    self.assertEqual(proof["reason"], "model_play_probability_below_floor")

  def test_no_release_when_already_defended_or_just_played(self):
    rule = R.ThreatRelease(defended_radius=4.0)
    ours = {"name": "skeleton", "side": "ours", "xy_cell": [6.0, 21.5]}
    t = threatened(rule, [enemy("dark-prince", 6.6, 20.0), ours])
    _o, proof = rule.apply(cand(5, 23), "musketeer", live_delay_bound=8, now=t)
    self.assertEqual(proof["reason"], "threat_already_defended")
    recent = R.ThreatRelease(recent_play_s=3.0)
    t = threatened(recent, [enemy("dark-prince", 6.6, 20.0)])
    recent.note_own_play("skeletons", (6, 22), t - 1.0)
    _o, proof = recent.apply(cand(5, 23), "musketeer", live_delay_bound=8, now=t)
    self.assertEqual(proof["reason"], "own_play_in_lane_recently")
    recent.note_own_play("hog-rider", (14, 17), t)               # other lane: no effect
    self.assertTrue(R.ThreatRelease(recent_play_s=3.0).defended_radius == 4.0)

  def test_bad_parameters_rejected(self):
    with self.assertRaises(ValueError):
      R.ThreatRelease("aggressive")
    with self.assertRaises(ValueError):
      R.ThreatRelease(min_p_play=1.5)


class LiveHookTests(unittest.TestCase):
  def test_runner_flag_default_off_and_hook(self):
    import training_camp_live as live
    self.assertIsNone(live.parse_args([]).threat_release)
    self.assertEqual(tuple(live.THREAT_RELEASE_CHOICES), tuple(R.MODES))
    hook = live.ResidentBattleLoop._threat_release
    current = types.SimpleNamespace(info={"elixir": 7}, captured=types.SimpleNamespace(captured_monotonic=11.0))
    c = cand(5, 23)
    # default: no rule -> candidate object returned unchanged, nothing logged
    loop = types.SimpleNamespace(runtime=types.SimpleNamespace(threat_rule=None), max_predicted_delay=8)
    row = {}
    self.assertIs(hook(loop, row, current, "musketeer", c, 4), c)
    self.assertEqual(row, {})
    rule = R.ThreatRelease()
    threatened(rule, [enemy("dark-prince", 6.6, 20.0)], t0=10.5)
    loop = types.SimpleNamespace(runtime=types.SimpleNamespace(threat_rule=rule), max_predicted_delay=8)
    row = {}
    out = hook(loop, row, current, "musketeer", c, 4)
    self.assertEqual(out["delay"], 0)
    self.assertTrue(row["threat_release"]["applied"])
    self.assertEqual(row["effective_candidate"]["delay"], 0)
    # gates that would reject anyway: not enough elixir / outside our half -> untouched
    poor = types.SimpleNamespace(info={"elixir": 2}, captured=current.captured)
    rule2 = R.ThreatRelease()
    threatened(rule2, [enemy("dark-prince", 6.6, 20.0)], t0=10.5)
    loop2 = types.SimpleNamespace(runtime=types.SimpleNamespace(threat_rule=rule2), max_predicted_delay=8)
    self.assertEqual(hook(loop2, {}, poor, "musketeer", c, 4)["delay"], 12)
    self.assertEqual(hook(loop2, {}, current, "musketeer", cand(5, 16), 4)["delay"], 12)
    # an error fails closed (model timing kept, logged)
    broken = types.SimpleNamespace(apply=lambda *a, **k: (_ for _ in ()).throw(ValueError("boom")))
    loop3 = types.SimpleNamespace(runtime=types.SimpleNamespace(threat_rule=broken), max_predicted_delay=8)
    row = {}
    self.assertEqual(hook(loop3, row, current, "musketeer", c, 4)["delay"], 12)
    self.assertIn("boom", row["threat_release"]["error"])


if __name__ == "__main__":
  unittest.main()
