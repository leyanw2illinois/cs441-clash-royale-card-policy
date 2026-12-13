import copy
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from ios.policy_execution_rules import author_full_elixir_release, load_placement_prior, policy_position_decode
from ios.research_reactive_policy import extract_associations
from tests.test_training_camp_live import Captured, FakeClient, live


class ExecutionRuleTests(unittest.TestCase):
  def test_force9_is_explicit_and_preserves_default_and_candidate(self):
    candidate = {"slot": 2, "x": 3, "y": 22, "delay": 7}
    for elixir in (9, 10):
      effective, proof = author_full_elixir_release(candidate, elixir, enabled=True, minimum_elixir=9)
      self.assertEqual(effective["delay"], 0)
      self.assertEqual([effective[k] for k in ("slot", "x", "y")], [2, 3, 22])
      self.assertEqual(proof["variant"], "user_opt_in_force9")
    self.assertEqual(candidate["delay"], 7)
    for elixir in (8, 9.5, 11, True, "9", float("nan")):
      effective, _ = author_full_elixir_release(candidate, elixir, enabled=True, minimum_elixir=9)
      self.assertEqual(effective, candidate)
    self.assertEqual(author_full_elixir_release(candidate, 9, enabled=True)[0], candidate)
    self.assertEqual(author_full_elixir_release(candidate, 9, minimum_elixir=9)[0], candidate)

  def test_full_elixir_preserves_card_and_xy_and_records_original_delay_confidence(self):
    candidate = {"slot": 2, "x": 3, "y": 22, "delay": 7,
                 "confidence": {"slot": .6, "delay": .2}}
    before = copy.deepcopy(candidate)
    effective, proof = author_full_elixir_release(candidate, 10, enabled=True)
    self.assertEqual(candidate, before)
    self.assertEqual([effective[key] for key in ("slot", "x", "y", "delay")], [2, 3, 22, 0])
    self.assertTrue(proof["applied"])
    self.assertEqual(proof["predicted_delay"], 7)
    self.assertNotIn("delay", effective["confidence"])
    self.assertEqual(effective["execution_rule"]["predicted_delay_confidence"], .2)

  def test_disabled_nonfull_and_invalid_values_never_override(self):
    for enabled, elixir, delay in ((False,10,7),("yes",10,7),(True,9,7),(True,True,7),
                                  (True,"10",7),(True,float("nan"),7),
                                  (True,10,2),(True,10,True),(True,10,21)):
      with self.subTest(enabled=enabled,elixir=elixir,delay=delay):
        candidate = {"slot": 1, "x": 3, "y": 22, "delay": delay}
        effective, proof = author_full_elixir_release(candidate, elixir, enabled=enabled)
        self.assertEqual(effective, candidate)
        self.assertFalse(proof["applied"])

  def run_mock_loop(self, *, enabled=True, x=3, y=22, elixir=10, stale=False, threshold=10):
    candidate = {"slot": 1, "x": x, "y": y, "delay": 7}
    frame = Captured(1)
    tick = live.PerceptionTick(frame,
      {"time": 10,"cards":["cannon","musketeer","the-log","hog-rider","ice-golem"],"elixir":elixir},
      {},{},0,10,1,1)
    def suggest():
      if stale:
        frame.captured_monotonic -= 3
      return copy.deepcopy(candidate)
    runtime = types.SimpleNamespace(
      append_observation=lambda tick: types.SimpleNamespace(previous_action={"card_id":0,"xy":None}),
      suggest=suggest)
    guard = types.SimpleNamespace(validate=lambda frame,timer:{"ratio":"2.16"},result_overlay_score=lambda image:1)
    with tempfile.TemporaryDirectory() as directory:
      loop = live.ResidentBattleLoop(client=FakeClient(),source=types.SimpleNamespace(read_fresh=lambda:Captured(2)),
        runtime=runtime,feedback=None,guard=guard,modal_receipt_sha256="a"*64,episode_receipt_sha256="b"*64,
        output_dir=Path(directory),max_actions=1,max_seconds=5,decision_stride=1,allow_full_arena=False,
        minimum_action_interval=0,author_full_elixir_release=enabled,elixir_release_threshold=threshold)
      def execute(pending,tick,gate):
        loop.actions += 1
        return {"event":"action_executed","action":pending.action}
      loop._execute = mock.Mock(side_effect=execute)
      result = loop.run(tick)
      row = json.loads(loop.events_path.read_text().splitlines()[0])
      calls = loop._execute.call_count
    return result,row,calls

  def test_opt_in_releases_current_frame_without_changing_raw_model_output(self):
    result,row,calls = self.run_mock_loop()
    self.assertEqual(calls,1)
    self.assertEqual(result["actions"],1)
    self.assertEqual(row["raw_candidate"]["delay"],7)
    self.assertEqual(row["effective_candidate"]["delay"],0)
    self.assertTrue(row["execution_rule"]["applied"])

  def test_disabled_rule_keeps_existing_wait_bound(self):
    _,row,calls = self.run_mock_loop(enabled=False)
    self.assertEqual(calls,0)
    self.assertEqual(row["candidate_rejected"],"delay_above_live_bound")

  def test_live_force9_threshold_and_other_gates(self):
    _, row, calls = self.run_mock_loop(elixir=9, threshold=9)
    self.assertEqual(calls, 1)
    self.assertEqual(row["execution_rule"]["minimum_elixir"], 9)
    for values in ({"y":4}, {"stale":True}, {"elixir":0}):
      _, _, calls = self.run_mock_loop(threshold=9, **values)
      self.assertEqual(calls, 0)

  def test_rule_cannot_bypass_own_half_freshness_or_affordability_gates(self):
    for values,reason in (({"y":4},"outside_configured_own_half"),
                          ({"stale":True},"decision_frame_stale_after_policy"),
                          ({"elixir":0},"insufficient_elixir")):
      with self.subTest(values=values):
        _,row,calls=self.run_mock_loop(**values)
        self.assertEqual(calls,0)
        self.assertEqual(row["candidate_rejected"],reason)


def spatial(px_mass, py_mass):
  px, py = [0.0] * 18, [0.0] * 32
  for index, value in px_mass.items():
    px[index] = value
  for index, value in py_mass.items():
    py[index] = value
  return {"x_probabilities": px, "y_probabilities": py}


class PositionDecodeTests(unittest.TestCase):
  # x: single most likely column 3, but more mass around 11; y: the river (15, 16) holds most mass
  STATS = spatial({3: .30, 10: .25, 11: .25, 12: .20}, {15: .50, 16: .30, 18: .20})

  def candidate(self, stats=None):
    return {"slot": 1, "x": 3, "y": 15, "delay": 7, "safe_own_half": False,
            "spatial_statistics": copy.deepcopy(stats or self.STATS)}

  def test_argmax_mode_is_identity(self):
    candidate = self.candidate()
    effective, proof = policy_position_decode(candidate, "argmax")
    self.assertEqual(effective, candidate)
    self.assertFalse(proof["changed"])

  def test_window_picks_window_mass_and_only_legal_rows(self):
    candidate = self.candidate()
    before = copy.deepcopy(candidate)
    effective, proof = policy_position_decode(candidate, "window1_legal", own_half_only=True, min_own_y=17)
    self.assertEqual((effective["x"], effective["y"]), (11, 17))
    self.assertEqual((proof["argmax_x"], proof["argmax_y"]), (3, 15))
    self.assertTrue(proof["changed"])
    self.assertEqual([effective[k] for k in ("slot", "delay")], [1, 7])
    self.assertEqual(candidate, before)
    free, _ = policy_position_decode(candidate, "window1_legal", own_half_only=False)
    self.assertEqual(free["y"], 15)   # windows at 15 and 16 tie (0.8); the higher own probability wins

  def test_one_hot_head_keeps_its_cell(self):
    effective, proof = policy_position_decode(
      self.candidate(spatial({4: 1.0}, {20: 1.0})) | {"x": 4, "y": 20}, "window1_legal")
    self.assertEqual((effective["x"], effective["y"]), (4, 20))
    self.assertFalse(proof["changed"])

  def test_malformed_inputs_raise(self):
    for bad in ({"slot": 1, "x": 3, "y": 20, "delay": 0},
                self.candidate(spatial({}, {})) | {"spatial_statistics": {"x_probabilities": [1.0],
                                                                          "y_probabilities": [1.0] * 32}},
                self.candidate(spatial({3: float("nan")}, {20: 1.0}))):
      with self.subTest(bad=bad), self.assertRaises(ValueError):
        policy_position_decode(bad, "window1_legal")
    with self.assertRaises(ValueError):
      policy_position_decode(self.candidate(), "nearest")

  def run_loop(self, position_decode, elixir=10):
    frame = Captured(1)
    tick = live.PerceptionTick(frame,
      {"time": 10, "cards": ["cannon", "musketeer", "the-log", "hog-rider", "ice-golem"], "elixir": elixir},
      {}, {}, 0, 10, 1, 1)
    runtime = types.SimpleNamespace(
      append_observation=lambda tick: types.SimpleNamespace(previous_action={"card_id": 0, "xy": None}),
      suggest=lambda: self.candidate())
    guard = types.SimpleNamespace(validate=lambda frame, timer: {"ratio": "2.16"}, result_overlay_score=lambda image: 1)
    executed = []
    with tempfile.TemporaryDirectory() as directory:
      loop = live.ResidentBattleLoop(client=FakeClient(), source=types.SimpleNamespace(read_fresh=lambda: Captured(2)),
        runtime=runtime, feedback=None, guard=guard, modal_receipt_sha256="a" * 64, episode_receipt_sha256="b" * 64,
        output_dir=Path(directory), max_actions=1, max_seconds=5, decision_stride=1, allow_full_arena=False,
        minimum_action_interval=0, author_full_elixir_release=True, position_decode=position_decode)
      def execute(pending, tick, gate):
        loop.actions += 1
        executed.append(dict(pending.action))
        return {"event": "action_executed", "action": pending.action}
      loop._execute = mock.Mock(side_effect=execute)
      loop.run(tick)
      row = json.loads(loop.events_path.read_text().splitlines()[0])
    return row, executed

  def test_live_default_still_rejects_river_cell(self):
    row, executed = self.run_loop("argmax")
    self.assertEqual(executed, [])
    self.assertEqual(row["candidate_rejected"], "outside_configured_own_half")
    self.assertNotIn("position_decode", row)

  def test_live_opt_in_places_on_decoded_legal_cell_and_keeps_gates(self):
    row, executed = self.run_loop("window1_legal")
    self.assertEqual(len(executed), 1)
    self.assertEqual((executed[0]["x"], executed[0]["y"], executed[0]["slot"]), (11, 17, 1))
    self.assertEqual((row["raw_candidate"]["x"], row["raw_candidate"]["y"]), (3, 15))
    self.assertTrue(row["position_decode"]["changed"])
    row, executed = self.run_loop("window1_legal", elixir=0)
    self.assertEqual(executed, [])
    self.assertEqual(row["candidate_rejected"], "insufficient_elixir")

  def test_unknown_live_mode_is_refused(self):
    with self.assertRaises(ValueError):
      live.ResidentBattleLoop(client=None, source=None, runtime=None, feedback=None, guard=None,
        modal_receipt_sha256="a" * 64, episode_receipt_sha256="b" * 64, output_dir=Path("."), max_actions=1,
        max_seconds=5, decision_stride=1, allow_full_arena=False, position_decode="window2")

  @staticmethod
  def prior(card, peaks):
    import numpy as np
    q = np.full((32, 18), 1e-3)
    for (x, y), weight in peaks.items():
      q[y, x] = weight
    return {card: q / q.sum()}

  def test_card_prior_moves_to_the_cards_usual_legal_cell(self):
    # legal rows (y >= 17) carry mass only on y = 18; x = 3 is the model's top column but the
    # prior says this card goes to column 12 -> (12, 18); window1_legal would give (11, 17)
    candidate = self.candidate()
    before = copy.deepcopy(candidate)
    effective, proof = policy_position_decode(candidate, "card_prior_legal", own_half_only=True, min_own_y=17,
                                              card="skeletons-evolution",
                                              placement_prior=self.prior("skeletons", {(12, 18): .05}))
    self.assertEqual((effective["x"], effective["y"]), (12, 18))
    self.assertEqual((proof["card"], proof["prior_beta"], proof["changed"]), ("skeletons", 2.0, True))
    self.assertNotIn("fallback", proof)
    self.assertEqual([effective[k] for k in ("slot", "delay")], [1, 7])
    self.assertEqual(candidate, before)

  def test_card_prior_falls_back_to_window1_legal(self):
    prior = self.prior("hog-rider", {(12, 18): .05})
    effective, proof = policy_position_decode(self.candidate(), "card_prior_legal", card="zap",
                                              placement_prior=prior)
    self.assertEqual((effective["x"], effective["y"]), (11, 17))
    self.assertIn("card not in", proof["fallback"])
    river_only = self.candidate(spatial({3: .3, 11: .7}, {15: .6, 16: .4}))
    effective, proof = policy_position_decode(river_only, "card_prior_legal", card="hog-rider",
                                              placement_prior=prior)
    self.assertEqual((effective["x"], effective["y"]), (11, 17))
    self.assertIn("no probability", proof["fallback"])

  def test_card_prior_enemy_half_only_when_allowed(self):
    stats = spatial({3: .5, 14: .5}, {9: .6, 20: .4})
    prior = self.prior("fireball", {(14, 9): .05})
    free, _ = policy_position_decode(self.candidate(stats), "card_prior_legal", own_half_only=False,
                                     card="fireball", placement_prior=prior)
    self.assertEqual((free["x"], free["y"]), (14, 9))
    own, _ = policy_position_decode(self.candidate(stats), "card_prior_legal", own_half_only=True,
                                    card="fireball", placement_prior=prior)
    self.assertGreaterEqual(own["y"], 17)

  def test_card_prior_bad_inputs_raise(self):
    prior = self.prior("hog-rider", {(12, 18): .05})
    with self.assertRaises(ValueError):
      policy_position_decode(self.candidate(), "card_prior_legal", card="hog-rider")
    for beta in (0, -1, 6, float("nan"), True):
      with self.subTest(beta=beta), self.assertRaises(ValueError):
        policy_position_decode(self.candidate(), "card_prior_legal", card="hog-rider", placement_prior=prior,
                               prior_beta=beta)
    with tempfile.TemporaryDirectory() as directory:
      bad = Path(directory) / "prior.json"
      bad.write_text(json.dumps({"cards": {"hog-rider": [[0.0] * 18] * 32}}))
      with self.assertRaises(ValueError):
        load_placement_prior(bad)

  def test_shipped_prior_is_top_ladder_hog_26_in_kataCR_frame(self):
    import numpy as np
    prior = load_placement_prior()
    self.assertEqual(sorted(prior), ["cannon", "fireball", "hog-rider", "ice-golem", "ice-spirit", "musketeer",
                                     "skeletons", "the-log"])
    for card, table in prior.items():
      self.assertEqual(table.shape, (32, 18))
      self.assertAlmostEqual(float(table.sum()), 1.0, places=6)
    y, x = np.unravel_index(int(prior["hog-rider"].argmax()), (32, 18))
    self.assertEqual(y, 17)              # Hog Rider goes on our side of a bridge
    self.assertIn(x, (1, 16))
    y, x = np.unravel_index(int(prior["fireball"].argmax()), (32, 18))
    self.assertLess(y, 15)               # Fireball lands on the enemy half

  def test_live_card_prior_opt_in_places_legally_and_keeps_gates(self):
    row, executed = self.run_loop("card_prior_legal")
    self.assertEqual(len(executed), 1)
    self.assertEqual((executed[0]["y"], executed[0]["slot"]), (18, 1))   # only legal row with mass
    self.assertEqual((row["position_decode"]["mode"], row["position_decode"]["card"]),
                     ("card_prior_legal", "musketeer"))
    row, executed = self.run_loop("card_prior_legal", elixir=0)
    self.assertEqual(executed, [])
    self.assertEqual(row["candidate_rejected"], "insufficient_elixir")
    with self.assertRaises(ValueError):
      live.ResidentBattleLoop(client=None, source=None, runtime=None, feedback=None, guard=None,
        modal_receipt_sha256="a" * 64, episode_receipt_sha256="b" * 64, output_dir=Path("."), max_actions=1,
        max_seconds=5, decision_stride=1, allow_full_arena=False, position_decode="card_prior_legal",
        placement_prior_beta=0.0)


class AssociationTests(unittest.TestCase):
  def fixture(self):
    return {"battle_tag":"sample", "team_deck":["cannon-ev1","musketeer-hero","ice-golem",
      "the-log","hog-rider","skeletons","ice-spirit","fireball","tower-princess"],
      "events":[{"side":"opponent","card":"hog-rider","t_sec":5,"x":2000,"y":1000},
                {"side":"team","card":"cannon","t_sec":6,"x":3000,"y":18000},
                {"side":"opponent","card":"bats","t_sec":7,"x":16000,"y":1000}]}

  def test_targets_use_only_past_events_and_do_not_fabricate_missing_state(self):
    rows=extract_associations(self.fixture(),"development.json")
    self.assertEqual(len(rows),1)
    self.assertEqual(rows[0]["input"]["enemy_card"],"hog-rider")
    self.assertEqual(rows[0]["target"]["gap_seconds"],1)
    for key in ("hand","elixir","unit_trajectories","counterplay_success"):
      self.assertIsNone(rows[0][key])
    self.assertTrue(rows[0]["ordinary_card_equivalence_unproven"])

  def test_ability_same_timestamp_and_outside_window_are_not_responses(self):
    for enemy_time,ability in ((6,False),(-4,False),(5,True)):
      data=self.fixture()
      data["events"][0].update(t_sec=enemy_time,is_ability=ability)
      self.assertEqual(extract_associations(data,"dev.json"),[])

  def test_unknown_or_other_deck_not_guessed_compatible_from_observed_cards(self):
    data=self.fixture()
    del data["team_deck"]
    self.assertEqual(extract_associations(data,"dev.json"),[])
    data["team_deck"]=["hog-rider"]*8
    self.assertEqual(extract_associations(data,"dev.json"),[])


if __name__ == "__main__":
  unittest.main()
