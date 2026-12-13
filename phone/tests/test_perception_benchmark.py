import sys
import unittest
from pathlib import Path

IOS = Path(__file__).resolve().parents[1] / "ios"
sys.path.insert(0, str(IOS))

import perception_metrics as M  # noqa: E402
import perception_truth as T  # noqa: E402


class ElixirSimulationTest(unittest.TestCase):
  def test_regenerates_caps_and_pays(self):
    walls = [0.0, 2.8, 5.6, 30.0, 30.1]
    plays = [T.Play("team", "hog-rider", 30.05, 30.05, (3, 17))]
    sim = T.simulate_elixir(plays, 0.0, walls, start_elixir=6.0)
    self.assertAlmostEqual(sim[0], 6.0)
    self.assertAlmostEqual(sim[1], 7.0)
    self.assertAlmostEqual(sim[2], 8.0)
    self.assertAlmostEqual(sim[3], 10.0)            # capped
    self.assertAlmostEqual(sim[4], 6.0 + 0.05 / 2.8, places=6)

  def test_double_elixir_after_two_minutes(self):
    sim = T.simulate_elixir([T.Play("team", "musketeer", 119.0, 119.0, None),
                             T.Play("team", "fireball", 119.5, 119.5, None)], 0.0, [119.6, 121.0], start_elixir=6.0)
    # capped at 10 by 119 s; -4 at 119.0, +0.5/2.8, -4 at 119.5
    self.assertAlmostEqual(sim[0], 2.0 + 0.6 / 2.8, places=6)
    self.assertAlmostEqual(sim[1], 2.0 + 1.0 / 2.8 + 1.0 / 1.4, places=6)

  def test_triple_elixir_from_four_minutes(self):
    plays = [T.Play("team", "hog-rider", 239.0, 239.0, None), T.Play("team", "fireball", 239.0, 239.0, None),
             T.Play("team", "musketeer", 239.0, 239.0, None)]
    sim = T.simulate_elixir(plays, 0.0, [239.0, 241.0], start_elixir=6.0)
    self.assertAlmostEqual(sim[0], 0.0)
    self.assertAlmostEqual(sim[1], 1.0 / 1.4 + 1.0 * 3 / 2.8, places=6)

  def test_opponent_plays_do_not_cost(self):
    sim = T.simulate_elixir([], 0.0, [1.4], start_elixir=6.0)
    self.assertAlmostEqual(sim[0], 6.5)


class PhaseTest(unittest.TestCase):
  def test_phases(self):
    plays = [10.0, 20.0]
    self.assertEqual(T.play_phase(5.0, plays), "steady")
    self.assertEqual(T.play_phase(8.5, plays), "held")
    self.assertEqual(T.play_phase(10.5, plays), "refill")
    self.assertEqual(T.play_phase(12.0, plays), "steady")


HAND = ["fireball", "hog-rider", "the-log", "cannon", "skeletons"]


def frame(wall, accepted, cards=None, raw=None, truth=HAND, phase="steady", reason=None):
  return {"wall": wall, "accepted": accepted, "cards": cards, "slot_argmax": raw or list(cards or HAND),
          "truth": truth, "phase": phase, "reason": reason or ("accepted" if accepted else "raw_empty_card")}


class HandMetricTest(unittest.TestCase):
  def test_false_accept_and_empty(self):
    wrong = ["fireball", "hog-rider", "the-log", "cannon", "ice-spirit"]
    frames = [frame(0, True, HAND), frame(1, True, wrong),
              frame(2, False, raw=["fireball", "hog-rider", "empty", "cannon", "skeletons"]),
              frame(3, False, raw=["fireball", "hog-rider", "hog-rider", "cannon", "skeletons"], reason="x")]
    m = M.hand_metrics(frames)
    s = m["steady"]
    self.assertEqual(s["frames"], 4)
    self.assertEqual(s["accept_rate"], 0.5)
    self.assertEqual(s["false_accept_hand"], 1)
    self.assertEqual(s["false_accept_rate_of_accepted"], 0.5)
    self.assertEqual(s["raw_empty_frame_rate"], 0.25)
    self.assertEqual(s["raw_duplicate_rate"], 0.25)

  def test_absent_bar_and_transition_alternatives(self):
    post = ["the-log", "hog-rider", "fireball", "cannon", "skeletons"]
    frames = [frame(0, False, raw=["empty"] * 5),
              dict(frame(1, True, post, phase="held"), truth_alt=[post]),
              dict(frame(2, True, ["ice-spirit"] + HAND[1:3] + ["musketeer", "skeletons"], phase="held"), truth_alt=[post])]
    m = M.hand_metrics(frames)
    self.assertEqual(m["steady"]["hand_bar_absent"], 1)
    self.assertIsNone(m["steady"]["raw_empty_frame_rate"])
    self.assertEqual(m["held"]["false_accept_hand"], 1)

  def test_recovery_after_play(self):
    frames = [frame(10.2, False), frame(10.6, False), frame(11.0, True, HAND), frame(12.0, True, HAND)]
    r = M.recovery_after_plays(frames, [10.0, 30.0])
    self.assertEqual(r["recovered"], 1)
    self.assertEqual(r["censored"], 1)
    self.assertAlmostEqual(r["p50"], 1.0)


IDX = {0: "king-tower", 1: "queen-tower", 2: "hog-rider", 3: "giant", 4: "skeleton", 5: "bar"}


class UnitMetricTest(unittest.TestCase):
  def test_deploy_recall_and_side(self):
    events = [{"side": "team", "card": "hog-rider", "wall": 10.0, "cell": (3, 17)},
              {"side": "opponent", "card": "giant", "wall": 20.0, "cell": (14, 14)}]
    T.CARD_UNITS.setdefault("giant", ("giant",))
    frames = [{"wall": 10.4, "units": [{"cls": 2, "bel": 1, "xy": [3.2, 17.5]}]},
              {"wall": 10.8, "units": [{"cls": 2, "bel": 0, "xy": [3.0, 16.0]}]},
              {"wall": 20.5, "units": [{"cls": 2, "bel": 1, "xy": [14.0, 14.0]}]}]
    m = M.deploy_event_metrics(events, frames, IDX)
    self.assertEqual(m["team"]["class_and_side_recall"], 1.0)
    self.assertEqual(m["team"]["side_accuracy_of_class_matched_obs"], 0.5)
    self.assertEqual(m["opponent"]["near_any_recall"], 1.0)
    self.assertEqual(m["opponent"]["class_recall"], 0.0)
    self.assertEqual(m["confusion_expected_vs_most_common_near"]["giant"], {"hog-rider": 1})

  def test_deck_consistency(self):
    frames = [{"wall": 1, "units": [{"cls": 2, "bel": 0, "xy": [1, 1]}, {"cls": 2, "bel": 1, "xy": [1, 1]},
                                    {"cls": 3, "bel": 0, "xy": [1, 1]}, {"cls": 0, "bel": 0, "xy": [1, 1]}]}]
    m = M.deck_consistency(frames, IDX, ["hog-rider", "skeletons"], ["giant"])
    self.assertEqual(m["side0_units"], 2)
    self.assertEqual(m["side0_implausible_rate"], 0.5)
    self.assertEqual(m["deck_identifiable_units"], 3)
    self.assertAlmostEqual(m["side_accuracy_on_deck_identifiable_units"], 1 / 3, places=3)
    self.assertEqual(m["our_only_units_seen_as_opponent_rate"], 0.5)

  def test_track_stability(self):
    frames = [{"segment": "a", "raw_boxes": [[0, 0, 1, 1, 7, .9, 2, 0]]},
              {"segment": "a", "raw_boxes": [[0, 0, 1, 1, 7, .9, 3, 0]]},
              {"segment": "a", "raw_boxes": [[0, 0, 1, 1, 7, .9, 2, 1], [0, 0, 1, 1, 8, .9, 5, 0]]}]
    m = M.track_stability(frames, IDX)
    self.assertEqual(m["tracks"], 1)
    self.assertEqual(m["tracks_changing_class"], 1)
    self.assertEqual(m["tracks_changing_side"], 1)


class ElixirTimerMetricTest(unittest.TestCase):
  def test_tolerant_elixir_and_timer(self):
    frames = [{"wall": 0, "game_time": 10, "elixir": 7, "sim": [6.9, 6.95, 7.0, 7.05, 7.1]},
              {"wall": 1, "game_time": 10, "elixir": 5, "sim": [7.5] * 5},
              {"wall": 2, "game_time": 130, "elixir": None, "sim": [3] * 5}]
    m = M.elixir_metrics(frames)
    self.assertEqual(m["single"]["consistent_rate"], 0.5)
    self.assertEqual(m["single"]["gross_error_rate(>=2)"], 0.5)
    self.assertEqual(m["double"]["unreadable_rate"], 1.0)
    t = M.timer_metrics([{"wall": 0, "time": 10, "expected": 10.4}, {"wall": 1, "time": 30, "expected": 12.0},
                         {"wall": 2, "time": None, "expected": 1.0}])
    self.assertEqual(t["correct_rate(<=1s)"], 0.5)
    self.assertEqual(t["wrong_rate(>2s)"], 0.5)


class LiveRunMetricTest(unittest.TestCase):
  def test_tail_skips_are_separated(self):
    events = [{"event": "frame_skipped", "card_correction": {"reason": "raw_empty_card"}},
              {"event": "decision_tick", "card_correction": {"reason": "accepted"}, "opponent_perception": {
                "raw_detections": [{"name": "hog-rider", "track_id": 3}, {"name": "giant", "track_id": 4}]}},
              {"event": "frame_skipped", "card_correction": {"reason": "raw_empty_card"}},
              {"event": "frame_skipped", "card_correction": {"reason": "raw_empty_card"}}]
    log = ("Warning(action): wrong detection, two same card cannon in ['cannon', 'cannon', 'cannon', 'cannon', 'cannon'], skip it\n"
           "Warning(state): (time=3) Find id=4 has wrong bel=1, change to 0\n")
    m = M.live_run_metrics(events, log, {"hog-rider"})
    self.assertEqual(m["skipped"], {"after_last_decision:raw_empty_card": 2, "during_battle:raw_empty_card": 1})
    self.assertEqual(m["skipped_during_battle_rate"], 0.25)
    self.assertEqual(m["our_deck_classes_as_opponent_raw_boxes"], {"hog-rider": 1})
    self.assertEqual(m["log_warnings"]["duplicate_card_is_corrector_sentinel"], 1)
    self.assertEqual(m["log_warnings"]["author_bel_correction"], 1)


class BotIntervalTruthTest(unittest.TestCase):
  def test_majority_per_interval_and_transition_alternatives(self):
    import perception_benchmark as B
    pre = ["fireball", "hog-rider", "the-log", "cannon", "skeletons"]
    post = ["ice-golem", "hog-rider", "the-log", "cannon", "fireball"]
    rows = [frame(t, True, pre) for t in (0.0, 1.0, 2.0)] + [frame(2.5, True, post)]   # 2.5: misread/early
    rows += [frame(t, True, post) for t in (5.0, 6.0, 7.0)] + [frame(6.5, True, pre)]
    plays = [T.BotPlay(2.0, 3.0, 4.5, "cannon", 4, (3, 20))]
    framed = {f["wall"]: f for f in B.b_hand_frames(rows, plays, 0.0, 8.0)}
    self.assertEqual(framed[1.0]["truth"], pre)
    self.assertEqual(framed[2.5]["phase"], "held")
    self.assertEqual(framed[2.5]["truth_alt"], [post])
    self.assertEqual(framed[6.0]["truth"], post)
    m = M.hand_metrics(list(framed.values()))
    self.assertEqual(m["held"]["false_accept_hand"], 0)     # early post-play read is fine
    self.assertEqual(m["steady"]["false_accept_hand"], 1)   # 6.5 s: stale pre-play hand


class SplitTest(unittest.TestCase):
  def test_fixed_holdout(self):
    holdout = sorted(k for k, v in T.U_GAMES.items() if v[0] == "holdout")
    self.assertEqual(holdout, ["00YYYY9R99J0_chinoantraxzzz", "08PY92C2CQGP_Nicolas"])
    self.assertEqual([k for k, v in T.L_RUNS.items() if v == "holdout"], ["training_camp_live_20261108_ft5_on"])

  def test_card_names(self):
    self.assertEqual(T.base_card("ice-spirit-ev1"), "ice-spirit")
    self.assertEqual(T.base_card("mini-pekka-hero"), "mini-pekka")
    self.assertIn("skeleton", T.deck_units(["skeletons-ev1"]))


if __name__ == "__main__":
  unittest.main()
