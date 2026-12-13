import math
import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ios"))
from observation_timeline import ObservationTimeline, TimelineRejected


HAND = ["cannon", "musketeer", "ice-golem", "fireball"]


class TestObservationTimeline(unittest.TestCase):
  def setUp(self):
    self.timeline = ObservationTimeline("training-a")

  def observe(self, frame=0, pts=1.0, captured=100.0, observed=100.1, **kwargs):
    return self.timeline.observe(
      frame_id=frame, source_pts_s=pts, captured_monotonic_s=captured,
      observed_monotonic_s=observed, state=kwargs.pop("state", {"hand": HAND}), **kwargs,
    )

  def begin(self):
    self.observe()
    self.timeline.begin_action("a", {"slot": 2, "xy": [9, 23]},
                               based_on_frame_id=0, started_monotonic_s=100.2)

  def taps(self):
    self.timeline.note_taps_completed("a", taps_sent=2, completed_monotonic_s=100.4)

  def proof(self, frame=1, now=100.7, **kwargs):
    return self.timeline.confirm_action(
      "a", frame_id=frame, confirmed_monotonic_s=now, hand_signature=kwargs.pop("hand_signature", HAND),
      exact_rotation=kwargs.pop("exact_rotation", True),
      card_cycle_consistent=kwargs.pop("card_cycle_consistent", True),
      verification_usable=kwargs.pop("verification_usable", True), **kwargs,
    )

  def test_real_irregular_gaps_age_and_missing_rows_are_not_filled(self):
    original = {"hand": HAND.copy(), "elixir": 8}
    self.observe(state=original)
    original["elixir"] = 99
    self.observe(5, 1.83, 100.83, 101.4, state={"hand": None},
                 usable=False, missing_fields=("hand", "next"))
    rows = self.timeline.view(as_of_monotonic_s=101.5)["observations"]
    self.assertEqual(len(rows), 2)
    self.assertEqual(rows[0]["state"]["elixir"], 8)
    self.assertEqual(rows[1]["state"], {"hand": None})
    self.assertFalse(rows[1]["usable"])
    self.assertEqual(rows[1]["source_frames_skipped"], 4)
    self.assertAlmostEqual(rows[1]["source_delta_s"], .83)
    self.assertAlmostEqual(rows[1]["processing_age_s"], .57)
    self.assertAlmostEqual(rows[1]["age_at_view_s"], .67)
    rows[0]["state"]["elixir"] = 11
    self.assertEqual(self.timeline.view(as_of_monotonic_s=101.5)["observations"][0]["state"]["elixir"], 8)

  def test_every_source_and_host_clock_is_strict_and_failure_latches(self):
    for field, bad in (("frame_id", 0), ("source_pts_s", 1.0),
                       ("captured_monotonic_s", 100.0), ("observed_monotonic_s", 100.1)):
      with self.subTest(field=field):
        timeline = ObservationTimeline("a")
        timeline.observe(frame_id=0, source_pts_s=1, captured_monotonic_s=100,
                         observed_monotonic_s=100.1, state={})
        args = dict(frame_id=1, source_pts_s=1.2, captured_monotonic_s=100.2,
                    observed_monotonic_s=100.3, state={})
        args[field] = bad
        with self.assertRaises(TimelineRejected):
          timeline.observe(**args)
        self.assertFalse(timeline.snapshot()["valid"])
        with self.assertRaises(TimelineRejected):
          timeline.view(as_of_monotonic_s=101)

  def test_nonfinite_bool_unknown_and_capture_after_completion_rejected(self):
    for bad in (math.nan, math.inf, -1, True, "100"):
      with self.subTest(bad=bad), self.assertRaises(ValueError):
        self.observe(pts=bad)
    with self.assertRaises(ValueError):
      self.observe(usable=True, missing_fields=["hand"])
    with self.assertRaises(TimelineRejected):
      self.observe(captured=101, observed=100)

  def test_view_excludes_future_processing_and_future_source(self):
    self.observe()
    self.observe(1, 1.2, 100.2, 101.0)
    self.assertEqual(len(self.timeline.view(as_of_monotonic_s=100.9)["observations"]), 1)
    self.assertEqual(len(self.timeline.view(as_of_monotonic_s=101.1, source_cutoff_s=1.0)["observations"]), 1)

  def test_single_flight_keeps_observations_during_confirmation_and_commits_only_twice(self):
    self.begin()
    with self.assertRaisesRegex(TimelineRejected, "action_already_in_flight"):
      self.timeline.begin_action("b", {}, based_on_frame_id=0, started_monotonic_s=100.3)
    self.assertTrue(self.timeline.snapshot()["valid"])
    self.taps()
    self.observe(1, 1.5, 100.5, 100.6)
    self.assertFalse(self.proof())
    self.assertEqual(self.timeline.view(as_of_monotonic_s=100.8)["confirmed_actions"], [])
    self.observe(2, 1.8, 100.8, 100.9)
    self.assertTrue(self.proof(2, 101.0))
    view = self.timeline.view(as_of_monotonic_s=101.1)
    self.assertEqual(len(view["observations"]), 3)
    self.assertEqual(view["observations"][1]["pending_action_id"], "a")
    self.assertEqual(len(view["confirmed_actions"]), 1)
    self.assertIsNone(self.timeline.snapshot()["pending_action_id"])
    self.assertEqual(self.timeline.view(as_of_monotonic_s=100.9)["confirmed_actions"], [])
    self.assertEqual(self.timeline.view(as_of_monotonic_s=101.1, source_cutoff_s=1.5)["confirmed_actions"], [])

  def test_http_success_is_not_confirmation_and_pre_tap_frame_cannot_confirm(self):
    self.begin()
    self.observe(1, 1.3, 100.3, 100.35)
    self.taps()
    self.assertEqual(self.timeline.snapshot()["confirmed_action_count"], 0)
    with self.assertRaisesRegex(TimelineRejected, "post_tap"):
      self.proof()

  def test_two_proofs_require_distinct_source_frames_and_matching_hands(self):
    for second_frame, hand in ((1, HAND), (2, ["the-log", *HAND[1:]])):
      with self.subTest(second_frame=second_frame):
        self.setUp()
        self.begin()
        self.taps()
        self.observe(1, 1.5, 100.5, 100.6)
        self.assertFalse(self.proof())
        if second_frame == 2:
          self.observe(2, 1.8, 100.8, 100.9)
        with self.assertRaises(TimelineRejected):
          self.proof(second_frame, 101.0, hand_signature=hand)
        self.assertFalse(self.timeline.snapshot()["valid"])
        self.assertEqual(self.timeline.snapshot()["confirmed_action_count"], 0)

  def test_failed_uncertain_or_card_cycle_contradiction_never_commits(self):
    for name in ("exact_rotation", "verification_usable", "card_cycle_consistent"):
      with self.subTest(name=name):
        self.setUp()
        self.begin()
        self.taps()
        self.observe(1, 1.5, 100.5, 100.6)
        with self.assertRaises(TimelineRejected):
          self.proof(**{name: False})
        self.assertEqual(self.timeline.snapshot()["confirmed_action_count"], 0)
        self.assertIsNone(self.timeline.snapshot()["pending_action_id"])

  def test_timeout_and_explicit_failure_latch_and_reset_clears_all(self):
    self.begin()
    with self.assertRaisesRegex(TimelineRejected, "timeout"):
      self.timeline.check_timeout(105.21)
    self.timeline.reset("training-b")
    self.assertEqual(self.timeline.snapshot()["observation_count"], 0)
    self.begin()
    with self.assertRaisesRegex(TimelineRejected, "tap2_error"):
      self.timeline.fail_action("a", "tap2_error")
    self.assertFalse(self.timeline.snapshot()["valid"])

  def test_passive_read_and_late_observation_cannot_bypass_confirmation_timeout(self):
    for operation in ("view", "observe"):
      with self.subTest(operation=operation):
        self.setUp()
        self.begin()
        with self.assertRaisesRegex(TimelineRejected, "timeout"):
          if operation == "view":
            self.timeline.view(as_of_monotonic_s=106)
          else:
            self.observe(1, 7, 106, 106.1)
        self.assertFalse(self.timeline.snapshot()["valid"])
        self.assertEqual(self.timeline.snapshot()["confirmed_action_count"], 0)

  def test_malformed_or_stale_rotation_proof_is_latched_not_committed(self):
    for args in ({"hand_signature": None}, {"frame_id": True}, {"max_age_s": .1}):
      with self.subTest(args=args):
        self.setUp()
        self.begin()
        self.taps()
        self.observe(1, 1.5, 100.5, 100.6)
        values = dict(action_id="a", frame_id=1, confirmed_monotonic_s=100.8,
                      hand_signature=HAND, exact_rotation=True,
                      card_cycle_consistent=True, verification_usable=True)
        values.update(args)
        with self.assertRaises(TimelineRejected):
          self.timeline.confirm_action(**values)
        self.assertFalse(self.timeline.snapshot()["valid"])
        self.assertEqual(self.timeline.snapshot()["confirmed_action_count"], 0)

  def test_unknown_latest_or_stale_anchor_cannot_send_old_suggestion(self):
    self.observe()
    with self.assertRaises(TimelineRejected):
      self.timeline.begin_action("a", {}, based_on_frame_id=0, started_monotonic_s=101.1)
    self.timeline.reset("b")
    self.observe()
    self.observe(1, 1.2, 100.2, 100.3, state={"hand": None}, usable=False, missing_fields=["hand"])
    with self.assertRaises(TimelineRejected):
      self.timeline.begin_action("a", {}, based_on_frame_id=0, started_monotonic_s=100.4)

  def test_capacity_does_not_duplicate_states_or_erase_delta(self):
    self.timeline = ObservationTimeline("a", capacity=2)
    self.observe()
    self.observe(3, 1.7, 100.7, 100.8)
    self.observe(4, 2.0, 101, 101.1)
    rows = self.timeline.view(as_of_monotonic_s=101.2)["observations"]
    self.assertEqual([row["frame_id"] for row in rows], [3, 4])
    self.assertEqual(rows[0]["source_frames_skipped"], 2)
    self.assertEqual(rows[1]["source_frames_skipped"], 0)


if __name__ == "__main__":
  unittest.main()
