import json
import math
import unittest

from ios.phone_cadence_sampling import (
  ActionCapacityError, SOURCE_TIME_BASIS, author_delay_label, dense,
  intervals_from_captured_at, intervals_from_live_events, phone_confirmation_gap,
  phone_irregular, prefix, trim_to_seconds,
)


class PhoneCadenceSamplingTests(unittest.TestCase):
  def assert_causal_real(self, plan, anchor):
    indices = plan["indices"]
    self.assertEqual(indices, sorted(set(indices)))
    self.assertEqual(indices[-1], anchor)
    self.assertTrue(all(0 <= i <= anchor for i in indices))
    self.assertTrue(4 <= len(indices) <= 50)
    self.assertEqual(plan["padding_steps"], 50 - len(indices))
    self.assertEqual(plan["source_time_basis"], SOURCE_TIME_BASIS)
    self.assertEqual(plan["age_seconds"][-1], 0)
    self.assertEqual(plan["delta_seconds"][0], 0)
    self.assertAlmostEqual(sum(plan["delta_seconds"]), plan["span_seconds"])
    self.assertTrue(all(x > 0 for x in plan["delta_seconds"][1:]))
    json.dumps(plan, allow_nan=False)

  def test_dense_is_exact_real_suffix_and_marks_nominal_source_time(self):
    result = dense(200, [151, 180, 199, 200, 201])
    self.assertEqual(result["indices"], list(range(151, 201)))
    self.assertEqual(result["action_successor_indices"], [152, 181, 200])
    self.assertEqual(result["source_time_seconds"][-1], 40)
    self.assert_causal_real(result, 200)

  def test_phone_irregular_uses_backward_floor_without_label_rescaling(self):
    result = phone_irregular(100, intervals_seconds=[.65], max_steps=4)
    self.assertEqual(result["indices"], [90, 93, 96, 100])
    self.assertEqual(result["delta_seconds"], [0, .6, .6, .8])
    self.assertEqual(result["age_seconds"], [2, 1.4, .8, 0])
    self.assertEqual(author_delay_label(100, 107), 7)
    self.assert_causal_real(result, 100)

  def test_captured_at_differences_are_real_and_filtered_by_event(self):
    rows = [
      {"event": "decision_tick", "captured_at": "2026-10-15T06:17:57.911997+00:00"},
      {"event": "action_completed", "captured_at": "bad ignored"},
      {"event": "decision_tick", "captured_at": "2026-10-15T06:17:58.504414+00:00"},
      {"event": "decision_tick", "captured_at": "2026-10-15T06:18:01.544336+00:00"},
    ]
    gaps = intervals_from_live_events(rows)
    self.assertAlmostEqual(gaps[0], .592417, places=6)
    self.assertAlmostEqual(gaps[1], 3.039922, places=6)
    self.assertEqual(intervals_from_captured_at([10., 10.7, 13.]), [.6999999999999993, 2.3000000000000007])
    self.assert_causal_real(phone_irregular(500, intervals_seconds=gaps, seed=2), 500)

  def test_seed_determines_cyclic_offset_and_preserves_interval_order(self):
    kwargs = dict(intervals_seconds=[.6, .7, 1.8, .8, 1.4], seed=7)
    first, again = phone_irregular(1000, **kwargs), phone_irregular(1000, **kwargs)
    self.assertEqual(first, again)
    offset = first["schedule_offset"]
    expected = [kwargs["intervals_seconds"][(offset-i) % 5] for i in range(49)]
    self.assertEqual(first["schedule_intervals_seconds_backwards"], expected)
    self.assert_causal_real(first, 1000)

  def test_actions_fill_missing_sparse_observations_before_optional_eviction(self):
    plays = list(range(301, 380, 2))
    result = phone_irregular(400, plays, intervals_seconds=[.8])
    required = [p + 1 for p in plays]
    self.assertEqual(result["action_successor_indices"], required)
    self.assertTrue(set(required).issubset(result["indices"]))
    self.assertEqual(len(result["indices"]), 50)
    self.assertTrue(result["dropped_ordinary_indices"])
    self.assert_causal_real(result, 400)

  def test_action_before_window_has_required_successor_at_window_boundary(self):
    result = phone_irregular(100, [89], intervals_seconds=[.65], max_steps=4)
    self.assertIn(90, result["action_successor_indices"])
    self.assertIn(90, result["indices"])

  def test_action_overflow_fails_instead_of_silently_erasing_actions(self):
    with self.assertRaises(ActionCapacityError):
      phone_irregular(400, list(range(210, 399)), intervals_seconds=[.8])

  def test_confirmation_gap_is_not_added_twice_and_actions_remain_visible(self):
    result = phone_confirmation_gap(200, [195, 198], intervals_seconds=[.65],
                                    confirmation_gap_seconds=1.6, max_steps=8)
    self.assertEqual(result["schedule_intervals_seconds_backwards"][0], 1.6)
    self.assertEqual(result["confirmation_gap_operation"], "replace_interval_with_max_not_add")
    self.assertTrue({196, 199}.issubset(result["indices"]))
    self.assert_causal_real(result, 200)
    larger_empirical = phone_confirmation_gap(200, intervals_seconds=[2.0],
      confirmation_gap_seconds=1.6, max_steps=4)
    self.assertEqual(larger_empirical["schedule_intervals_seconds_backwards"][0], 2.)

  def test_short_prefix_does_not_repeat_states_or_drop_internal_actions(self):
    plan = phone_irregular(500, [480, 483, 490, 498], intervals_seconds=[.75])
    for count in (4, 8, 16, 50):
      result = prefix(plan, count)
      self.assertEqual(result["actual_steps"], count)
      self.assertEqual(result["indices"], plan["indices"][-count:])
      self.assertTrue(set(result["action_successor_indices"]).issubset(result["indices"]))
      self.assert_causal_real(result, 500)

  def test_small_intervals_never_create_duplicate_frames(self):
    result = phone_irregular(100, intervals_seconds=[.05])
    self.assertLess(result["actual_steps"], 50)
    self.assert_causal_real(result, 100)

  def test_short_available_history_stays_short_and_cannot_be_faked(self):
    result = dense(7, min_index=3)
    self.assertEqual(result["indices"], [3, 4, 5, 6, 7])
    self.assert_causal_real(result, 7)
    with self.assertRaises(ValueError):
      dense(2)
    with self.assertRaises(ValueError):
      phone_irregular(2, intervals_seconds=[.7])

  def test_invalid_inputs_and_clock_resets_rejected(self):
    for gaps in ([], [0], [-1], [math.nan], [math.inf], [True]):
      with self.assertRaises(ValueError):
        phone_irregular(200, intervals_seconds=gaps)
    for stamps in ([1], [1, 1], [2, 1], [1, math.inf], [1, "2026-10-15T00:00:00Z"],
                   ["2026-10-15T00:00:00", "2026-10-15T00:00:01"]):
      with self.assertRaises(ValueError):
        intervals_from_captured_at(stamps)
    for kwargs in ({"anchor": True}, {"anchor": -1}, {"anchor": 10, "max_steps": 51},
                   {"anchor": 10, "min_index": 11}, {"anchor": 10, "plays": [1, 1]}):
      with self.assertRaises(ValueError):
        dense(**kwargs)
    for kwargs in ({"schedule_offset": 1}, {"seed": -1}):
      with self.assertRaises(ValueError):
        phone_irregular(100, intervals_seconds=[.7], **kwargs)
    with self.assertRaises(ValueError):
      phone_confirmation_gap(100, intervals_seconds=[.7], confirmation_gap_seconds=2,
                             gap_after_steps=50)
    for count in (3, 51):
      with self.assertRaises(ValueError):
        prefix(dense(100), count)
    with self.assertRaises(ValueError):
      author_delay_label(5, 4)

  def test_delay_target_and_anchor_identical_across_sampling_modes(self):
    dense_plan = dense(500)
    phone_plan = phone_irregular(500, [420, 470], intervals_seconds=[.7, 1.4, .6])
    gap_plan = phone_confirmation_gap(500, [420, 470], intervals_seconds=[.7, 1.4, .6],
                                       confirmation_gap_seconds=1.8)
    labels = [author_delay_label(p["anchor"], 514) for p in (dense_plan, phone_plan, gap_plan)]
    self.assertEqual(labels, [14, 14, 14])
    self.assertEqual(author_delay_label(500, 800), 20)

  def test_physical_trim_preserves_anchor_and_all_actions_inside_ten_seconds(self):
    original = list(range(304, 501, 4))
    plays = [300, 448, 449, 450, 455, 479, 499, 500, 501]
    result = trim_to_seconds(original, plays, 10)
    self.assertEqual(result[-1], 500)
    self.assertTrue(all(450 <= i <= 500 for i in result))
    self.assertTrue({450, 451, 456, 480, 500}.issubset(result))
    self.assertNotIn(449, result)
    self.assertNotIn(501, result)
    self.assertNotIn(502, result)

  def test_physical_trim_does_not_extend_original_coverage_or_round_into_past(self):
    result = trim_to_seconds([485, 489, 491, 494, 497, 500], [450, 480, 490], 10.01)
    self.assertEqual(result[0], 485)
    self.assertNotIn(481, result)
    boundary = trim_to_seconds(list(range(490, 501)), [], .61)
    self.assertEqual(boundary, [497, 498, 499, 500])
    self.assertLessEqual((500-boundary[0])/5, .61)

  def test_physical_trim_capacity_and_short_history_fail_without_invention(self):
    with self.assertRaises(ActionCapacityError):
      trim_to_seconds(list(range(200, 501, 4)), list(range(350, 499)), 30)
    with self.assertRaises(ValueError):
      trim_to_seconds([200, 300, 400, 500], [], 10)
    for seconds in (0, -1, math.nan):
      with self.assertRaises(ValueError):
        trim_to_seconds([1, 2, 3, 4], [], seconds)
    for indices in ([], [1, 1, 2, 3], [4, 3, 2, 1]):
      with self.assertRaises(ValueError):
        trim_to_seconds(indices, [], 10)


if __name__ == "__main__":
  unittest.main()
