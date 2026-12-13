import copy
import unittest

from ios.early_time_acceptance import PHONE_MODES, compare_records


def row(mode, anchor=1, target=None, cohort='author', **extra):
  result = {'cohort': cohort, 'episode': 'a' if cohort == 'author' else 'Badr',
    'anchor': anchor, 'mode': mode, 'target': [0, 20, 4, 1] if target is None else target,
    'target_verified': True, 'timing_target_mask': True, 'slot_target_mask': True,
    'position_target_mask': True, 'position_ok': True, 'non_native': mode != 'dense'}
  result.update(extra)
  return result


def phone_rows(anchors=(1,)):
  return [row(mode, anchor) for mode in PHONE_MODES for anchor in anchors]


def waiting(rows):
  return [[0, 20, 4, 15] for _ in rows]


class EarlyTimeAcceptanceTests(unittest.TestCase):
  def test_safe_near_improvement_passes_without_any_bbd_gain_requirement(self):
    rows = phone_rows() + [row('chronological', cohort='bbd')]
    old = waiting(rows)
    new = copy.deepcopy(old)
    new[0][3] = 0
    result = compare_records(rows, old, new)
    self.assertTrue(result['passed'], result['failures'])
    self.assertEqual(result['near_wait_reduction'], 1)
    self.assertEqual(result['release_counts']['newly_released']['n'], 1)
    self.assertEqual(result['release_counts']['newly_released']['near_slot_xy_within2_n'], 1)
    self.assertEqual(result['groups']['bbd/chronological']['baseline']['false_wait_n'], 1)
    self.assertEqual(result['groups']['bbd/chronological']['candidate']['false_wait_n'], 1)

  def test_constant_wrong_slot_is_not_safe_when_newly_released(self):
    rows = phone_rows()
    old = waiting(rows); old[0][0] = 1
    new = copy.deepcopy(old); new[0][3] = 0
    result = compare_records(rows, old, new)
    group = result['groups']['author/phone_irregular']
    self.assertEqual(group['baseline']['wrong_slot_n'], group['candidate']['wrong_slot_n'])
    self.assertTrue(result['clean_slotxy_exact'])
    self.assertIn('new_release_wrong_slot', group['failures'])
    self.assertIn('immediate_exposure_increased:wrong_slot_n', group['failures'])
    self.assertFalse(result['passed'])

  def test_constant_bad_xy_still_fails_new_release_quality(self):
    rows = phone_rows()
    old = waiting(rows); old[0][2] = 10
    new = copy.deepcopy(old); new[0][3] = 0
    result = compare_records(rows, old, new)
    group = result['groups']['author/phone_irregular']
    self.assertEqual(group['baseline']['position_l1'], group['candidate']['position_l1'])
    self.assertIn('new_release_large_xy', group['failures'])
    self.assertEqual(group['release_counts']['newly_released']['correct_slot_xy_l1_mean'], 6.)
    self.assertEqual(group['release_counts']['newly_released']['near_slot_xy_within2_n'], 0)

  def test_even_mid_reference_release_is_forbidden_not_only_premature(self):
    rows = phone_rows((1, 2))
    for record in rows:
      if record['anchor'] == 2: record['target'][3] = 3
    old = waiting(rows)
    new = copy.deepcopy(old); new[0][3] = 0; new[1][3] = 0
    result = compare_records(rows, old, new)
    group = result['groups']['author/phone_irregular']
    self.assertEqual(group['release_counts']['newly_released']['premature_n'], 0)
    self.assertEqual(group['release_counts']['newly_released']['earlier_reference_n'], 1)
    self.assertIn('new_release_before_reference_window', group['failures'])

  def test_unknown_slot_or_xy_cannot_pass_as_zero_error(self):
    for missing in ('slot_target_mask', 'position_target_mask'):
      rows = phone_rows(); rows[0][missing] = False
      old = waiting(rows); new = copy.deepcopy(old); new[0][3] = 0
      result = compare_records(rows, old, new)
      quality = result['release_counts']['newly_released']
      self.assertEqual(quality['unknown_any_n'], 1)
      self.assertIn('author/phone_irregular:new_release_unproven', result['failures'])
      self.assertFalse(result['passed'])

  def test_unverified_source_cannot_be_promoted_by_true_slot_mask(self):
    rows = phone_rows(); rows[0]['target_verified'] = False
    old = waiting(rows); new = copy.deepcopy(old); new[0][3] = 0
    quality = compare_records(rows, old, new)['release_counts']['newly_released']
    self.assertEqual(quality['reliable_slot_n'], 0)
    self.assertEqual(quality['correct_slot_xy_n'], 0)
    self.assertIsNone(quality['wrong_slot_rate'])

  def test_all_slotxy_are_exact_even_for_non_immediate_suggestions(self):
    rows = phone_rows(); old = waiting(rows); new = copy.deepcopy(old)
    new[0][2] += 1
    result = compare_records(rows, old, new, require_improvement=False)
    self.assertFalse(result['clean_slotxy_exact'])
    self.assertIn('author/phone_irregular:clean_slotxy_not_exact', result['failures'])

  def test_native_and_dense_delay_must_also_remain_original(self):
    for record in (row('dense'), row('phone_irregular', non_native=False)):
      result = compare_records([record], [[0, 20, 4, 15]], [[0, 20, 4, 0]], require_improvement=False)
      self.assertIn(record['cohort'] + '/' + record['mode'] + ':native_output_not_exact', result['failures'])

  def test_total_wait_gate_still_rejects_an_otherwise_correct_wait_increase(self):
    rows = phone_rows((1, 2, 3))
    for record in rows:
      if record['anchor'] != 1: record['target'][3] = 12
    old = [[0, 20, 4, 15 if r['anchor'] == 1 else 5] for r in rows]
    new = copy.deepcopy(old)
    for i, record in enumerate(rows):
      if record['mode'] == 'phone_irregular': new[i][3] = 0 if record['anchor'] == 1 else 12
    result = compare_records(rows, old, new)
    group = result['groups']['author/phone_irregular']
    self.assertEqual(result['near_wait_reduction'], 1)
    self.assertEqual(group['all_target_long_wait_n'], [1, 2])
    self.assertEqual(group['long_wait_by_target']['wait']['candidate'], 2)
    self.assertIn('total_long_wait_n', group['failures'])

  def test_missing_timing_is_counted_as_unknown_not_fake_near_gain(self):
    rows = phone_rows(); rows[0]['timing_target_mask'] = False
    old = waiting(rows); new = copy.deepcopy(old); new[0][3] = 0
    result = compare_records(rows, old, new)
    group = result['groups']['author/phone_irregular']
    self.assertEqual(group['provided_n'], 1)
    self.assertEqual(group['timing_unknown_n'], 1)
    self.assertEqual(group['baseline']['near_n'], 0)
    self.assertEqual(group['long_wait_by_target']['unknown']['baseline'], 1)
    self.assertEqual(result['near_wait_reduction'], 0)
    self.assertIn('author/phone_irregular:new_release_unproven', result['failures'])

  def test_bbd_only_can_be_non_regression_not_author_improvement(self):
    rows = [row('chronological', cohort='bbd')]
    old = waiting(rows)
    self.assertTrue(compare_records(rows, old, old, require_improvement=False)['passed'])
    self.assertFalse(compare_records(rows, old, old, require_improvement=True)['passed'])

  def test_phone_anchor_coverage_cannot_shrink_to_easy_mode(self):
    rows = [row(PHONE_MODES[0], 1), row(PHONE_MODES[1], 2)]
    old = waiting(rows); new = copy.deepcopy(old); new[0][3] = 0
    result = compare_records(rows, old, new)
    self.assertIn('author_phone_anchor_coverage', result['failures'])

  def test_lengths_duplicate_keys_and_noninteger_predictions_fail_closed(self):
    rows = phone_rows(); old = waiting(rows)
    with self.assertRaises(ValueError): compare_records(rows, old[:-1], old)
    with self.assertRaises(ValueError): compare_records([rows[0]] * 2, old, old)
    bad = copy.deepcopy(old); bad[0][3] = 0.5
    with self.assertRaises(ValueError): compare_records(rows, old, bad)

  def test_input_labels_and_predictions_not_mutated_and_unknown_reasons_overlap(self):
    rows = phone_rows(); rows[0].update(slot_target_mask=False, position_target_mask=False)
    old = waiting(rows); new = copy.deepcopy(old); new[0][3] = 0
    before = copy.deepcopy((rows, old, new))
    result = compare_records(rows, old, new)
    self.assertEqual((rows, old, new), before)
    quality = result['release_counts']['newly_released']
    self.assertEqual(quality['unknown_any_n'], 1)
    self.assertEqual(quality['unknown_slot_n'] + quality['unknown_xy_n'], 2)

  def test_pooled_xy_means_use_sum_and_denominator(self):
    rows = phone_rows()
    rows[0]['target'][2] = 3  # L1=1 for first new release, 0 for second.
    old = waiting(rows); new = copy.deepcopy(old)
    for pred in new: pred[3] = 0
    result = compare_records(rows, old, new)
    self.assertEqual(result['release_counts']['newly_released']['correct_slot_xy_n'], 2)
    self.assertEqual(result['release_counts']['newly_released']['correct_slot_xy_l1_mean'], .5)

  def test_empty_input_cannot_pass_even_without_improvement_requirement(self):
    self.assertFalse(compare_records([], [], [], require_improvement=False)['passed'])


if __name__ == '__main__': unittest.main()
