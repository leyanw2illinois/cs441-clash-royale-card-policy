import copy
import unittest

from ios.summarize_history_time_factorial import (
  CELLS, PHONE_MODES, build_summary, candidate_contrast, pooled_phone,
)


def group(common_n=2, common_means=(3., 2.), position_n=3, position_sum=6):
  values = {'n': 4, 'near_n': 1, 'false_wait_n': 1, 'wait_n': 1,
    'premature_n': 0, 'slot_n': 3, 'wrong_slot_n': 1, 'position_n': position_n,
    'position_l1_sum': position_sum, 'position_exact_n': 1, 'long_wait_n': 1}
  return {'baseline': dict(values), 'candidate': dict(values), 'failures': [],
    'common_correct_slot_n': common_n, 'common_correct_slot_l1': list(common_means),
    'lane_n': 1, 'opposite_lane_n': [0, 0],
    'long_wait_by_target': {'near': {'n': 1, 'baseline': 0, 'candidate': 0},
      'mid': {'n': 2, 'baseline': 0, 'candidate': 0},
      'wait': {'n': 1, 'baseline': 1, 'candidate': 1}}}


def report():
  return {'groups': {mode: group() for mode in PHONE_MODES},
    'passed': False, 'failures': ['no_near_wait_improvement']}


def artifacts():
  trials = []
  for cell in CELLS:
    context, encoding = cell.split('__')
    for step in range(100, 601, 100):
      trials.append({'cell': cell, 'context_policy': context, 'time_encoding': encoding,
        'step': step, 'development_loss': 2., 'development': report()})
  training = {'all_four_cells_completed': True, 'trials': trials, 'best': None,
    'base_unchanged': True}
  controls = {context: {'development_loss': 3., 'development': report()}
              for context in ('full50', '10s_preferred')}
  return training, controls


class FactorialSummaryTests(unittest.TestCase):
  def test_weighted_means_use_label_counts_not_average_of_means(self):
    source = report()
    source['groups'][PHONE_MODES[0]] = group(1, (10., 8.), 1, 10)
    source['groups'][PHONE_MODES[1]] = group(3, (2., 0.), 3, 6)
    result = pooled_phone(source)
    self.assertEqual(result['baseline']['position_l1'], 4.)
    self.assertEqual(result['common_correct_slot']['n'], 4)
    self.assertEqual(result['common_correct_slot']['position_l1'], [4., 2.])

  def test_incomplete_training_or_missing_checkpoint_refused(self):
    training, controls = artifacts()
    training['all_four_cells_completed'] = False
    with self.assertRaises(ValueError): build_summary(training, controls)
    training['all_four_cells_completed'] = True
    training['trials'].pop()
    with self.assertRaises(ValueError): build_summary(training, controls)

  def test_no_eligible_candidate_keeps_no_selection_or_final_claim(self):
    training, controls = artifacts()
    result = build_summary(training, controls)
    self.assertTrue(result['development_selection_audit']['recorded_best_matches_fixed_rule'])
    self.assertIsNone(result['development_selection_audit']['recorded_best_key'])
    self.assertFalse(result['final_holdout']['artifact_exists'])
    self.assertFalse(result['immediate_release_exposure']['computed'])

  def test_ranking_audit_detects_wrong_choice_without_replacing_it(self):
    training, controls = artifacts()
    first = training['trials'][1]  # full50-neutral, step200
    later = training['trials'][-6]  # 10s-real, step100; earlier step wins tie
    for row in (first, later):
      row['development']['passed'] = True
      row['development']['failures'] = []
      row['development_loss'] = 1.
    training['best'] = copy.deepcopy(first)
    result = build_summary(training, controls)
    audit = result['development_selection_audit']
    self.assertEqual(audit['fixed_rank_expected_key'], [later['cell'], 100])
    self.assertFalse(audit['recorded_best_matches_fixed_rule'])
    self.assertEqual(training['best']['step'], 200)

  def test_contrast_sign_and_denominator_safety(self):
    before = pooled_phone(report())
    after = copy.deepcopy(before)
    after['candidate']['false_wait_n'] -= 1
    contrast = candidate_contrast(before, after, 'after-before')
    self.assertEqual(contrast['difference']['false_wait_n'], -1)
    after['candidate']['near_n'] += 1
    with self.assertRaises(ValueError): candidate_contrast(before, after, 'invalid')

  def test_inconsistent_bucket_or_missing_mode_refused(self):
    source = report()
    source['groups'][PHONE_MODES[0]]['candidate']['long_wait_n'] += 1
    with self.assertRaises(ValueError): pooled_phone(source)
    source['groups'].pop(PHONE_MODES[1])
    with self.assertRaises(ValueError): pooled_phone(source)


if __name__ == '__main__': unittest.main()
