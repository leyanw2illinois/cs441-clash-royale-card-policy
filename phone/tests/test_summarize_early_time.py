import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from ios.early_time_acceptance import compare_records
from ios.summarize_early_time import (
  ARMS, AUTHOR_INPUT_LIMITATION, PHONE_KEYS, build_summary,
  load_causal_event_summary, pool_groups,
)


def synthetic_report(improve=False):
  rows = []
  for mode in ('dense', 'phone_irregular', 'phone_confirmation_gap'):
    for i in range(24):
      rows.append({'cohort': 'author', 'episode': 'a', 'anchor': i, 'mode': mode,
        'target': [0, 20, 4, 1 if i < 8 else 5 if i < 16 else 12],
        'target_verified': True, 'slot_target_mask': True, 'position_target_mask': True,
        'non_native': mode != 'dense'})
  for i in range(56):
    rows.append({'cohort': 'bbd', 'episode': 'Badr', 'anchor': i, 'mode': 'chronological',
      'target': [0, 20, 4, 1 if i < 6 else 5 if i < 22 else 12],
      'target_verified': True, 'slot_target_mask': True, 'position_target_mask': True,
      'non_native': True})
  old = [[0, 20, 4, 15] for _ in rows]
  new = copy.deepcopy(old)
  if improve: new[24][3] = 0
  return compare_records(rows, old, new)


def artifacts():
  report = synthetic_report()
  trials = [{'arm': arm, 'step': step, 'development_loss': 3.,
    'cohort_loss': {'author': 3., 'bbd': 3.}, 'development': copy.deepcopy(report)}
    for arm in ARMS for step in range(50, 301, 50)]
  training = {'both_arms_completed': True, 'trials': trials, 'best': None,
    'base_unchanged': True, 'holdout_revealed': False,
    'initial_parity': {arm: True for arm in ARMS}}
  feasibility = {'groups': {'author_phone': {'counts': {'safe_consistency_releasable_n': 6}},
    'bbd': {'counts': {'safe_consistency_releasable_n': 0}}}}
  return training, feasibility


def causal_artifacts(root):
  """JSON-only provenance fixture; its NPZ deliberately does not exist."""
  root = Path(root)
  report_path = root/'report.json'
  report_path.write_text(json.dumps({'author': {'confirmed_n': 7}, 'xy_masked': True}))
  manifest_path = root/'manifest.json'
  manifest_path.write_text(json.dumps({
    'report_file': str(report_path),
    'report_sha256': hashlib.sha256(report_path.read_bytes()).hexdigest(),
    'events_file': str(root/'must_not_read_events.npz'),
    'events_sha256': 'not-used-by-json-summary',
  }))
  amendment_path = root/'CAUSAL_EVENT_AMENDMENT.json'
  amendment_path.write_text(json.dumps({'override_manifest': str(manifest_path),
    'inherited_author_input_limitation': 'Same-reference author inputs are not online causal.'}))
  receipt = {'hashes': {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
    for path in (amendment_path, manifest_path)}}
  return amendment_path, manifest_path, report_path, receipt


class SummarizeEarlyTimeTests(unittest.TestCase):
  def test_complete_fixed_endpoints_keep_cohorts_and_no_selection(self):
    training, feasibility = artifacts()
    result = build_summary(training, feasibility)
    self.assertEqual(len(result['all_checkpoint_gates']), 12)
    for arm in ARMS:
      endpoint = result['endpoints'][arm]
      self.assertEqual(endpoint['step'], 300)
      self.assertEqual(endpoint['author_phone']['provided_n'], 48)
      self.assertEqual(endpoint['badr']['provided_n'], 56)
    self.assertEqual(result['feasibility']['bbd']['safe_consistency_releasable_n'], 0)
    self.assertTrue(result['development_selection_audit']['recorded_best_matches_fixed_rule'])

  def test_incomplete_or_duplicate_checkpoint_refused(self):
    training, feasibility = artifacts()
    training['both_arms_completed'] = False
    with self.assertRaises(ValueError): build_summary(training, feasibility)
    training['both_arms_completed'] = True
    training['trials'][-1] = copy.deepcopy(training['trials'][0])
    with self.assertRaises(ValueError): build_summary(training, feasibility)

  def test_fixed_rank_audit_does_not_rescue_or_mutate_choice(self):
    training, feasibility = artifacts()
    for trial in (training['trials'][1], training['trials'][6]):
      trial['development'] = synthetic_report(improve=True)
      trial['development_loss'] = 1.
    training['best'] = copy.deepcopy(training['trials'][1])  # step100
    before = copy.deepcopy(training)
    result = build_summary(training, feasibility)
    audit = result['development_selection_audit']
    self.assertEqual(audit['expected_fixed_rank_key'], ['early_time_split_memory', 50])
    self.assertFalse(audit['recorded_best_matches_fixed_rule'])
    self.assertEqual(training, before)

  def test_clean_identity_and_new_release_evidence_are_separate(self):
    training, feasibility = artifacts()
    training['trials'][5]['development'] = synthetic_report(improve=True)
    result = build_summary(training, feasibility)
    endpoint = result['endpoints']['early_time']
    self.assertTrue(endpoint['clean_slotxy_exact'])
    self.assertEqual(endpoint['author_phone']['candidate']['position_l1'], 0.)
    release = endpoint['author_phone']['release_counts']['newly_released']
    self.assertEqual(release['n'], 1)
    self.assertEqual(release['near_slot_xy_within2_n'], 1)

  def test_weighted_common_and_release_means_use_denominators(self):
    report = synthetic_report()
    for key, n, value in zip(PHONE_KEYS, (1, 3), (10., 2.)):
      group = report['groups'][key]
      group['common_correct_slot_n'] = n
      group['common_correct_slot_l1'] = [value, value]
      release = group['release_counts']['newly_released']
      for field in ('n', 'timing_label_n', 'near_target_n', 'reliable_slot_n', 'xy_target_n', 'correct_slot_xy_n'):
        release[field] = n
      release['correct_slot_xy_l1_sum'] = n * value
    pooled = pool_groups(report, PHONE_KEYS)
    self.assertEqual(pooled['common_correct_slot']['position_l1'], [4., 4.])
    self.assertEqual(pooled['release_counts']['newly_released']['correct_slot_xy_l1_mean'], 4.)

  def test_changed_development_coverage_or_inconsistent_pass_flag_rejected(self):
    training, feasibility = artifacts()
    training['trials'][0]['development']['groups']['bbd/chronological']['provided_n'] -= 1
    with self.assertRaises(ValueError): build_summary(training, feasibility)
    training, feasibility = artifacts()
    training['trials'][0]['development']['passed'] = True
    with self.assertRaises(ValueError): build_summary(training, feasibility)

  def test_integration_pass_does_not_make_failed_models_eligible(self):
    training, feasibility = artifacts()
    result = build_summary(training, feasibility, integration={'passed': True,
      'base_unchanged': True, 'diagnostic_only': True, 'artifacts': []},
      final_artifact_exists=True)
    self.assertTrue(result['saved_weight_integration']['passed'])
    self.assertEqual(result['development_selection_audit']['eligible_checkpoint_count'], 0)
    self.assertFalse(result['holdout']['quality_read_by_summarizer'])
    self.assertTrue(result['holdout']['final_artifact_exists'])

  def test_causal_json_chain_checks_hashes_without_reading_event_npz(self):
    with tempfile.TemporaryDirectory() as directory:
      amendment, manifest, report, receipt = causal_artifacts(directory)
      result = load_causal_event_summary(amendment, receipt=receipt)
      self.assertTrue(result['present'])
      self.assertTrue(result['report_sha_verified_against_manifest'])
      self.assertTrue(result['amendment_manifest_verified_against_training_receipt'])
      self.assertFalse(result['event_npz_read'])
      self.assertFalse(result['legacy_shard_events_used_for_training_memory'])
      self.assertEqual(result['report']['author']['confirmed_n'], 7)
      self.assertEqual(set(result['source_hashes']),
        {str(path.resolve()) for path in (amendment, manifest, report)})
      self.assertFalse((Path(directory)/'must_not_read_events.npz').exists())

  def test_causal_report_or_receipt_tampering_rejected(self):
    with tempfile.TemporaryDirectory() as directory:
      amendment, manifest, report, receipt = causal_artifacts(directory)
      report.write_text('{}')
      with self.assertRaisesRegex(ValueError, 'report SHA changed'):
        load_causal_event_summary(amendment, receipt=receipt)
    for change in ('amendment', 'manifest', 'missing_receipt_hash'):
      with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
        amendment, manifest, report, receipt = causal_artifacts(directory)
        if change == 'missing_receipt_hash':
          del receipt['hashes'][str(manifest.resolve())]
        else:
          path = amendment if change == 'amendment' else manifest
          path.write_text(path.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'training receipt'):
          load_causal_event_summary(amendment, receipt=receipt)

  def test_causal_manifest_and_report_require_absolute_paths(self):
    for relative_link in ('manifest', 'report'):
      with self.subTest(relative_link=relative_link), tempfile.TemporaryDirectory() as directory:
        amendment, manifest, report, receipt = causal_artifacts(directory)
        path = amendment if relative_link == 'manifest' else manifest
        data = json.loads(path.read_text())
        field = 'override_manifest' if relative_link == 'manifest' else 'report_file'
        data[field] = Path(data[field]).name
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'absolute path'):
          load_causal_event_summary(amendment)

  def test_causal_coverage_supersedes_legacy_without_claiming_input_causality(self):
    training, feasibility = artifacts()
    with tempfile.TemporaryDirectory() as directory:
      amendment, manifest, report, receipt = causal_artifacts(directory)
      causal = load_causal_event_summary(amendment, receipt=receipt)
      result = build_summary(training, feasibility,
        cache_manifest={'windows': 1528},
        cache_report={'parity_passed': True, 'coverage': {'old_event_n': 99}},
        pilot_report={'parity_passed': True, 'coverage': {'old_event_n': 1}},
        causal_event_override=causal)
    self.assertTrue(result['full_cache']['legacy_event_metadata_superseded'])
    self.assertFalse(result['full_cache']['legacy_event_coverage_is_training_event_input'])
    self.assertTrue(result['full_cache']['neural_parity_still_valid'])
    self.assertEqual(result['full_cache']['coverage'], {'old_event_n': 99})
    self.assertTrue(result['pilot']['legacy_event_metadata_superseded'])
    self.assertEqual(result['inherited_author_input_limitation'],
      'Same-reference author inputs are not online causal.')
    self.assertFalse(result['new_model_forward'])
    self.assertIn(AUTHOR_INPUT_LIMITATION, result['limitations'])


if __name__ == '__main__': unittest.main()
