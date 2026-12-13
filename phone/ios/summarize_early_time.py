"""Read-only description of completed two-arm early timing adaptation.

Only saved train/development aggregates, cache coverage and integration receipts
are read. No model load/forward, source test row, FINAL quality, optimization,
threshold change, selection replacement, phone access or original file edit.
The CLI writes only SUMMARY.json in a fresh requested output directory.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path


ARMS = ('early_time', 'early_time_split_memory')
PHONE_KEYS = ('author/phone_irregular', 'author/phone_confirmation_gap')
METRIC_COUNTS = ('n', 'near_n', 'false_wait_n', 'wait_n', 'premature_n', 'slot_n',
  'wrong_slot_n', 'position_n', 'position_l1_sum', 'position_exact_n', 'long_wait_n')
RELEASE_COUNTS = ('n', 'timing_label_n', 'near_target_n', 'earlier_reference_n', 'premature_n',
  'reliable_slot_n', 'wrong_slot_n', 'xy_target_n', 'correct_slot_xy_n', 'large_l1_gt2_n',
  'correct_slot_xy_l1_sum', 'near_slot_xy_within2_n', 'unknown_any_n', 'unknown_timing_n',
  'unknown_slot_n', 'unknown_xy_n')
RELEASE_SETS = ('baseline_immediate', 'candidate_immediate', 'newly_released',
  'retained_candidate', 'withdrawn_baseline')
AUTHOR_INPUT_LIMITATION = (
  'Unchanged author clean and auxiliary inputs inherit teacher-forced previous_action[p+1] '
  'from automatically inferred/backdated actions whose emission frames and offsets are not retained. '
  'Their original online availability is not established. This is a controlled comparison on common '
  'automatic reference inputs, not a causally verified online benchmark. The event sidecar does not '
  'repair those inherited neural inputs.'
)


def ratio(numerator, denominator):
  return numerator / denominator if denominator else None


def _sum_counts(objects, fields):
  counts = {field: sum(obj[field] for obj in objects) for field in fields}
  if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
         for value in counts.values()):
    raise ValueError('Nonfinite or negative source aggregate')
  return counts


def pool_groups(report, keys):
  """Pool numerator/counts, not an unweighted average of subgroup means."""
  keys = list(keys)
  if not keys or any(key not in report['groups'] for key in keys):
    raise ValueError('Required development scenario is absent')
  groups = [report['groups'][key] for key in keys]
  pooled = {'groups': keys, 'provided_n': sum(g['provided_n'] for g in groups),
    'timing_label_n': sum(g['timing_label_n'] for g in groups),
    'timing_unknown_n': sum(g['timing_unknown_n'] for g in groups),
    'clean_slotxy_mismatch_n': sum(g['clean_slotxy_mismatch_n'] for g in groups),
    'native_output_mismatch_n': sum(g['native_output_mismatch_n'] for g in groups),
    'failures': [key + ':' + failure for key, g in zip(keys, groups) for failure in g['failures']]}
  for side, model in enumerate(('baseline', 'candidate')):
    values = _sum_counts([g[model] for g in groups], METRIC_COUNTS)
    values['long_wait_known_timing_n'] = values.pop('long_wait_n')
    values['long_wait_all_n'] = sum(g['all_target_long_wait_n'][side] for g in groups)
    values.update(false_wait=ratio(values['false_wait_n'], values['near_n']),
      premature=ratio(values['premature_n'], values['wait_n']),
      wrong_slot=ratio(values['wrong_slot_n'], values['slot_n']),
      position_l1=ratio(values['position_l1_sum'], values['position_n']),
      long_wait_all=ratio(values['long_wait_all_n'], pooled['provided_n']))
    pooled[model] = values
  common_n = sum(g['common_correct_slot_n'] for g in groups)
  weighted = []
  for side in (0, 1):
    terms = []
    for group in groups:
      count, value = group['common_correct_slot_n'], group['common_correct_slot_l1'][side]
      if count and (value is None or not math.isfinite(value)):
        raise ValueError('Missing labeled common-slot spatial mean')
      terms.append(count * value if count else 0.)
    weighted.append(math.fsum(terms))
  pooled['common_correct_slot'] = {'n': common_n, 'position_l1_sum': weighted,
    'position_l1': [ratio(value, common_n) for value in weighted]}
  pooled['lane'] = {'n': sum(g['lane_n'] for g in groups),
    'opposite_lane_n': [sum(g['opposite_lane_n'][side] for g in groups) for side in (0, 1)]}
  pooled['long_wait_by_target'] = {bucket: {
    field: sum(g['long_wait_by_target'][bucket][field] for g in groups)
    for field in ('n', 'baseline', 'candidate')} for bucket in ('near', 'mid', 'wait', 'unknown')}
  for model in ('baseline', 'candidate'):
    if sum(bucket[model] for bucket in pooled['long_wait_by_target'].values()) != pooled[model]['long_wait_all_n']:
      raise ValueError('Long-wait count disagrees with bucket sum')
  pooled['release_counts'] = {}
  for kind in RELEASE_SETS:
    counts = _sum_counts([g['release_counts'][kind] for g in groups], RELEASE_COUNTS)
    counts.update(wrong_slot_rate=ratio(counts['wrong_slot_n'], counts['reliable_slot_n']),
      correct_slot_xy_l1_mean=ratio(counts['correct_slot_xy_l1_sum'], counts['correct_slot_xy_n']),
      large_l1_gt2_rate=ratio(counts['large_l1_gt2_n'], counts['correct_slot_xy_n']),
      fully_evaluable_n=counts['n'] - counts['unknown_any_n'])
    pooled['release_counts'][kind] = counts
  return pooled


def _rank(trial):
  loss = trial['development_loss']
  if not math.isfinite(loss):
    raise ValueError('Nonfinite development selection score')
  return loss, trial['step'], ARMS.index(trial['arm'])


def _key(trial):
  return None if trial is None else [trial['arm'], trial['step']]


def build_summary(training, feasibility, *, selection=None, cache_manifest=None,
                  cache_report=None, integration=None, pilot_report=None, final_artifact_exists=False,
                  causal_event_override=None):
  if training.get('both_arms_completed') is not True:
    raise ValueError('Wait until both registered training arms have completed')
  trials = training['trials']
  seen = [(trial['arm'], trial['step']) for trial in trials]
  expected = {(arm, step) for arm in ARMS for step in range(50, 301, 50)}
  if len(seen) != len(set(seen)) or set(seen) != expected:
    raise ValueError('Expected exactly the 12 registered checkpoint reports')
  snapshots = []
  endpoints = {}
  for trial in trials:
    report = trial['development']
    if bool(report['passed']) != (not report['failures']):
      raise ValueError('Reported acceptance disagrees with failures')
    author = pool_groups(report, PHONE_KEYS)
    bbd_keys = sorted(key for key in report['groups'] if key.startswith('bbd/'))
    badr = pool_groups(report, bbd_keys)
    if author['provided_n'] != 48 or badr['provided_n'] != 56:
      raise ValueError('The fixed author48/Badr56 development coverage changed')
    gain = author['baseline']['false_wait_n'] - author['candidate']['false_wait_n']
    if gain != report['near_wait_reduction']:
      raise ValueError('Reported author near-wait reduction is inconsistent')
    snapshot = {'arm': trial['arm'], 'step': trial['step'],
      'development_loss': trial['development_loss'], 'cohort_loss': trial.get('cohort_loss'),
      'passed': report['passed'], 'failures': report['failures'],
      'near_wait_reduction': gain, 'clean_slotxy_exact': report['clean_slotxy_exact']}
    snapshots.append(snapshot)
    if trial['step'] == 300:
      endpoints[trial['arm']] = {**snapshot, 'author_phone': author, 'badr': badr,
        'dense_control': report['groups'].get('author/dense'),
        'per_group_failures': {key: group['failures'] for key, group in report['groups'].items()}}
  # Audit the existing fixed-rule result; never overwrite it or prefer an
  # aesthetically nicer endpoint when an earlier checkpoint was selected.
  eligible = [trial for trial in trials if trial['development']['passed']]
  expected_best = min(eligible, key=_rank) if eligible else None
  recorded = training.get('best')
  rank_matches = _key(expected_best) == _key(recorded)
  if expected_best is not None and recorded is not None:
    rank_matches = rank_matches and _rank(expected_best) == _rank(recorded)
  selection_matches = _key(selection) == _key(recorded) and (selection is not None or recorded is None)
  if selection is not None and recorded is not None:
    selection_matches = selection_matches and all(selection.get(field) == recorded.get(field)
      for field in ('weights', 'weights_sha256', 'arm', 'step', 'development_loss'))
  full_cache = None
  if cache_manifest is not None:
    full_cache = {'windows': cache_manifest.get('windows'),
      'unique_source_frames': cache_manifest.get('unique_source_frames'),
      'base_sha256': cache_manifest.get('base_sha256'),
      'parity_passed': None if cache_report is None else cache_report.get('parity_passed'),
      'coverage': None if cache_report is None else cache_report.get('coverage'),
      'clock_rank_preflight': None if cache_report is None else cache_report.get('clock_rank_preflight'),
      'quality_metrics_computed': None if cache_report is None else cache_report.get('quality_metrics_computed'),
      'legacy_event_metadata_superseded': causal_event_override is not None,
      'legacy_event_coverage_is_training_event_input': False,
      'neural_parity_still_valid': None if cache_report is None else cache_report.get('parity_passed'),
      'coverage_interpretation': 'Legacy raw coverage is retained as provenance only. Its old-event identity/XY/confirmation counts are superseded by the causal event override and must not describe training event inputs. Neural replay parity is not online-causality proof.'}
  integrated = {'artifact_exists': integration is not None, 'passed': None,
    'meaning': 'Numerical saved-weight/full-model equivalence only, not development eligibility or tactical success'}
  if integration is not None:
    integrated.update(passed=integration.get('passed'), base_unchanged=integration.get('base_unchanged'),
      diagnostic_only=integration.get('diagnostic_only'),
      artifacts=[{'arm': artifact['arm'], 'artifact_role': artifact.get('artifact_role'),
        'weights_sha256': artifact.get('weights_sha256'), 'passed': artifact.get('passed'),
        'case_n': len(artifact.get('checks', [])),
        'time_projection_l2': artifact.get('time_projection_l2'),
        'delay_projection_l2': artifact.get('delay_projection_l2')} for artifact in integration.get('artifacts', [])])
  return {'summary_only': True, 'phone_used': False, 'new_model_forward': False,
    'source_test_quality_read': False, 'selection_modified': False,
    'training_kind': training.get('training_kind'), 'base_unchanged': training.get('base_unchanged'),
    'initial_parity': training.get('initial_parity'), 'fixed_endpoint_step': 300,
    'endpoints': endpoints, 'all_checkpoint_gates': snapshots,
    'development_selection_audit': {'eligible_checkpoint_count': len(eligible),
      'expected_fixed_rank_key': _key(expected_best), 'recorded_best_key': _key(recorded),
      'recorded_best_matches_fixed_rule': rank_matches,
      'selection_file_key': _key(selection), 'selection_file_matches_recorded_best': selection_matches,
      'action': 'read-only audit; no replacement, rescue or reselection'},
    'feasibility': {group: dict(feasibility['groups'][group]['counts']) for group in ('author_phone', 'bbd')},
    'full_cache': full_cache,
    'pilot': None if pilot_report is None else {'windows': pilot_report.get('windows'),
      'parity_passed': pilot_report.get('parity_passed'), 'coverage': pilot_report.get('coverage'),
      'legacy_event_metadata_superseded': causal_event_override is not None},
    'causal_event_override': causal_event_override if causal_event_override is not None else {
      'present': False, 'event_npz_read': False},
    'inherited_author_input_limitation': (causal_event_override.get('inherited_author_input_limitation')
      if causal_event_override is not None else None) or AUTHOR_INPUT_LIMITATION,
    'saved_weight_integration': integrated,
    'holdout': {'training_says_revealed': training.get('holdout_revealed'),
      'final_artifact_exists': bool(final_artifact_exists), 'quality_read_by_summarizer': False},
    'limitations': [
      'Clean slot/XY predictions are structurally retained, so unchanged aggregate spatial/card metrics are not evidence that newly released actions are safe.',
      'New releases must satisfy the existing reference timing/active-slot/XY masks, correct reference slot and XY within2 L1 cells; unknown means unproven, not successful.',
      'Author reference labels are original video-derived automatic annotations, not independent human tactical truth; the source benchmark mask meanings and numerical gates are unchanged.',
      AUTHOR_INPUT_LIMITATION,
      'Badr currently has zero near-release opportunities passing the existing reference masks and L1 gate with fixed actions; it is a non-regression development gate, not a required improvement cohort.',
      '122400 and Badr are already inspected development data used for this experiment selection, not new tests.',
      'Phone scenarios share anchors and BBD windows share events; counts are not independent battles or measured waiting seconds.',
      'The unchanged total-longwait gate may reject correctly increased waiting; near/mid/wait/unknown decompositions must be read together.',
      'Successful integration establishes numerical consistency only. It cannot rescue development gate failure or prove tactical defense or win-rate improvement.',
      'No source test rows or FINAL performance are read, and no new RL, model inference, phone experiment or selection is performed.'
    ]}


def _read(path):
  return json.loads(Path(path).read_text())


def _sha(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_causal_event_summary(amendment_path, *, receipt=None):
  """Read only amendment/manifest/report JSONs; never event NPZ or train rows.

  The training receipt binds amendment and manifest when available. The
  manifest binds its report SHA regardless; a missing or changed link fails.
  """
  amendment_path = Path(amendment_path)
  amendment = _read(amendment_path)
  manifest_path = Path(amendment['override_manifest'])
  if not manifest_path.is_absolute():
    raise ValueError('Causal override manifest must use its registered absolute path')
  source_hashes = {str(amendment_path.resolve()): _sha(amendment_path),
                   str(manifest_path.resolve()): _sha(manifest_path)}
  if receipt is not None:
    for path, actual in source_hashes.items():
      if receipt.get('hashes', {}).get(path) != actual:
        raise ValueError('Causal override differs from the training receipt: ' + path)
  manifest = _read(manifest_path)
  report_path = Path(manifest['report_file'])
  if not report_path.is_absolute():
    raise ValueError('Causal override report must use its registered absolute path')
  report_sha = _sha(report_path)
  if report_sha != manifest['report_sha256']:
    raise ValueError('Causal event coverage report SHA changed')
  source_hashes[str(report_path.resolve())] = report_sha
  if receipt is not None and str(report_path.resolve()) in receipt.get('hashes', {}):
    if receipt['hashes'][str(report_path.resolve())] != report_sha:
      raise ValueError('Causal event report differs from the training receipt')
  return {'present': True, 'amendment_file': str(amendment_path.resolve()),
    'amendment_sha256': source_hashes[str(amendment_path.resolve())],
    'manifest_file': str(manifest_path), 'manifest_sha256': source_hashes[str(manifest_path.resolve())],
    'manifest': manifest, 'report_file': str(report_path), 'report_sha256': report_sha,
    'report': _read(report_path), 'report_sha_verified_against_manifest': True,
    'amendment_manifest_verified_against_training_receipt': receipt is not None,
    'source_hashes': source_hashes, 'event_npz_read': False,
    'legacy_shard_events_used_for_training_memory': False,
    'inherited_author_input_limitation': amendment.get('inherited_author_input_limitation', AUTHOR_INPUT_LIMITATION)}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--experiment', type=Path, required=True)
  parser.add_argument('--output-dir', type=Path, required=True)
  parser.add_argument('--cache-manifest', type=Path)
  args = parser.parse_args()
  if args.output_dir.exists(): raise FileExistsError('Use a new summary directory')
  root = args.experiment
  training_path, feasibility_path = root/'TRAINING.json', root/'FEASIBILITY.json'
  # Training writes this complete artifact only after both fixed endpoints.
  training = _read(training_path)
  if not training.get('both_arms_completed'): raise ValueError('Training still incomplete')
  manifest_path = args.cache_manifest or root/'full/manifest.json'
  manifest = _read(manifest_path)
  report_path = Path(manifest['validation_report'])
  if not report_path.is_absolute(): report_path = manifest_path.parent / report_path
  if _sha(report_path) != manifest['validation_report_sha256']:
    raise ValueError('Full cache validation receipt changed')
  report = _read(report_path)
  def optional(name):
    path = root / name
    return _read(path) if path.exists() else None
  amendment_path = root/'CAUSAL_EVENT_AMENDMENT.json'
  receipt_path = root/'PRETRAIN_RECEIPT.json'
  causal = load_causal_event_summary(amendment_path,
    receipt=_read(receipt_path) if receipt_path.exists() else None) if amendment_path.exists() else None
  result = build_summary(training, _read(feasibility_path), selection=optional('SELECTION.json'),
    cache_manifest=manifest, cache_report=report, integration=optional('INTEGRATION.json'),
    pilot_report=optional('pilot/pilot_report.json'),
    final_artifact_exists=(root/'FINAL_EVALUATION.json').exists(), causal_event_override=causal)
  sources = [training_path, feasibility_path, manifest_path, report_path]
  sources += [root/name for name in ('SELECTION.json', 'INTEGRATION.json', 'pilot/pilot_report.json')
              if (root/name).exists()]
  result['source_artifact_sha256'] = {str(path.resolve()): _sha(path) for path in sources}
  if causal is not None:
    result['source_artifact_sha256'].update(causal['source_hashes'])
    if receipt_path.exists(): result['source_artifact_sha256'][str(receipt_path.resolve())] = _sha(receipt_path)
  args.output_dir.mkdir(parents=True, exist_ok=False)
  with (args.output_dir/'SUMMARY.json').open('x') as stream:
    json.dump(result, stream, indent=2, allow_nan=False)
  print(json.dumps({'summary_complete': True, 'output_dir': str(args.output_dir),
    'selection_audit': result['development_selection_audit'],
    'integration_passed': result['saved_weight_integration']['passed']}))


if __name__ == '__main__': main()
