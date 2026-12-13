"""Strict, pure offline acceptance for clean-action / timing-only repair.

Only labels in the explicitly supplied rows are examined. This module does not
load files, inspect another split, infer states, train, send input, or select a
model. Old aggregate metrics are retained AND immediate-release exposure is
checked separately: constant slot/XY outputs do not prove newly exposed plays
are good. Unknown evidence is unevaluable, never a successful safe release.
"""
from collections import defaultdict
from numbers import Integral

try:
  from cadence_repair_metrics import paired_check
except ModuleNotFoundError as exc:
  if exc.name != 'cadence_repair_metrics':
    raise
  from ios.cadence_repair_metrics import paired_check


PHONE_MODES = ('phone_irregular', 'phone_confirmation_gap')
_QUALITY_COUNTS = (
  'n', 'timing_label_n', 'near_target_n', 'earlier_reference_n', 'premature_n',
  'reliable_slot_n', 'wrong_slot_n', 'xy_target_n', 'correct_slot_xy_n',
  'large_l1_gt2_n', 'correct_slot_xy_l1_sum', 'near_slot_xy_within2_n', 'unknown_any_n',
  'unknown_timing_n', 'unknown_slot_n', 'unknown_xy_n',
)


def _integers(values, *, name):
  values = list(values)
  if len(values) != 4 or any(isinstance(value, bool) or not isinstance(value, Integral) for value in values):
    raise ValueError(name + ' must contain four integer slot/y/x/delay values')
  return [int(value) for value in values]


def _prediction(values):
  values = _integers(values, name='prediction')
  slot, y, x, delay = values
  if not (0 <= slot < 4 and 0 <= y < 32 and 0 <= x < 18 and 0 <= delay <= 20):
    raise ValueError('prediction outside original vocabulary')
  return values


def _normalize(record):
  target = _integers(record['target'], name='target')
  slot, y, x, delay = target
  if not (-1 <= slot < 4 and 0 <= delay <= 20):
    raise ValueError('target outside declared slot/delay vocabulary')
  cohort, mode = record['cohort'], record['mode']
  if cohort not in ('author', 'bbd') or not isinstance(mode, str) or not mode:
    raise ValueError('explicit author/bbd cohort and nonempty mode required')
  timing_known = bool(record.get('timing_target_mask', True))
  reference_verified = bool(record.get('target_verified', cohort == 'author'))
  requested_slot = bool(record.get('slot_target_mask', reference_verified))
  slot_known = timing_known and delay < 20 and reference_verified and requested_slot and slot >= 0
  requested_xy = bool(record.get('position_target_mask', record.get('position_ok', False)))
  xy_known = requested_xy and slot_known
  if xy_known and not (0 <= y < 32 and 0 <= x < 18):
    raise ValueError('reference XY outside the arena')
  normalized = {'target': [slot if slot_known else -1, y, x, delay], 'position_ok': xy_known}
  return normalized, {'timing_known': timing_known, 'slot_known': slot_known,
    'xy_known': xy_known, 'is_native': mode == 'dense' or
      ('non_native' in record and not bool(record['non_native']))}


def _finish_quality(counts):
  out = dict(counts)
  def ratio(n, d):
    return n / d if d else None
  out.update(wrong_slot_rate=ratio(out['wrong_slot_n'], out['reliable_slot_n']),
    correct_slot_xy_l1_mean=ratio(out['correct_slot_xy_l1_sum'], out['correct_slot_xy_n']),
    correct_slot_xy_large_rate=ratio(out['large_l1_gt2_n'], out['correct_slot_xy_n']),
    fully_evaluable_n=out['n'] - out['unknown_any_n'])
  return out


def _release_quality(indices, labels, metadata, predictions):
  counts = {name: 0 for name in _QUALITY_COUNTS}
  for i in indices:
    target, meta, pred = labels[i]['target'], metadata[i], predictions[i]
    counts['n'] += 1
    counts['timing_label_n'] += meta['timing_known']
    counts['near_target_n'] += meta['timing_known'] and target[3] <= 2
    counts['earlier_reference_n'] += meta['timing_known'] and target[3] > 2
    counts['premature_n'] += meta['timing_known'] and target[3] >= 10
    counts['reliable_slot_n'] += meta['slot_known']
    counts['wrong_slot_n'] += meta['slot_known'] and pred[0] != target[0]
    counts['xy_target_n'] += meta['xy_known']
    counts['unknown_timing_n'] += not meta['timing_known']
    counts['unknown_slot_n'] += not meta['slot_known']
    counts['unknown_xy_n'] += not meta['xy_known']
    counts['unknown_any_n'] += not (meta['timing_known'] and meta['slot_known'] and meta['xy_known'])
    if meta['xy_known'] and pred[0] == target[0]:
      distance = abs(pred[1] - target[1]) + abs(pred[2] - target[2])
      counts['correct_slot_xy_n'] += 1
      counts['correct_slot_xy_l1_sum'] += distance
      counts['large_l1_gt2_n'] += distance > 2
      counts['near_slot_xy_within2_n'] += meta['timing_known'] and target[3] <= 2 and distance <= 2
  return _finish_quality(counts)


def _group_releases(indices, labels, metadata, baseline, candidate):
  old = [i for i in indices if baseline[i][3] <= 2]
  new = [i for i in indices if candidate[i][3] <= 2]
  added = [i for i in new if baseline[i][3] > 2]
  retained = [i for i in new if baseline[i][3] <= 2]
  withdrawn = [i for i in old if candidate[i][3] > 2]
  return {'baseline_immediate': _release_quality(old, labels, metadata, baseline),
    'candidate_immediate': _release_quality(new, labels, metadata, candidate),
    'newly_released': _release_quality(added, labels, metadata, candidate),
    'retained_candidate': _release_quality(retained, labels, metadata, candidate),
    'withdrawn_baseline': _release_quality(withdrawn, labels, metadata, baseline)}


def compare_records(records, baseline, candidate, require_improvement=True):
  """Check a fixed candidate, not optimize or choose it.

  Group keys are ``cohort/mode``. Incomplete timing truth is reported, excluded
  only from label-based metrics, and still included in output invariance,
  all-target long-wait counts and release evidence checks. BBD never supplies
  the required author-phone gain. Final author-only inputs use the same rules.
  """
  records, baseline, candidate = list(records), list(baseline), list(candidate)
  if len(records) != len(baseline) or len(records) != len(candidate):
    raise ValueError('records and paired predictions must have identical lengths')
  baseline = [_prediction(values) for values in baseline]
  candidate = [_prediction(values) for values in candidate]
  keys = [(r['cohort'], r['episode'], r['anchor'], r['mode']) for r in records]
  if len(keys) != len(set(keys)):
    raise ValueError('duplicate cohort/episode/anchor/mode key')
  normalized = [_normalize(record) for record in records]
  labels, metadata = [row[0] for row in normalized], [row[1] for row in normalized]
  grouped = defaultdict(list)
  for i, record in enumerate(records):
    grouped[(record['cohort'], record['mode'])].append(i)
  groups, failures, near_gain = {}, [], 0
  if not records:
    failures.append('empty_coverage')
  for (cohort, mode), indices in sorted(grouped.items()):
    key = cohort + '/' + mode
    known = [i for i in indices if metadata[i]['timing_known']]
    report = paired_check([labels[i] for i in known], [baseline[i] for i in known], [candidate[i] for i in known])
    report.update(provided_n=len(indices), timing_label_n=len(known),
      timing_unknown_n=len(indices)-len(known), coverage_preserved=True)
    slotxy_errors = [i for i in indices if baseline[i][:3] != candidate[i][:3]]
    native_errors = [i for i in indices if metadata[i]['is_native'] and baseline[i] != candidate[i]]
    report['clean_slotxy_mismatch_n'] = len(slotxy_errors)
    report['native_output_mismatch_n'] = len(native_errors)
    if slotxy_errors: report['failures'].append('clean_slotxy_not_exact')
    if native_errors: report['failures'].append('native_output_not_exact')
    old_long = sum(baseline[i][3] >= 10 for i in indices)
    new_long = sum(candidate[i][3] >= 10 for i in indices)
    report['all_target_long_wait_n'] = [old_long, new_long]
    if new_long > old_long: report['failures'].append('total_long_wait_n')
    buckets = {}
    for bucket in ('near', 'mid', 'wait', 'unknown'):
      chosen = [i for i in indices if ('unknown' if not metadata[i]['timing_known'] else
        'near' if labels[i]['target'][3] <= 2 else 'mid' if labels[i]['target'][3] < 10 else 'wait') == bucket]
      buckets[bucket] = {'n': len(chosen),
        'baseline': sum(baseline[i][3] >= 10 for i in chosen),
        'candidate': sum(candidate[i][3] >= 10 for i in chosen)}
    report['long_wait_by_target'] = buckets
    release = _group_releases(indices, labels, metadata, baseline, candidate)
    report['release_counts'] = release
    added = release['newly_released']
    for field, name in (('earlier_reference_n', 'new_release_before_reference_window'),
                        ('unknown_any_n', 'new_release_unproven'),
                        ('wrong_slot_n', 'new_release_wrong_slot'),
                        ('large_l1_gt2_n', 'new_release_large_xy')):
      if added[field]: report['failures'].append(name)
    old_exposure, new_exposure = release['baseline_immediate'], release['candidate_immediate']
    for field in ('wrong_slot_n', 'large_l1_gt2_n', 'unknown_any_n'):
      if new_exposure[field] > old_exposure[field]:
        report['failures'].append('immediate_exposure_increased:' + field)
    report['passed'] = not report['failures']
    if cohort == 'author' and mode in PHONE_MODES:
      near_gain += report['baseline']['false_wait_n'] - report['candidate']['false_wait_n']
    groups[key] = report
    failures.extend(key + ':' + name for name in report['failures'])
  author_sets = {mode: {(r['episode'], r['anchor']) for r in records
    if r['cohort'] == 'author' and r['mode'] == mode} for mode in PHONE_MODES}
  if any(author_sets.values()):
    if not all(author_sets.values()) or author_sets[PHONE_MODES[0]] != author_sets[PHONE_MODES[1]]:
      failures.append('author_phone_anchor_coverage')
    dense = {(r['episode'], r['anchor']) for r in records if r['cohort'] == 'author' and r['mode'] == 'dense'}
    if dense and any(anchors != dense for anchors in author_sets.values()):
      failures.append('author_dense_phone_anchor_coverage')
  if require_improvement:
    if not all(author_sets.values()): failures.append('missing_author_phone_coverage')
    if near_gain < 1: failures.append('no_author_near_wait_improvement')
  all_indices = list(range(len(records)))
  return {'groups': groups, 'failures': failures, 'near_wait_reduction': near_gain,
    'passed': not failures, 'provided_n': len(records), 'require_author_improvement': bool(require_improvement),
    'release_counts': _group_releases(all_indices, labels, metadata, baseline, candidate),
    'clean_slotxy_exact': all(old[:3] == new[:3] for old, new in zip(baseline, candidate)),
    'label_source': 'Only explicitly passed rows; no additional state or split is loaded',
    'limitations': [
      'All-target long-wait nonincrease is the unchanged conservative engineering gate; it may reject correctly increased waiting.',
      'Near/mid/wait/unknown counts are prediction windows, not saved real seconds.',
      'Slot/XY equality alone does not establish safety; new release and immediate exposure gates are additional requirements.',
      'Unknown evidence is not a demonstrated error, but cannot pass proof-required release gates. Unknown-reason counts may overlap.',
      'Author reference labels are original video-derived automatic annotations, not independent human tactical truth; mask meaning is inherited from the source benchmark.',
      'Windows and phone modes may share source anchors. Demonstration agreement is not tactical ground truth or win-rate evidence.',
      'A call does not authorize deployment, change selection, reveal another split, or perform reinforcement learning.'
    ]}
