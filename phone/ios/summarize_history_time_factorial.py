"""Describe the completed fixed factorial experiment; never selects or trains.

Reads completed aggregate development reports, not source test rows. A final
holdout result is summarized ONLY if main has already created FINAL_EVALUATION.
No inference, phone/network access, threshold fitting, selection replacement or
original artifact mutation. Use a new output directory for each summary.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path


CONTEXTS = ('full50', '10s_preferred')
TIMES = ('neutral', 'real')
PHONE_MODES = ('phone_irregular', 'phone_confirmation_gap')
CELLS = tuple(context + '__' + timing for context in CONTEXTS for timing in TIMES)
COUNTS = ('n', 'near_n', 'false_wait_n', 'wait_n', 'premature_n', 'slot_n',
          'wrong_slot_n', 'position_n', 'position_l1_sum', 'position_exact_n', 'long_wait_n')


def safe_ratio(numerator, denominator):
  return numerator / denominator if denominator else None


def pooled_phone(report):
  """Pool counts, never average subgroup means with unequal denominators."""
  groups = report['groups']
  if any(mode not in groups for mode in PHONE_MODES):
    raise ValueError('Both fixed phone scenarios are required')
  result = {}
  for model in ('baseline', 'candidate'):
    counts = {name: sum(groups[mode][model][name] for mode in PHONE_MODES) for name in COUNTS}
    if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
           for value in counts.values()):
      raise ValueError('Invalid aggregate counts')
    counts.update(false_wait=safe_ratio(counts['false_wait_n'], counts['near_n']),
                  premature=safe_ratio(counts['premature_n'], counts['wait_n']),
                  wrong_slot=safe_ratio(counts['wrong_slot_n'], counts['slot_n']),
                  position_l1=safe_ratio(counts['position_l1_sum'], counts['position_n']),
                  long_wait=safe_ratio(counts['long_wait_n'], counts['n']))
    result[model] = counts
  common_n = sum(groups[mode]['common_correct_slot_n'] for mode in PHONE_MODES)
  common_sums = []
  for side in (0, 1):
    values = []
    for mode in PHONE_MODES:
      group = groups[mode]
      n = group['common_correct_slot_n']
      mean = group['common_correct_slot_l1'][side]
      if n and (mean is None or not math.isfinite(mean)):
        raise ValueError('Missing common-correct-slot mean with nonzero label count')
      values.append(n * mean if n else 0.)
    common_sums.append(math.fsum(values))
  result['common_correct_slot'] = {'n': common_n, 'position_l1_sum': common_sums,
    'position_l1': [safe_ratio(value, common_n) for value in common_sums],
    'set_definition': 'Rows where baseline AND this candidate select the verified slot; sets can differ across candidates.'}
  result['lane'] = {'n': sum(groups[mode]['lane_n'] for mode in PHONE_MODES),
    'opposite_lane_n': [sum(groups[mode]['opposite_lane_n'][side] for mode in PHONE_MODES)
                        for side in (0, 1)]}
  result['long_wait_by_target'] = {}
  for bucket in ('near', 'mid', 'wait'):
    result['long_wait_by_target'][bucket] = {
      field: sum(groups[mode]['long_wait_by_target'][bucket][field] for mode in PHONE_MODES)
      for field in ('n', 'baseline', 'candidate')}
  for model in ('baseline', 'candidate'):
    if sum(result['long_wait_by_target'][bucket][model] for bucket in ('near', 'mid', 'wait')) != result[model]['long_wait_n']:
      raise ValueError('Long-wait bucket totals disagree')
  return result


def candidate_contrast(left, right, label):
  """Descriptive right-minus-left differences, not a new acceptance gate."""
  before, after = left['candidate'], right['candidate']
  for field in ('n', 'near_n', 'wait_n', 'slot_n', 'position_n'):
    if before[field] != after[field]:
      raise ValueError('Factorial contrast label denominators differ: ' + field)
  metrics = ('false_wait_n', 'premature_n', 'wrong_slot_n', 'position_l1_sum',
             'position_l1', 'position_exact_n', 'long_wait_n', 'false_wait', 'premature', 'wrong_slot')
  delta = {field: None if before[field] is None or after[field] is None else after[field] - before[field]
           for field in metrics}
  old_common, new_common = left['common_correct_slot'], right['common_correct_slot']
  old_mean, new_mean = old_common['position_l1'][1], new_common['position_l1'][1]
  return {'direction': label, 'difference': delta,
    'common_correct_slot': {'n': [old_common['n'], new_common['n']],
      'candidate_means': [old_mean, new_mean],
      'difference': None if old_mean is None or new_mean is None else new_mean - old_mean,
      'warning': 'Candidate-specific common sets may differ. This contrast is descriptive, not an identical-row spatial comparison.'},
    'long_wait_by_target': {bucket: right['long_wait_by_target'][bucket]['candidate'] -
      left['long_wait_by_target'][bucket]['candidate'] for bucket in ('near', 'mid', 'wait')}}


def fixed_rank(trial):
  value = trial['development_loss']
  if not math.isfinite(value): raise ValueError('Nonfinite development loss')
  return (value, trial['step'], CONTEXTS.index(trial['context_policy']), TIMES.index(trial['time_encoding']))


def build_summary(training, controls, *, selection=None, acceptance=None, final=None):
  if training.get('all_four_cells_completed') is not True:
    raise ValueError('Training is not complete; summary refuses partial runs')
  trials = training['trials']
  seen = set()
  for trial in trials:
    key = (trial['cell'], trial['step'])
    if key in seen: raise ValueError('Duplicate checkpoint report')
    seen.add(key)
    if trial['cell'] != trial['context_policy'] + '__' + trial['time_encoding']:
      raise ValueError('Cell name disagrees with factors')
  expected = {(cell, step) for cell in CELLS for step in range(100, 601, 100)}
  if seen != expected: raise ValueError('Expected all 24 predeclared checkpoint reports')
  endpoints = {}
  for trial in trials:
    if trial['step'] != 600: continue
    endpoints[trial['cell']] = {'step': 600, 'development_loss': trial['development_loss'],
      'passed': trial['development']['passed'], 'failures': trial['development']['failures'],
      'phone': pooled_phone(trial['development']),
      'per_mode_failures': {mode: trial['development']['groups'][mode]['failures']
                           for mode in trial['development']['groups']}}
  initial = {context: {'development_loss': controls[context]['development_loss'],
    'passed': controls[context]['development']['passed'],
    'failures': controls[context]['development']['failures'],
    'phone': pooled_phone(controls[context]['development'])} for context in CONTEXTS}
  contrasts = {}
  for context in CONTEXTS:
    contrasts[context + ':real_minus_neutral'] = candidate_contrast(
      endpoints[context + '__neutral']['phone'], endpoints[context + '__real']['phone'],
      'real - neutral, same history policy')
  for timing in TIMES:
    contrasts[timing + ':full_minus_short'] = candidate_contrast(
      endpoints['10s_preferred__' + timing]['phone'], endpoints['full50__' + timing]['phone'],
      'full50 - 10s_preferred, same added-time encoding')
  for cell, endpoint in endpoints.items():
    endpoint['trained_minus_same_context_initial'] = candidate_contrast(
      initial[cell.split('__')[0]]['phone'], endpoint['phone'], 'trained endpoint - same-context zero residual')
  eligible = [trial for trial in trials if trial['development']['passed']]
  expected_best = min(eligible, key=fixed_rank) if eligible else None
  recorded = training.get('best')
  expected_key = None if expected_best is None else [expected_best['cell'], expected_best['step']]
  recorded_key = None if recorded is None else [recorded['cell'], recorded['step']]
  matching_rank = expected_key == recorded_key
  if expected_best is not None and recorded is not None:
    matching_rank = matching_rank and fixed_rank(expected_best) == fixed_rank(recorded)
  selection_key = None if selection is None else [selection['cell'], selection['step']]
  selected_matches = selection_key == recorded_key and (selection is not None or recorded is None)
  if selection is not None and recorded is not None:
    selected_matches = selected_matches and all(selection.get(field) == recorded.get(field)
      for field in ('weights', 'weights_sha256', 'context_policy', 'time_encoding', 'development_loss'))
  return {'phone_used': False, 'summary_only': True, 'no_new_forward_pass': True,
    'training_kind': 'supervised factorial, not RL', 'original_base_unchanged': training.get('base_unchanged'),
    'fixed_endpoint_step': 600, 'initial_context_controls': initial, 'endpoints': endpoints,
    'factorial_contrasts': contrasts,
    'development_selection_audit': {'eligible_checkpoint_count': len(eligible),
      'fixed_rank_expected_key': expected_key, 'recorded_best_key': recorded_key,
      'recorded_best_matches_fixed_rule': matching_rank, 'selection_file_key': selection_key,
      'selection_file_matches_recorded_best': selected_matches,
      'effect_on_selection': 'read-only audit; no replacement or reselection'},
    'old_control_and_integration': {'acceptance_exists': acceptance is not None,
      'old_regression_passed': None if acceptance is None else acceptance.get('old_regression_passed'),
      'integration_passed': None if acceptance is None else acceptance.get('integration_passed')},
    'final_holdout': {'artifact_exists': final is not None, 'source_test_rows_read': False,
      'status': 'main already revealed final artifact' if final is not None else 'no final artifact; no holdout quality inspected',
      'passed': None if final is None else final.get('passed'),
      'failures': None if final is None else final.get('failures'),
      'holdout_revealed_once': None if final is None else final.get('holdout_revealed_once')},
    'immediate_release_exposure': {'computed': False,
      'reason': 'Saved aggregate slot/XY metrics do not identify delay<=2 subsets or newly released rows; no misleading reconstruction from overall wrong-slot rates.'},
    'limitations': [
      'Development group122400 has already been inspected. It is not a fresh test.',
      'Two phone scenarios reuse the same author anchors; windows are correlated, not independent games.',
      'Long-wait counts are prediction-window counts, not measured in-game waiting seconds.',
      'Demonstration slot/position mismatch is not proof of tactical defense error or win-rate change.',
      'Common-correct-slot spatial sets vary by candidate; weighted pooling is exact within each baseline/candidate comparison, not automatically across cells.',
      'The neutral cell removes only additional physical delta/age; original backbone time/position and validity remain.',
      'No phone, deployment, new RL updates, new holdout inference or model selection is performed by this summarizer.'
    ]}


def _number(value):
  return '不可评' if value is None else f'{value:.3f}'


def markdown(summary):
  lines = ['# 历史窗口 × 新增时间输入：固定离线对比', '',
    '只汇总已完成实验，不调参、不改选、不操作手机。四格均固定训练600步；下面只合并两种手机节奏，不把原生密集对照算作改善。', '',
    '| 固定600步组别 | 近期错等 | 过早 | 错牌槽 | 全部核验落点L1 | 共同正确槽L1 | 长等待建议 |',
    '|---|---:|---:|---:|---:|---:|---:|']
  baseline = summary['initial_context_controls']['full50']['phone']['baseline']
  lines.append(f"| 原模型完整历史基线 | {baseline['false_wait_n']}/{baseline['near_n']} | {baseline['premature_n']}/{baseline['wait_n']} | {baseline['wrong_slot_n']}/{baseline['slot_n']} | {_number(baseline['position_l1'])} ({baseline['position_n']}) | 随候选配对集合变化 | {baseline['long_wait_n']}/{baseline['n']} |")
  for cell in CELLS:
    p = summary['endpoints'][cell]['phone']; v = p['candidate']
    lines.append(f"| {cell} | {v['false_wait_n']}/{v['near_n']} | {v['premature_n']}/{v['wait_n']} | {v['wrong_slot_n']}/{v['slot_n']} | {_number(v['position_l1'])} ({v['position_n']}) | {_number(p['common_correct_slot']['position_l1'][1])} ({p['common_correct_slot']['n']}) | {v['long_wait_n']}/{v['n']} |")
  lines += ['', '括号为可评窗口数；空间单位是18×32棋盘的L1格数。不同格的“共同正确槽”样本集合可能不同，不能把其均值差当严格同样本因果效果。两个手机节奏复用相同作者锚点，窗口不是独立对局；开发录制组此前已查看，不是新盲测。', '', '## 固定终点门槛', '']
  for cell in CELLS:
    endpoint = summary['endpoints'][cell]
    lines.append(f"- {cell}：{'通过开发门槛' if endpoint['passed'] else '未通过'}；" + ('无失败项。' if not endpoint['failures'] else '、'.join(endpoint['failures']) + '。'))
  lines += ['', '## 配对因素差（后者减前者）', '',
    '| 对照方向 | 近期错等数差 | 过早数差 | 错槽数差 | 全部落点L1均值差 | 长等待数差 |',
    '|---|---:|---:|---:|---:|---:|']
  for name, contrast in summary['factorial_contrasts'].items():
    d = contrast['difference']
    lines.append(f"| {name} | {d['false_wait_n']} | {d['premature_n']} | {d['wrong_slot_n']} | {_number(d['position_l1'])} | {d['long_wait_n']} |")
  lines += ['', '负值代表该错误计数或偏差较少；不是节省的实际秒数，也不是统计显著性检验。完整JSON同时保留长等待在near/mid/wait目标中的分解、初始窗口对照和各格训练增量。', '',
    '## 选择与独立验收状态', '',
    f"开发选择记录符合固定排序：{summary['development_selection_audit']['recorded_best_matches_fixed_rule']}；选择文件一致：{summary['development_selection_audit']['selection_file_matches_recorded_best']}。", '',
    f"旧回归通过：{summary['old_control_and_integration']['old_regression_passed']}；完整模型整合通过：{summary['old_control_and_integration']['integration_passed']}；最终holdout通过：{summary['final_holdout']['passed']}。", '',
    'None表示尚无相应验收结论，不代表通过。没有最终文件时，不读取或推测133140成绩。逐行立即出牌/新增释放质量未计算：已保存聚合指标不足以恢复这些子集，不能用总体错槽率代替。', '',
    '这是作者回放与已核验视频状态的监督微调开发对照，不是RL，不证明真实防守或胜率改善。']
  return '\n'.join(lines) + '\n'


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--experiment', type=Path, required=True)
  parser.add_argument('--output-dir', type=Path, required=True)
  args = parser.parse_args()
  if args.output_dir.exists(): raise FileExistsError('Use a new summary output directory')
  def read(name, required=False):
    path = args.experiment / name
    if not path.exists():
      if required: raise FileNotFoundError(path)
      return None
    return json.loads(path.read_text())
  training = read('TRAINING.json', True)
  controls = read('INITIAL_CONTROLS.json', True)
  result = build_summary(training, controls, selection=read('SELECTION.json'),
    acceptance=read('ACCEPTANCE.json'), final=read('FINAL_EVALUATION.json'))
  sources = ['TRAINING.json', 'INITIAL_CONTROLS.json', 'SELECTION.json', 'ACCEPTANCE.json', 'FINAL_EVALUATION.json']
  result['source_artifact_sha256'] = {name: hashlib.sha256((args.experiment/name).read_bytes()).hexdigest()
    for name in sources if (args.experiment/name).exists()}
  args.output_dir.mkdir(parents=True, exist_ok=False)
  with (args.output_dir/'SUMMARY.json').open('x') as f: json.dump(result, f, indent=2, allow_nan=False)
  with (args.output_dir/'REPORT.md').open('x') as f: f.write(markdown(result))
  print(json.dumps({'summary_complete': True, 'output_dir': str(args.output_dir),
    'selection_audit': result['development_selection_audit'], 'final': result['final_holdout']}))


if __name__ == '__main__': main()
