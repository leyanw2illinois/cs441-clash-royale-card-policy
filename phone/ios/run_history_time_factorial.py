"""Paired offline history x added-physical-time experiment; never phone I/O.

Prepare independently re-encodes shortened BBD histories, train uses one shared
batch plan, and holdout is only accessible via a separate one-shot final phase.
"""
import argparse
import hashlib
import json
import os
import socket
from pathlib import Path


HERE = Path(__file__).resolve().parent
CONTEXTS = ('full50', '10s_preferred')
TIMES = ('neutral', 'real')


def sha(path):
  h = hashlib.sha256()
  with Path(path).open('rb') as f:
    for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(chunk)
  return h.hexdigest()


def write_new(path, value):
  with Path(path).open('x') as f: json.dump(value, f, indent=2, allow_nan=False)


def physical_features(time_features, encoding):
  import numpy as np
  if encoding not in TIMES: raise ValueError('unknown time encoding')
  out = np.asarray(time_features, np.float32).copy()
  if encoding == 'neutral': out[..., :2] = 0
  return out


def metric_record(record):
  """Independent-label masks do not silently become guessed target slots."""
  r = dict(record)
  r['target'] = list(record['target'])
  if not record.get('slot_target_mask', record.get('target_verified', True)):
    r['target'][0] = -1
  r['position_ok'] = bool(record.get('position_target_mask', record.get('position_ok', False)))
  if r['position_ok'] and r['target'][0] < 0: raise ValueError('spatial proof without slot')
  return r


def summarize(records, predictions, *, require_improvement=True, long_wait_gate=True):
  from cadence_repair_metrics import paired_check
  if len(records) != len(predictions): raise ValueError('unpaired prediction count')
  keys = [(r['episode'], r['anchor'], r['mode']) for r in records]
  if len(keys) != len(set(keys)): raise ValueError('duplicate paired key')
  groups, failures, improvement = {}, [], 0
  modes = sorted({r['mode'] for r in records})
  if not modes: failures.append('empty_coverage')
  if records and all(r.get('cohort') == 'author' for r in records) and set(modes) != {
      'dense', 'phone_irregular', 'phone_confirmation_gap'}:
    failures.append('missing_author_scenario_coverage')
  dense_anchors = {(r['episode'], r['anchor']) for r in records if r['mode'] == 'dense'}
  for mode in modes:
    ix = [i for i, r in enumerate(records) if r['mode'] == mode]
    rr = [metric_record(records[i]) for i in ix]
    old = [records[i]['baseline_prediction'] for i in ix]
    new = [list(map(int, predictions[i])) for i in ix]
    g = paired_check(rr, old, new)
    g['long_wait_by_target'] = {}
    for bucket in ('near', 'mid', 'wait'):
      jj = [j for j, r in enumerate(rr) if ('near' if r['target'][3] <= 2 else
        'mid' if r['target'][3] < 10 else 'wait') == bucket]
      g['long_wait_by_target'][bucket] = {'n': len(jj),
        'baseline': sum(old[j][3] >= 10 for j in jj), 'candidate': sum(new[j][3] >= 10 for j in jj)}
    if mode == 'dense':
      if old != new: g['failures'].append('native_not_identical')
    else:
      improvement += g['baseline']['false_wait_n'] - g['candidate']['false_wait_n']
      if long_wait_gate and g['candidate']['long_wait_n'] > g['baseline']['long_wait_n']:
        g['failures'].append('long_wait_n')
      if dense_anchors and {(r['episode'], r['anchor']) for r in rr} != dense_anchors:
        g['failures'].append('unpaired_anchor_coverage')
    groups[mode] = g
    failures.extend(mode + ':' + f for f in g['failures'])
  if require_improvement and improvement < 1: failures.append('no_near_wait_improvement')
  return {'groups': groups, 'false_wait_reduction': improvement, 'failures': failures,
    'passed': not failures, 'n': len(records)}


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--experiment', type=Path, required=True)
  p.add_argument('--phase', choices=('prepare', 'train', 'final'), required=True)
  args = p.parse_args()
  out = args.experiment
  protocol_path = out / 'PROTOCOL.json'
  protocol = json.loads(protocol_path.read_text())
  source_cache = HERE / 'test_out/phone_cadence_repair_20261015/cache_v2'
  bbd_cache = HERE / 'test_out/bbd_chronological_next_20261015'
  compiled = Path('/Users/leyanwang/tools/KataCR-bbd-states/20261015-final-compiled')
  cache_root = Path(protocol['storage']['raw_cache'])
  weights_root = Path(protocol['storage']['weights'])
  source_manifest = json.loads((source_cache/'manifest.json').read_text())
  if source_manifest['tokens_sha256'] != protocol['sources']['author_tokens_sha256']:
    raise ValueError('original author cache pin differs')
  if args.phase == 'prepare':
    if (out / 'DATA_MANIFEST.json').exists(): raise FileExistsError('prepared data already exists')
    cache_root.mkdir(parents=True, exist_ok=False)
  else:
    receipt = json.loads((out / 'PRETRAIN_RECEIPT.json').read_text())
    for path, expected in receipt['hashes'].items():
      if sha(path) != expected: raise ValueError('Frozen source changed: ' + path)
  os.environ.update(JAX_PLATFORMS='cpu', KATACR_CONTROL='none', KATACR_TAP_MODE='dry',
    MPLCONFIGDIR='/private/tmp/katacr-factorial-mpl')
  os.environ.pop('KATACR_ENABLE_LIVE_TAPS', None)
  def offline(*a, **kw): raise OSError('factorial experiment forbids phone/network')
  socket.socket.connect = offline; socket.create_connection = offline; socket.getaddrinfo = offline
  import numpy as np
  import jax
  import jax.numpy as jnp
  from flax import serialization
  import optax
  from offline_bbd_runtime import load_shadow
  from cadence_action_adapter import initialize_adapter, forward_adapter, decode_heads
  from cadence_repair_loss import supervised_adapter_loss
  shadow = load_shadow(out)
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  runtime = shadow.PolicyRuntime(shadow.DEFAULT_CHECKPOINT_ROOT / shadow.DEFAULT_POLICY_RELATIVE, 3, 3.)
  base = runtime.train_state.params
  base_sha = hashlib.sha256(serialization.to_bytes(base)).hexdigest()
  if base_sha != protocol['sources']['base_sha256']: raise ValueError('original weights mismatch')
  template = {'block': base['StARBlock_5']['TransformerBlock_1'], 'norm': base['LayerNorm_0'],
    'heads': {k: base[k] for k in ('Dense_3', 'Dense_4', 'Dense_5', 'Dense_6')}}
  initial = initialize_adapter()
  @jax.jit
  def forward(params, tokens, last, timing, hands, mask):
    return forward_adapter(params, template, tokens, last, timing, hands, mask, runtime.config)
  @jax.jit
  def infer(params, tokens, last, timing, hands, mask):
    d = decode_heads(forward(params, tokens, last, timing, hands, mask), mask)
    return jnp.stack([d[k] for k in ('slot', 'y', 'x', 'delay')], -1)
  def arrays(records):
    rows = [metric_record(r) for r in records]
    return {'last': np.asarray([r['actual_steps'] - 1 for r in records], np.int32),
      'time': np.asarray([r['time_features'] for r in records], np.float32),
      'hand': np.asarray([r['hand_cards'] for r in records], np.int32),
      'mask': np.asarray([r['non_native'] for r in records], np.bool_),
      'target': np.asarray([r['target'] for r in rows], np.int32),
      'position': np.asarray([r['position_ok'] for r in rows], np.bool_)}
  def predict(params, tokens, data, indexes, encoding):
    predictions = []
    for start in range(0, len(indexes), 32):
      b = indexes[start:start+32]
      pred = infer(params, tokens[b], data['last'][b], physical_features(data['time'][b], encoding),
        data['hand'][b], data['mask'][b])
      predictions.extend(np.asarray(jax.device_get(pred)).tolist())
    return predictions
  if args.phase == 'prepare':
    from history_time_dataset import load_author_context_cohorts, load_bbd_context_cohorts, build_encode_features
    from extract_bbd_states import offline_filter_units
    from katacr.policy.offline.dataset import build_feature
    from katacr.constants.label_list import idx2unit
    import flax.linen as nn
    author = load_author_context_cohorts(source_cache)
    bbd = load_bbd_context_cohorts(bbd_cache, compiled)
    def encode(states, actions, rtgs, timesteps, last):
      captured = []
      def hook(next_fun, aa, kk, context):
        if context.method_name == '__call__' and context.module.scope.path == ('StARBlock_5', 'TransformerBlock_1'):
          captured.append(aa[0])
        return next_fun(*aa, **kk)
      with nn.intercept_methods(hook):
        heads = runtime.model.apply({'params': base}, states, actions, rtgs, timesteps, train=False)
      if len(captured) != 1: raise ValueError('capture ambiguity')
      return captured[0], tuple(h[:, last] for h in heads)
    encode_jit = jax.jit(encode)
    for number, plan in enumerate(bbd['encode_plans']):
      features = build_encode_features(plan, build_feature,
        state_filter=lambda state: offline_filter_units(state, idx2unit=idx2unit)[0])
      n = len(plan['indices'])
      times = plan['game_timesteps']
      if len(times) != n: raise ValueError('selected source timestep count mismatch')
      inputs = ({k: runtime._pad([s[k] for s, a in features], 50) for k in runtime.state_keys},
        {k: runtime._pad([a[k] for s, a in features], 50) for k in runtime.action_keys},
        runtime._pad([np.float32(3)] * n, 50),
        runtime._pad([np.int32(min(int(t), runtime.config.max_timestep)) for t in times], 50))
      tokens, heads = jax.device_get(encode_jit(*inputs, np.int32(n-1)))
      row_index = plan['cohort_row']
      bbd['10s_preferred']['tokens'][row_index] = tokens[0]
      bbd['10s_preferred']['records'][row_index]['original_prediction'] = [int(np.argmax(h)) for h in heads]
      bbd['10s_preferred']['records'][row_index]['requires_encode'] = False
      if (number+1) % 10 == 0: print(json.dumps({'bbd_reencoded': number+1, 'total': len(bbd['encode_plans'])}), flush=True)
    contexts = {}
    for context in CONTEXTS:
      records = author[context]['records'] + bbd[context]['records']
      tokens = np.asarray(list(author[context]['tokens']) + list(bbd[context]['tokens']), np.float32)
      if tokens.shape != (len(records), 150, 192) or not np.isfinite(tokens).all(): raise ValueError('invalid real tokens')
      data = arrays(records)
      zero = predict(initial, tokens, data, np.arange(len(records)), 'real')
      for r, pp in zip(records, zero):
        if r.get('original_prediction') is not None and r['original_prediction'] != pp:
          raise ValueError('zero adapter differs from original cache')
        r['original_prediction'] = pp
      contexts[context] = (records, tokens)
    for i, full in enumerate(contexts['full50'][0]):
      short = contexts['10s_preferred'][0][i]
      if (full['episode'], full['anchor'], full['mode'], full['target']) != (short['episode'], short['anchor'], short['mode'], short['target']):
        raise ValueError('context source keys/targets differ')
      for r in (full, short): r['baseline_prediction'] = full['original_prediction']
    token_path = cache_root / 'tokens.npz'
    np.savez_compressed(token_path, **{c: contexts[c][1] for c in CONTEXTS})
    for c in CONTEXTS: write_new(out / (c + '_records.json'), contexts[c][0])
    old_bbd_manifest = json.loads((bbd_cache/'manifest.json').read_text())
    provenance = {str(p.resolve()): sha(p) for p in (source_cache/'manifest.json', source_cache/'records.json',
      Path(source_manifest['tokens_file']), bbd_cache/'manifest.json', bbd_cache/'records.json',
      Path(old_bbd_manifest['tokens_file']), compiled/'summary.json')}
    manifest = {'phone_used': False, 'base_sha256': base_sha, 'tokens_file': str(token_path),
      'tokens_sha256': sha(token_path), 'source_hashes': provenance, 'source_metadata': {
        'author': author.get('provenance', {}), 'bbd': bbd.get('provenance', {})},
      'reencoded_bbd_rows': len(bbd['encode_plans']), 'rows_per_context': len(contexts['full50'][0]),
      'author_final_holdout_quality_read': False,
      'counts': {c: {'train': sum(r['split']=='train' for r in contexts[c][0]),
        'development': sum(r['split']=='validation' for r in contexts[c][0]),
        'fallback': sum(r.get('fallback_to_original_full_history', False) for r in contexts[c][0]),
        'non_native': sum(r['non_native'] for r in contexts[c][0])} for c in CONTEXTS}}
    write_new(out / 'DATA_MANIFEST.json', manifest)
    paths = [protocol_path, out/'DATA_MANIFEST.json', *(out/(c+'_records.json') for c in CONTEXTS),
      Path(__file__), HERE/'history_time_dataset.py', HERE/'history_time_runtime.py',
      HERE/'cadence_action_adapter.py', HERE/'cadence_repair_loss.py', HERE/'cadence_repair_metrics.py']
    write_new(out/'PRETRAIN_RECEIPT.json', {'hashes': {**provenance, **{str(p.resolve()): sha(p) for p in paths}},
      'new_candidate_metrics_revealed': False})
    print(json.dumps({'prepared': True, 'rows_per_context': manifest['rows_per_context'],
      'bbd_reencoded': manifest['reencoded_bbd_rows']}), flush=True)
    return
  manifest = json.loads((out/'DATA_MANIFEST.json').read_text())
  token_path = Path(manifest['tokens_file'])
  if sha(token_path) != manifest['tokens_sha256']: raise ValueError('data tokens changed')
  with np.load(token_path, allow_pickle=False) as f: token_contexts = {c: f[c] for c in CONTEXTS}
  records = {c: json.loads((out/(c+'_records.json')).read_text()) for c in CONTEXTS}
  data = {c: arrays(records[c]) for c in CONTEXTS}
  @jax.jit
  def loss_fn(params, tokens, last, timing, hand, mask, target, position):
    return supervised_adapter_loss(forward(params, tokens, last, timing, hand, mask), target, position)
  def evaluate(params, context, encoding):
    ix = np.array([i for i, r in enumerate(records[context]) if r['cohort']=='author' and r['split']=='validation'], np.int32)
    pp = predict(params, token_contexts[context], data[context], ix, encoding)
    rr = [records[context][i] for i in ix]
    report = summarize(rr, pp)
    a = data[context]
    # One complete development batch keeps each masked head's denominator
    # global, rather than averaging per-minibatch label fractions.
    value = float(loss_fn(params, token_contexts[context][ix], a['last'][ix],
      physical_features(a['time'][ix], encoding), a['hand'][ix], a['mask'][ix], a['target'][ix], a['position'][ix]))
    return report, value, pp
  if args.phase == 'final':
    final_path = out/'FINAL_EVALUATION.json'
    if final_path.exists(): raise FileExistsError('sealed holdout already evaluated')
    selection = json.loads((out/'SELECTION.json').read_text())
    acceptance = json.loads((out/'ACCEPTANCE.json').read_text())
    if acceptance['selection_sha256'] != sha(out/'SELECTION.json'):
      raise ValueError('locked choice changed after verification')
    for file, expected in acceptance['verification_hashes'].items():
      if sha(file) != expected: raise ValueError('verification artifact changed')
    if not acceptance.get('old_regression_passed') or not acceptance.get('integration_passed'):
      raise ValueError('freeze/integration/old-control gates not complete')
    if sha(selection['weights']) != selection['weights_sha256']: raise ValueError('chosen weights changed')
    from history_time_dataset import load_author_context_cohorts
    cohorts = load_author_context_cohorts(source_cache, allowed_splits=('test',), allow_sealed_test=True)
    context, encoding = selection['context_policy'], selection['time_encoding']
    rr, tt = cohorts[context]['records'], np.asarray(cohorts[context]['tokens'], np.float32)
    params = serialization.from_bytes(initial, Path(selection['weights']).read_bytes())
    pp = predict(params, tt, arrays(rr), np.arange(len(rr)), encoding)
    report = summarize(rr, pp)
    report.update(phone_used=False, holdout_group='133140', holdout_revealed_once=True,
      selection=selection, selected_weights_sha256=selection['weights_sha256'], original_weights_unchanged=
      hashlib.sha256(serialization.to_bytes(base)).hexdigest()==base_sha)
    write_new(final_path, report)
    print(json.dumps({'final_passed': report['passed'], 'failures': report['failures']}), flush=True)
    return
  if (out/'TRAINING_SETUP.json').exists(): raise FileExistsError('training already started; do not duplicate')
  weights_root.mkdir(parents=True, exist_ok=False)
  eligible = np.asarray([i for i,r in enumerate(records['full50']) if r['split']=='train' and
    not records['10s_preferred'][i].get('fallback_to_original_full_history', False)], np.int32)
  author_ix = eligible[[records['full50'][i]['cohort']=='author' for i in eligible]]
  bbd_ix = eligible[[records['full50'][i]['cohort']=='bbd' for i in eligible]]
  rng = np.random.default_rng(20261015)
  batches = np.array([[rng.choice(author_ix if rng.random()<.8 else bbd_ix) for _ in range(32)] for _ in range(600)], np.int32)
  batch_path = cache_root/'shared_batch_indices.npy'
  np.save(batch_path, batches, allow_pickle=False)
  zero_parity = {}
  for context in CONTEXTS:
    a = data[context]
    for encoding in TIMES:
      pp = predict(initial, token_contexts[context], a, np.arange(len(records[context])), encoding)
      if pp != [r['original_prediction'] for r in records[context]]: raise ValueError('initial parity failed')
      zero_parity[context+'__'+encoding] = True
  write_new(out/'TRAINING_SETUP.json', {'protocol_sha256': sha(protocol_path), 'receipt_sha256': sha(out/'PRETRAIN_RECEIPT.json'),
    'shared_batches_sha256': sha(batch_path), 'shared_batches_file': str(batch_path), 'initial_parity': zero_parity,
    'source_base_sha256': base_sha, 'eligible_author_train_n': len(author_ix), 'eligible_bbd_train_n': len(bbd_ix),
    'uniform_excluded_train_fallback_n': sum(r['split']=='train' for r in records['full50'])-len(eligible),
    'parameter_count': sum(int(x.size) for x in jax.tree_util.tree_leaves(initial))})
  controls = {}
  for c in CONTEXTS:
    report, value, _ = evaluate(initial, c, 'real')
    controls[c] = {'development': report, 'development_loss': value,
      'neutral_and_real_equal_at_zero_residual': True}
  write_new(out/'INITIAL_CONTROLS.json', controls)
  histories, best = [], None
  optimizer = optax.chain(optax.clip_by_global_norm(1), optax.adamw(3e-4, weight_decay=1e-4))
  @jax.jit
  def step(params, opt_state, tokens, last, timing, hand, mask, target, position):
    loss, grad = jax.value_and_grad(loss_fn)(params, tokens, last, timing, hand, mask, target, position)
    updates, opt_state = optimizer.update(grad, opt_state, params)
    return optax.apply_updates(params, updates), opt_state, loss
  for context in CONTEXTS:
    for encoding in TIMES:
      cell = context + '__' + encoding
      params, state = initial, optimizer.init(initial)
      a = data[context]
      timing = physical_features(a['time'], encoding)
      for iteration, b in enumerate(batches, 1):
        params, state, loss = step(params, state, token_contexts[context][b], a['last'][b], timing[b],
          a['hand'][b], a['mask'][b], a['target'][b], a['position'][b])
        if iteration % 100: continue
        report, value, pp = evaluate(params, context, encoding)
        item = {'cell': cell, 'context_policy': context, 'time_encoding': encoding, 'step': iteration,
          'training_loss': float(loss), 'development_loss': value, 'development': report}
        histories.append(item)
        print(json.dumps({'cell': cell, 'step': iteration, 'loss': float(loss), 'dev_loss': value,
          'wait_reduction': report['false_wait_reduction'], 'failures': report['failures']}), flush=True)
        rank = (value, iteration, CONTEXTS.index(context), TIMES.index(encoding))
        if report['passed'] and (best is None or rank < tuple(best['selection_rank'])):
          path = weights_root/(cell+'_step'+str(iteration)+'.msgpack')
          blob = serialization.to_bytes(params)
          with path.open('xb') as f: f.write(blob)
          restored = serialization.from_bytes(initial, path.read_bytes())
          if any(not np.array_equal(np.asarray(a),np.asarray(b)) for a,b in zip(jax.tree_util.tree_leaves(params),jax.tree_util.tree_leaves(restored))):
            raise ValueError('serialization roundtrip mismatch')
          best = dict(item, weights=str(path), weights_sha256=sha(path), selection_rank=rank,
            original_base_sha256=base_sha, eligible_for_deployment=False, integration_passed=False, old_regression_passed=False)
      with (weights_root/(cell+'_final.msgpack')).open('xb') as f: f.write(serialization.to_bytes(params))
  result = {'phone_used': False, 'kind': 'supervised_not_RL', 'trials': histories, 'best': best,
    'base_unchanged': hashlib.sha256(serialization.to_bytes(base)).hexdigest()==base_sha,
    'final_holdout_revealed': False, 'all_four_cells_completed': True}
  write_new(out/'TRAINING.json', result)
  if best: write_new(out/'SELECTION.json', best)
  print(json.dumps({'completed': True, 'selected': None if best is None else (best['cell'], best['step']),
    'holdout_still_sealed': True}), flush=True)


if __name__ == '__main__': main()
