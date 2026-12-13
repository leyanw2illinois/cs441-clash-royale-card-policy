"""Fixed offline cadence ablation and at-most-two supervised residual trials.

Validation chooses; a separate --phase final reveals the sealed group once.
Never connects to a device, changes original weights or authorizes deployment.
"""
import argparse
import hashlib
import io
import json
import lzma
import os
import socket
from pathlib import Path


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument('--experiment',type=Path,required=True)
  p.add_argument('--cache',type=Path,required=True)
  p.add_argument('--phase',choices=('ablation','train','final'),required=True)
  args=p.parse_args()
  output=args.experiment
  receipt=json.loads((output/'PROVENANCE.json').read_text())
  for source,expected in receipt['hashes'].items():
    if hashlib.sha256(Path(source).read_bytes()).hexdigest()!=expected:raise ValueError('Sealed experiment input changed: '+source)
  manifest=json.loads((args.cache/'manifest.json').read_text())
  records=json.loads((args.cache/'records.json').read_text())
  from cadence_repair_metrics import assess_views
  if args.phase=='ablation':
    report=assess_views(records,[r['original_prediction']for r in records],split='validation')
    report.update(phone_used=False,training_started=False,stage='10s_preferred_with_explicit_original_fallback',
      fallback_counts={s:sum(r.get('trim_rejected',False)for r in records if r['split']==s)for s in ('train','validation')})
    with (output/'validation_ablation.json').open('x')as f:json.dump(report,f,indent=2)
    if report['passed']:
      choice={'kind':'context_only','weights':None,'cache_manifest_sha256':hashlib.sha256((args.cache/'manifest.json').read_bytes()).hexdigest(),
        'validation':report,'final_holdout_not_revealed':True}
      with (output/'SELECTION.json').open('x')as f:json.dump(choice,f,indent=2)
    print(json.dumps(report),flush=True)
    return
  if args.phase=='final'and (output/'FINAL_EVALUATION.json').exists():raise FileExistsError('Holdout already revealed; do not reselect')
  if args.phase=='train'and (output/'SELECTION.json').exists():raise ValueError('A validated minimal selection already exists; do not train')
  os.environ.update(JAX_PLATFORMS='cpu',KATACR_CONTROL='none',KATACR_TAP_MODE='dry',MPLCONFIGDIR='/private/tmp/katacr-repair-train-mpl')
  os.environ.pop('KATACR_ENABLE_LIVE_TAPS',None)
  def offline(*a,**kw):raise OSError('offline repair forbids network or phone connections')
  socket.socket.connect=offline
  socket.create_connection=offline
  socket.getaddrinfo=offline
  import numpy as np
  import jax
  import jax.numpy as jnp
  from flax import serialization
  import optax
  from offline_bbd_runtime import load_shadow
  from cadence_action_adapter import initialize_adapter,forward_adapter,decode_heads
  from cadence_repair_loss import supervised_adapter_loss
  shadow=load_shadow(output)
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  runtime=shadow.PolicyRuntime(shadow.DEFAULT_CHECKPOINT_ROOT/shadow.DEFAULT_POLICY_RELATIVE,3,3.)
  base=runtime.train_state.params
  base_sha=hashlib.sha256(serialization.to_bytes(base)).hexdigest()
  if base_sha!=manifest['base_params_sha256']:raise ValueError('Original model mismatch')
  token_file=Path(manifest['tokens_file'])
  if hashlib.sha256(token_file.read_bytes()).hexdigest()!=manifest['tokens_sha256']:raise ValueError('Frozen features changed')
  tokens=np.load(token_file,allow_pickle=False)['tokens']
  author_n=len(records)
  # Only approved BBD training windows enter optimization. Existing Badr and
  # Davizzx are not used to pick either LR/checkpoint.
  if args.phase=='train':
    replay_cache=Path(__file__).resolve().parent/'test_out/bbd_chronological_next_20261015'
    rm=json.loads((replay_cache/'manifest.json').read_text())
    rt=Path(rm['tokens_file'])
    if rm['base_params_sha256']!=base_sha or hashlib.sha256(rt.read_bytes()).hexdigest()!=rm['tokens_sha256']:raise ValueError('BBD cache mismatch')
    rr=json.loads((replay_cache/'records.json').read_text())
    ri=[i for i,r in enumerate(rr)if r['split']=='train']
    bbd_tokens=np.load(rt,allow_pickle=False)['tokens'][ri]
    source_root=Path('/Users/leyanwang/tools/KataCR-bbd-states/20261015-final-compiled')
    sm=json.loads((source_root/'summary.json').read_text())
    episodes={}
    for item in sm['battles']:
      if item['battle_tag']not in {rr[i]['episode']for i in ri}:continue
      blob=Path(item['file']).read_bytes()
      if hashlib.sha256(blob).hexdigest()!=item['sha256']:raise ValueError('BBD source changed')
      episodes[item['battle_tag']]=np.load(io.BytesIO(lzma.decompress(blob)),allow_pickle=True).item()
    for i in ri:
      r=dict(rr[i]);episode=episodes[r['episode']]
      times=np.array([episode['rows'][j]['source_pts']for j in r['indices']],np.float32)
      dt=np.r_[0,np.diff(times)];age=times[-1]-times
      tf=np.zeros((50,3),np.float32)
      tf[:len(times)]=np.stack([np.log1p(dt/.2),np.log1p(age),np.ones(len(times))],-1)
      target=list(r['target'])
      if not r['target_verified']:target[0]=-1
      r.update(time_features=tf.tolist(),hand_cards=[int(c)for c in episode['state'][r['anchor']]['cards'][1:]],
        non_native=bool(np.any(dt[1:]>.21)),target=target)
      records.append(r)
    tokens=np.concatenate([tokens,bbd_tokens],axis=0)
  template={'block':base['StARBlock_5']['TransformerBlock_1'],'norm':base['LayerNorm_0'],
    'heads':{k:base[k]for k in ('Dense_3','Dense_4','Dense_5','Dense_6')}}
  last=np.asarray([r['actual_steps']-1 for r in records],np.int32)
  tf=np.asarray([r['time_features']for r in records],np.float32)
  hands=np.asarray([r['hand_cards']for r in records],np.int32)
  mask=np.asarray([r['non_native']for r in records],np.bool_)
  target=np.asarray([r['target']for r in records],np.int32)
  pm=np.asarray([r['position_ok']for r in records],np.bool_)
  @jax.jit
  def forward(params,x,lp,time,hand,gate):
    return forward_adapter(params,template,x,lp,time,hand,gate,runtime.config)
  @jax.jit
  def infer(params,x,lp,time,hand,gate):
    heads=forward(params,x,lp,time,hand,gate)
    decoded=decode_heads(heads,gate)
    return jnp.stack([decoded[k]for k in ('slot','y','x','delay')],-1)
  def predict(params,indexes):
    predictions=[]
    for start in range(0,len(indexes),32):
      b=indexes[start:start+32]
      predictions.extend(np.asarray(jax.device_get(infer(params,tokens[b],last[b],tf[b],hands[b],mask[b]))).tolist())
    return predictions
  def evaluate(params,split):
    indexes=np.array([i for i,r in enumerate(records[:author_n])if r['split']==split],np.int32)
    predictions=predict(params,indexes)
    selected=[records[i]for i in indexes]
    return assess_views(selected,predictions,split=split),predictions
  initial=initialize_adapter()
  # This checks implementation parity, not holdout quality or selection.
  check=np.array([i for i,r in enumerate(records[:author_n])if r['split']!='test'],np.int32)
  if predict(initial,check)!=[records[i]['original_prediction']for i in check]:
    raise ValueError('Zero-initialized adapter does not reproduce full-model cache')
  def loss_fn(params,x,lp,time,hand,gate,y,position_mask):
    h=forward(params,x,lp,time,hand,gate)
    return supervised_adapter_loss(h,y,position_mask)
  validate_loss=jax.jit(loss_fn)
  def validation_loss(params):
    ix=np.array([i for i,r in enumerate(records[:author_n])if r['split']=='validation'],np.int32)
    return float(np.mean([float(validate_loss(params,tokens[b],last[b],tf[b],hands[b],mask[b],target[b],pm[b]))for b in np.array_split(ix,max(1,(len(ix)+31)//32))]))
  if args.phase=='final':
    selection=json.loads((output/'SELECTION.json').read_text())
    if selection['cache_manifest_sha256']!=hashlib.sha256((args.cache/'manifest.json').read_bytes()).hexdigest():raise ValueError('Selection provenance differs')
    if selection['kind']=='context_only':params=initial
    elif selection['kind']=='residual':
      path=Path(selection['weights'])
      if hashlib.sha256(path.read_bytes()).hexdigest()!=selection['weights_sha256']:raise ValueError('Selected weights changed')
      params=serialization.from_bytes(initial,path.read_bytes())
    else:raise ValueError('No eligible candidate; holdout must stay sealed')
    report,predictions=evaluate(params,'test')
    report.update(phone_used=False,training_started=False,holdout_revealed_once=True,selection=selection,
      original_weights_unchanged=hashlib.sha256(serialization.to_bytes(base)).hexdigest()==base_sha)
    with(output/'FINAL_EVALUATION.json').open('x')as f:json.dump(report,f,indent=2)
    print(json.dumps(report),flush=True)
    return
  ablation=json.loads((output/'validation_ablation.json').read_text())
  if ablation['passed']:raise ValueError('Minimal no-training change passed; optional training not justified')
  weights_root=Path('/Users/leyanwang/tools/KataCR-temporal-adapters/20261015-cadence-repair')
  weights_root.mkdir(parents=True,exist_ok=False)
  with(output/'TRAINING_SETUP.json').open('x')as f:
    json.dump({'protocol_sha256':hashlib.sha256((output/'PROTOCOL.json').read_bytes()).hexdigest(),
      'provenance_sha256':hashlib.sha256((output/'PROVENANCE.json').read_bytes()).hexdigest(),
      'original_base_sha256':base_sha,'new_parameter_count':sum(int(x.size)for x in jax.tree_util.tree_leaves(initial)),
      'bbd_manifest_sha256':hashlib.sha256((replay_cache/'manifest.json').read_bytes()).hexdigest(),
      'bbd_tokens_sha256':rm['tokens_sha256'],
      'original_parameters_frozen':True,'train_counts':{'author':sum(r['split']=='train'and r['cohort']=='author'for r in records),
        'bbd':sum(r['split']=='train'and r['cohort']=='bbd'for r in records)},
      'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},f,indent=2)
  author_train=np.array([i for i,r in enumerate(records)if r['split']=='train'and r['cohort']=='author'and not r.get('trim_rejected',False)],np.int32)
  bbd_train=np.array([i for i,r in enumerate(records)if r['split']=='train'and r['cohort']=='bbd'],np.int32)
  histories=[];best=None
  for rate in (1e-4,3e-4):
    params=initial
    optimizer=optax.chain(optax.clip_by_global_norm(1),optax.adamw(rate,weight_decay=1e-4))
    opt_state=optimizer.init(params)
    @jax.jit
    def step(params,opt_state,x,lp,time,hand,gate,y,position):
      loss,gradient=jax.value_and_grad(loss_fn)(params,x,lp,time,hand,gate,y,position)
      updates,opt_state=optimizer.update(gradient,opt_state,params)
      return optax.apply_updates(params,updates),opt_state,loss
    rng=np.random.default_rng(20261015)
    for iteration in range(1,301):
      b=np.array([rng.choice(author_train if rng.random()<.8 else bbd_train)for _ in range(32)],np.int32)
      params,opt_state,loss=step(params,opt_state,tokens[b],last[b],tf[b],hands[b],mask[b],target[b],pm[b])
      if iteration%50:continue
      report,_=evaluate(params,'validation')
      value=validation_loss(params)
      item={'lr':rate,'step':iteration,'training_loss':float(loss),'validation_loss':value,'validation':report}
      histories.append(item)
      print(json.dumps({'lr':rate,'step':iteration,'loss':float(loss),'val_loss':value,'failures':report['failures']}),flush=True)
      better=(best is None or value<best['validation_loss']-1e-12 or
        (abs(value-best['validation_loss'])<=1e-12 and(iteration,rate)<(best['step'],best['lr'])))
      if report['passed']and better:
        path=weights_root/f'lr{rate}_step{iteration}.msgpack'
        path.write_bytes(serialization.to_bytes(params))
        restored=serialization.from_bytes(initial,path.read_bytes())
        if any(not np.array_equal(np.asarray(a),np.asarray(b))for a,b in zip(jax.tree_util.tree_leaves(params),jax.tree_util.tree_leaves(restored))):raise ValueError('Adapter serialization differs')
        best={'kind':'residual','lr':rate,'step':iteration,'validation_loss':value,'validation':report,
          'weights':str(path),'weights_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    # Keep the actual final failed trial even if no checkpoint qualified.
    (weights_root/f'final_lr{rate}.msgpack').write_bytes(serialization.to_bytes(params))
  result={'phone_used':False,'training_kind':'supervised_residual_not_RL','trials':histories,
    'base_sha256':base_sha,'base_unchanged':hashlib.sha256(serialization.to_bytes(base)).hexdigest()==base_sha,
    'trainable_parameters':sum(x.size for x in jax.tree_util.tree_leaves(initial)),
    'best':best,'final_holdout_revealed':False}
  with(output/'TRAINING.json').open('x')as f:json.dump(result,f,indent=2)
  if best:
    best.update(cache_manifest_sha256=hashlib.sha256((args.cache/'manifest.json').read_bytes()).hexdigest(),final_holdout_not_revealed=True)
    with(output/'SELECTION.json').open('x')as f:json.dump(best,f,indent=2)
  print(json.dumps({'completed':True,'selected':None if best is None else{'lr':best['lr'],'step':best['step']},'holdout_still_sealed':True}),flush=True)


if __name__=='__main__':main()
