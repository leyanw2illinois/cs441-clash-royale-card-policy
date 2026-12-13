"""Registered two-arm early-time supervised experiment; offline, no phone.

Requires a successful real-window pilot and a hash-checked full per-frame bank.
Only additional timing parameters are optimized; original action outputs stay.
"""
import argparse
import hashlib
import json
import os
import socket
from pathlib import Path


HERE=Path(__file__).resolve().parent
ARMS=('early_time','early_time_split_memory')
EVENT_KEYS=('card_ids','xy','xy_verified','source_times','confirmation_times','verified')


def sha(path):
  h=hashlib.sha256()
  with Path(path).open('rb')as f:
    for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
  return h.hexdigest()


def write_new(path,value):
  with Path(path).open('x')as f:json.dump(value,f,indent=2,allow_nan=False)


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument('--experiment',type=Path,required=True)
  p.add_argument('--cache-manifest',type=Path)
  args=p.parse_args()
  out=args.experiment
  protocol_path=out/'PROTOCOL.json'
  protocol=json.loads(protocol_path.read_text())
  amendment_path=out/'CAUSAL_EVENT_AMENDMENT.json'
  amendment=json.loads(amendment_path.read_text())
  if not amendment.get('registered_before_optimization_or_candidate_quality'):
    raise ValueError('causal event repair must be registered before candidate quality')
  if (out/'TRAINING_SETUP.json').exists():raise FileExistsError('training already started; never duplicate')
  pilot_path=out/'pilot'/'pilot_report.json'
  pilot=json.loads(pilot_path.read_text())
  if not pilot.get('parity_passed')or pilot['windows']!=32:raise ValueError('actual-window pilot must pass before optimization')
  manifest_path=args.cache_manifest or out/'full'/'manifest.json'
  os.environ.update(JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',KATACR_CONTROL='none',KATACR_TAP_MODE='dry',
    MPLCONFIGDIR='/private/tmp/katacr-early-train-mpl')
  os.environ.pop('KATACR_ENABLE_LIVE_TAPS',None)
  def offline(*a,**kw):raise OSError('early-time training forbids phone/network access')
  socket.socket.connect=offline;socket.create_connection=offline;socket.getaddrinfo=offline
  import numpy as np
  import jax
  import jax.numpy as jnp
  from flax import serialization
  import optax
  from offline_bbd_runtime import load_shadow
  from early_time_cache_data import load_cached_experiment,position_embedding_key
  from early_time_multiscale import initialize_early_time,forward_early_time,decode_early_time
  from early_time_acceptance import compare_records
  from early_time_causal_events import load_causal_override
  cache=load_cached_experiment(manifest_path,materialize=True)
  cache_manifest=cache['manifest']
  for file,expected in cache_manifest['source_hashes'].items():
    if sha(file)!=expected:raise ValueError('cache source changed: '+file)
  validation_path=Path(cache_manifest['validation_report'])
  if sha(validation_path)!=cache_manifest['validation_report_sha256']:
    raise ValueError('cache validation receipt changed')
  if not json.loads(validation_path.read_text()).get('parity_passed'):
    raise ValueError('full frame cache did not pass all-window replay validation')
  rows=cache['records']
  if any(r['split']not in('train','validation')for r in rows):raise ValueError('sealed test in training inputs')
  shadow=load_shadow(out)
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  runtime=shadow.PolicyRuntime(shadow.DEFAULT_CHECKPOINT_ROOT/shadow.DEFAULT_POLICY_RELATIVE,3,3.)
  base=runtime.train_state.params
  base_sha=hashlib.sha256(serialization.to_bytes(base)).hexdigest()
  if base_sha!=protocol['base_sha256']:raise ValueError('original weights mismatch')
  path=position_embedding_key(base);position=base
  for key in path:position=position[key]
  if not np.array_equal(np.asarray(position),cache['position_embedding']):raise ValueError('position embedding differs')
  template={'blocks':[base['StARBlock_'+str(i)]['TransformerBlock_1']for i in range(6)],
    'norm':base['LayerNorm_0'],'heads':{k:base[k]for k in('Dense_3','Dense_4','Dense_5','Dense_6')},
    'position_embedding':position}
  data={k:np.asarray(cache[k])for k in('initial_global_posfree','local_projections','last_positions','source_times','non_native')}
  event_manifest=Path(amendment['override_manifest'])
  causal=load_causal_override(event_manifest,manifest_path)
  data['events']={k:np.asarray(causal['events'][k])for k in EVENT_KEYS}
  data['clean']={k:np.asarray(cache['clean_outputs'][k])for k in('slot','y','x','delay')}
  data['target']=np.asarray([r['target'][3]for r in rows],np.int32)
  ev=data['events'];known=ev['verified'].astype(bool)
  bad=known&((ev['card_ids']<0)|(ev['card_ids']>=11)|(ev['card_ids']==1)|
    ~np.isfinite(ev['source_times'])|~np.isfinite(ev['confirmation_times'])|
    (ev['source_times']<0)|(ev['confirmation_times']<ev['source_times']-1e-9))
  if np.any(bad):raise ValueError('invalid confirmed event in shared inputs; neither arm may hide it')
  if np.any(ev['xy_verified']&~known):raise ValueError('spatial event without available identity proof')
  xy=ev['xy']
  xy_bad=(~np.isfinite(xy).all(axis=-1))|(xy[...,0]<0)|(xy[...,0]>=18)|(xy[...,1]<0)|(xy[...,1]>=32)
  if np.any(ev['xy_verified']&xy_bad):raise ValueError('invalid verified spatial event in shared inputs')
  if np.any((data['target']<0)|(data['target']>20)):raise ValueError('invalid timing target')
  if any(not r.get('timing_target_mask',True)for r in rows):raise ValueError('this registered cache requires known timing labels')
  clock=data['source_times'];last=data['last_positions']
  recent_count=np.sum((np.arange(50)[None]<=last[:,None])&
    (clock>=clock[np.arange(len(rows)),last,None]-10.-1e-9),axis=1)
  eligible=[i for i,r in enumerate(rows)if r['split']=='train'and recent_count[i]>=4]
  author=np.asarray([i for i in eligible if rows[i]['cohort']=='author'],np.int32)
  bbd=np.asarray([i for i in eligible if rows[i]['cohort']=='bbd'],np.int32)
  dev=np.asarray([i for i,r in enumerate(rows)if r['split']=='validation'],np.int32)
  author_dev=np.asarray([i for i in dev if rows[i]['cohort']=='author'and rows[i]['mode']!='dense'],np.int32)
  bbd_dev=np.asarray([i for i in dev if rows[i]['cohort']=='bbd'],np.int32)
  if (len(author_dev),len(bbd_dev),len(dev),len(rows))!=(48,56,128,1528):raise ValueError('development/source coverage changed')
  rng=np.random.default_rng(20261015)
  batches=np.asarray([[rng.choice(author if rng.random()<.8 else bbd)for _ in range(16)]for _ in range(300)],np.int32)
  weights=Path(protocol['storage']['weights']);weights.mkdir(parents=True,exist_ok=False)
  batch_path=weights/'shared_batches.npy';np.save(batch_path,batches,allow_pickle=False)
  sources=[protocol_path,amendment_path,event_manifest,Path(causal['manifest']['events_file']),
    HERE/'early_time_causal_events.py',out/'PILOT_PROTOCOL.json',out/'FEASIBILITY.json',pilot_path,manifest_path,
    Path(__file__),HERE/'early_time_multiscale.py',HERE/'early_time_cache_data.py',HERE/'early_time_acceptance.py',
    HERE/'build_early_time_cache.py']
  receipt={'hashes':{str(f.resolve()):sha(f)for f in sources},'new_candidate_scores_seen':False}
  write_new(out/'PRETRAIN_RECEIPT.json',receipt)
  def inputs(ix):
    return (data['initial_global_posfree'][ix],data['local_projections'][ix],last[ix],clock[ix],
      {k:v[ix]for k,v in data['events'].items()},cache['padding'],data['non_native'][ix],
      {k:v[ix]for k,v in data['clean'].items()})
  def timing_loss(delay,target):
    ce=optax.softmax_cross_entropy_with_integer_labels(delay,target).mean()
    denominator=jax.scipy.special.logsumexp(delay,axis=-1)
    near=jax.scipy.special.logsumexp(delay[:,:3],axis=-1)-denominator
    later=jax.scipy.special.logsumexp(delay[:,3:],axis=-1)-denominator
    flag=(target<=2).astype(jnp.float32)
    return ce-(flag*near+(1-flag)*later).mean()
  all_reports=[];best=None;initial_parity={}
  setup={'base_sha256':base_sha,'protocol_sha256':sha(protocol_path),'manifest_sha256':sha(manifest_path),
    'shared_batches_sha256':sha(batch_path),'shared_batches_file':str(batch_path),
    'causal_event_manifest_sha256':sha(event_manifest),'causal_event_amendment_sha256':sha(amendment_path),
    'author_memory_evidence':'source-state hand rotation corroboration, not independent human annotation',
    'uniform_eligible_train':{'author':len(author),'bbd':len(bbd)},
    'excluded_short_recent_training':sum(r['split']=='train'for r in rows)-len(eligible),
    'development_rows':len(dev),'phone_used':False,'original_parameters_frozen':True}
  write_new(out/'TRAINING_SETUP.json',setup)
  for arm in ARMS:
    params=initialize_early_time(arm=arm)
    @jax.jit
    def forward(params,initial,local,lp,times,events,padding,mask,clean):
      return forward_early_time(params,template,initial,local,lp,times,events,padding,mask,runtime.config,
        arm=arm,clean_outputs=clean)
    @jax.jit
    def infer(params,*aa):
      d=decode_early_time(forward(params,*aa))
      return jnp.stack([d[k]for k in('slot','y','x','delay')],-1)
    def predict(params,ix):
      pp=[]
      for start in range(0,len(ix),16):
        b=ix[start:start+16]
        pp.extend(np.asarray(jax.device_get(infer(params,*inputs(b)))).tolist())
      if any(any(v<0 for v in p)for p in pp):raise ValueError('invalid/nonfinite prediction')
      return pp
    @jax.jit
    def loss_fn(params,initial,local,lp,times,events,padding,mask,clean,target):
      return timing_loss(forward(params,initial,local,lp,times,events,padding,mask,clean)['delay'],target)
    zero=predict(params,np.arange(len(rows)))
    if zero!=[r['baseline_prediction']for r in rows]:raise ValueError('zero-output adapter does not match original baseline')
    initial_parity[arm]=True
    optimizer=optax.chain(optax.clip_by_global_norm(1),optax.adamw(3e-4,weight_decay=1e-4))
    opt_state=optimizer.init(params)
    @jax.jit
    def step(params,opt_state,*aa):
      loss,grad=jax.value_and_grad(loss_fn)(params,*aa)
      updates,opt_state=optimizer.update(grad,opt_state,params)
      return optax.apply_updates(params,updates),opt_state,loss
    for iteration,b in enumerate(batches,1):
      params,opt_state,loss=step(params,opt_state,*inputs(b),data['target'][b])
      if not bool(jnp.isfinite(loss)):raise ValueError('nonfinite training loss; no retry or deployment')
      if iteration%50:continue
      pp=predict(params,dev)
      report=compare_records([rows[i]for i in dev],[rows[i]['baseline_prediction']for i in dev],pp,require_improvement=True)
      values=[float(loss_fn(params,*inputs(ix),data['target'][ix]))for ix in(author_dev,bbd_dev)]
      value=.8*values[0]+.2*values[1]
      if not np.isfinite(value):raise ValueError('nonfinite development loss')
      item={'arm':arm,'step':iteration,'training_loss':float(loss),'development_loss':value,
        'cohort_loss':{'author':values[0],'bbd':values[1]},'development':report,
        'new_parameter_count':sum(int(v.size)for v in jax.tree_util.tree_leaves(params))}
      all_reports.append(item)
      print(json.dumps({'arm':arm,'step':iteration,'loss':float(loss),'dev_loss':value,
        'wait_reduction':report['near_wait_reduction'],'failures':report['failures']}),flush=True)
      rank=(value,iteration,ARMS.index(arm))
      if report['passed']and(best is None or rank<tuple(best['selection_rank'])):
        file=weights/(arm+'_step'+str(iteration)+'.msgpack')
        with file.open('xb')as f:f.write(serialization.to_bytes(params))
        restored=serialization.from_bytes(initialize_early_time(arm=arm),file.read_bytes())
        if any(not np.array_equal(np.asarray(a),np.asarray(b))for a,b in zip(jax.tree_util.tree_leaves(params),jax.tree_util.tree_leaves(restored))):
          raise ValueError('serialization roundtrip differs')
        best=dict(item,weights=str(file),weights_sha256=sha(file),selection_rank=rank,eligible_for_deployment=False,
          base_sha256=base_sha,cache_manifest_sha256=sha(manifest_path),final_holdout_unrevealed=True)
    final=weights/(arm+'_final.msgpack')
    with final.open('xb')as f:f.write(serialization.to_bytes(params))
  unchanged=hashlib.sha256(serialization.to_bytes(base)).hexdigest()==base_sha
  if not unchanged:raise ValueError('original parameters mutated')
  for file,expected in receipt['hashes'].items():
    if sha(file)!=expected:raise ValueError('registered input changed during optimization')
  result={'phone_used':False,'training_kind':'offline supervised timing only, not RL','both_arms_completed':True,
    'base_unchanged':unchanged,'initial_parity':initial_parity,'trials':all_reports,'best':best,'holdout_revealed':False,
    'causal_event_override_used':True,'causal_event_manifest_sha256':sha(event_manifest),
    'author_data_online_causality_proven':False,'original_default_changed':False}
  write_new(out/'TRAINING.json',result)
  if best:write_new(out/'SELECTION.json',best)
  print(json.dumps({'completed':True,'selected':None if best is None else[best['arm'],best['step']],
    'holdout_still_sealed':True}),flush=True)


if __name__=='__main__':main()
