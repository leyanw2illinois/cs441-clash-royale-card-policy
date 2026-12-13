"""Hash-checked real author states with empirical phone cadence; offline only.

No new labels are inferred from failed phone play. Only observed capture gaps
augment sampling. Source frame-index / 5 is author time, not video PTS.
"""
import argparse
import hashlib
import io
import json
import lzma
import os
import socket
import tarfile
from pathlib import Path


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument('--output-dir',type=Path,required=True)
  p.add_argument('--cache-dir',type=Path,required=True)
  p.add_argument('--old-author-manifest',type=Path,required=True)
  args=p.parse_args()
  if not str(args.cache_dir.resolve()).startswith('/Users/leyanwang/tools/'):
    p.error('features must be outside Drive, under tools')
  args.output_dir.mkdir(parents=True,exist_ok=False)
  args.cache_dir.mkdir(parents=True,exist_ok=False)
  os.environ.update(JAX_PLATFORMS='cpu',KATACR_CONTROL='none',KATACR_TAP_MODE='dry',MPLCONFIGDIR='/private/tmp/katacr-cadence-mpl')
  os.environ.pop('KATACR_ENABLE_LIVE_TAPS',None)
  def offline(*a,**kw):raise OSError('cadence cache forbids network and phone connections')
  socket.socket.connect=offline
  socket.create_connection=offline
  socket.getaddrinfo=offline
  import numpy as np
  import jax
  import jax.numpy as jnp
  import flax.linen as nn
  from flax import serialization
  from offline_bbd_runtime import load_shadow
  from extract_bbd_states import offline_filter_units
  from phone_cadence_sampling import dense,phone_irregular,phone_confirmation_gap,trim_to_seconds,intervals_from_live_events
  shadow=load_shadow(args.output_dir)
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.policy.offline.dataset import build_feature
  from katacr.constants.label_list import idx2unit
  runtime=shadow.PolicyRuntime(shadow.DEFAULT_CHECKPOINT_ROOT/shadow.DEFAULT_POLICY_RELATIVE,3,3.)
  base=runtime.train_state.params
  base_sha=hashlib.sha256(serialization.to_bytes(base)).hexdigest()
  def encode(s,a,r,t,last):
    captured=[]
    def hook(next_fun,method_args,method_kwargs,context):
      if context.method_name=='__call__'and context.module.scope.path==('StARBlock_5','TransformerBlock_1'):
        captured.append(method_args[0])
      return next_fun(*method_args,**method_kwargs)
    with nn.intercept_methods(hook):heads=runtime.model.apply({'params':base},s,a,r,t,train=False)
    if len(captured)!=1:raise ValueError('ambiguous frozen feature capture')
    return captured[0],tuple(h[:,last]for h in heads)
  encoder=jax.jit(encode)
  archive=Path('/Users/leyanwang/tools/KataCR-full-transfer-20261010.tar.gz')
  old=json.loads(args.old_author_manifest.read_text())
  digest=hashlib.sha256()
  with archive.open('rb')as f:
    for chunk in iter(lambda:f.read(8*1024*1024),b''):digest.update(chunk)
  if digest.hexdigest()!=old['archive_sha256']or base_sha!=old['base_params_sha256']:raise ValueError('source provenance mismatch')
  train_members={e['member']:e for e in old['episodes']if e['cohort']=='author'and e['split']=='train'}
  if len(train_members)!=30:raise ValueError('expected original 30 unique train members')
  collection=Path(__file__).resolve().parent/'test_out/phone_collection_20261015'
  intervals=[]
  source_hashes={}
  for name in ('live01','live02'):
    file=collection/name/'events.jsonl'
    source_hashes[str(file)]=hashlib.sha256(file.read_bytes()).hexdigest()
    events=[json.loads(line)for line in file.read_text().splitlines()]
    intervals.extend(intervals_from_live_events(events))
  # The independently measured maximum captures a real blackout; do not add
  # it a second time if that scheduled interval is already longer.
  confirmation_gap=max(intervals)
  records=[]
  cache=[]
  episodes=[]
  with tarfile.open(archive,'r:gz')as tar:
    members=[m for m in tar.getmembers()if m.isfile()and '/katacr-golem-fixed/'in m.name and m.name.endswith('.npy.xz')]
    choices=[('train',m)for m in members if m.name in train_members]
    choices +=[(split,m)for split,group in (('validation','20240512_122400'),('test','20240512_133140'))
      for m in sorted(members,key=lambda x:x.name)if '/test/'in m.name and group in m.name]
    if sum(split=='validation'for split,_ in choices)!=2 or sum(split=='test'for split,_ in choices)!=2:
      raise ValueError('whole new recording groups must each contain two episodes')
    for episode_number,(split,member)in enumerate(choices):
      if member.size>64*1024*1024:raise ValueError('unexpected replay size')
      blob=tar.extractfile(member).read()
      episode_sha=hashlib.sha256(blob).hexdigest()
      if split=='train'and episode_sha!=train_members[member.name]['sha256']:raise ValueError('train episode changed')
      data=np.load(io.BytesIO(lzma.decompress(blob)),allow_pickle=True).item()
      states,actions=data['state'],data['action']
      plays=[i for i,a in enumerate(actions)if a['card_id']]
      previous=[{'card_id':0,'xy':None}]+list(actions[:-1])
      buckets={'near':[],'mid':[],'wait':[]}
      for anchor in range(392,plays[-1]+1,3):
        future=next(t for t in plays if t>=anchor)
        action=actions[future]
        slot=int(action['card_id'])
        xy=action['xy']
        if not 1<=slot<=4 or states[anchor]['cards'][slot]!=states[future]['cards'][slot]or not(0<=xy[0]<18 and 0<=xy[1]<32):continue
        delay=future-anchor
        buckets['near'if delay<=2 else'mid'if delay<10 else'wait'].append((anchor,future))
      feature_cache={}
      before=len(records)
      for bucket,options in buckets.items():
        for option_number in np.linspace(0,len(options)-1,min(4,len(options)),dtype=int)if options else []:
          anchor,future=options[int(option_number)]
          action=actions[future]
          target=[int(action['card_id'])-1,int(action['xy'][1]),int(action['xy'][0]),min(20,future-anchor)]
          seed=20261015+anchor+episode_number*10000
          plans={'dense':dense(anchor,plays),
            'phone_irregular':phone_irregular(anchor,plays,intervals_seconds=intervals,seed=seed),
            'phone_confirmation_gap':phone_confirmation_gap(anchor,plays,intervals_seconds=intervals,
              confirmation_gap_seconds=confirmation_gap,gap_after_steps=3,seed=seed)}
          views=[]
          for mode,plan in plans.items():
            views.append((mode,plan['indices'],False))
            if mode!='dense':
              try:trimmed=trim_to_seconds(plan['indices'],plays,10.)
              except ValueError as error:
                if str(error)!='physical window contains too few distinct real observations':raise
                views.append((mode+'_10s',plan['indices'],True))
              else:views.append((mode+'_10s',trimmed,False))
          for mode,indexes,trim_rejected in views:
            features=[]
            for index in indexes:
              if index not in feature_cache:
                state,_=offline_filter_units(states[index],idx2unit=idx2unit)
                feature_cache[index]=build_feature(state,previous[index])
              features.append(feature_cache[index])
            n=len(indexes)
            inputs=({k:runtime._pad([s[k]for s,a in features],50)for k in runtime.state_keys},
              {k:runtime._pad([a[k]for s,a in features],50)for k in runtime.action_keys},
              runtime._pad([np.float32(3)]*n,50),
              runtime._pad([np.int32(min(int(states[i]['time']),runtime.config.max_timestep))for i in indexes],50))
            tokens,heads=jax.device_get(encoder(*inputs,np.int32(n-1)))
            prediction=[int(np.argmax(h))for h in heads]
            times=np.asarray(indexes,np.float32)/5
            dt=np.r_[0,np.diff(times)]
            age=times[-1]-times
            tf=np.zeros((50,3),np.float32)
            tf[:n]=np.stack([np.log1p(dt/.2),np.log1p(age),np.ones(n)],-1)
            records.append({'cohort':'author','split':split,'episode':member.name,'mode':mode,
              'anchor':anchor,'indices':indexes,'target':target,'position_ok':True,'target_verified':True,
              'event_time':future,'actual_steps':n,'span_seconds':float(age[0]),
              'delta_seconds':dt.tolist(),'age_seconds':age.tolist(),'time_features':tf.tolist(),
              'hand_cards':[int(c)for c in states[anchor]['cards'][1:]],
              'non_native':bool(np.any(dt[1:]>.21))and not trim_rejected,'original_prediction':prediction,
              'trim_rejected':trim_rejected,'fallback_to_original_full_history':trim_rejected,
              'clock':'author_array_index_div5_not_video_PTS','sampling_seed':seed,
              'elixir':None if states[anchor]['elixir']is None else int(states[anchor]['elixir'])})
            cache.append(tokens[0])
      episodes.append({'cohort':'author','split':split,'member':member.name,'sha256':episode_sha,'examples':len(records)-before})
      print(json.dumps({'episode_finished':episode_number+1,'split':split,'records':len(records)}),flush=True)
  if hashlib.sha256(serialization.to_bytes(base)).hexdigest()!=base_sha:raise ValueError('original parameters mutated')
  token_path=args.cache_dir/'tokens.npz'
  np.savez_compressed(token_path,tokens=np.asarray(cache,np.float32))
  (args.output_dir/'records.json').write_text(json.dumps(records))
  manifest={'phone_used':False,'training_started':False,'episodes':episodes,'base_params_sha256':base_sha,
    'archive_sha256':digest.hexdigest(),'tokens_file':str(token_path.resolve()),'tokens_sha256':hashlib.sha256(token_path.read_bytes()).hexdigest(),
    'phone_interval_source_sha256':source_hashes,'phone_intervals':intervals,
    'confirmation_gap_seconds':confirmation_gap,'new_validation_group':'20240512_122400','final_holdout_group':'20240512_133140',
    'holdout_metrics_revealed':False,'author_pretrained_exposure_unknown':True,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
  (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2))
  print(json.dumps({'cache_complete':True,'records':len(records),'actual_episodes':len(episodes)}),flush=True)


if __name__=='__main__':main()
