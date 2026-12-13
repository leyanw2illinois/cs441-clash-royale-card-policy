"""Offline original-model rule comparison on hash-checked author feature cache."""
import argparse
import hashlib
import io
import json
import lzma
import os
import socket
import tarfile
from pathlib import Path
from compare_elixir_release import score


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument('--cache-dir',type=Path,required=True)
  p.add_argument('--output-dir',type=Path,required=True)
  args=p.parse_args()
  args.output_dir.mkdir(parents=True,exist_ok=False)
  os.environ.update(JAX_PLATFORMS='cpu',MPLCONFIGDIR='/private/tmp/katacr-rules-mpl',KATACR_CONTROL='none',KATACR_TAP_MODE='dry')
  os.environ.pop('KATACR_ENABLE_LIVE_TAPS',None)
  def offline(*a,**kw):raise OSError('Offline original-model comparison forbids phone/network')
  socket.socket.connect=offline
  socket.create_connection=offline
  socket.getaddrinfo=offline
  import numpy as np
  import jax
  import jax.numpy as jnp
  import flax.linen as nn
  from flax import serialization
  from offline_bbd_runtime import load_shadow
  shadow=load_shadow(args.output_dir)
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.policy.offline.starformer import TransformerBlock
  runtime=shadow.PolicyRuntime(shadow.DEFAULT_CHECKPOINT_ROOT/shadow.DEFAULT_POLICY_RELATIVE,3,3.)
  base=runtime.train_state.params
  manifest=json.loads((args.cache_dir/'manifest.json').read_text())
  base_sha=hashlib.sha256(serialization.to_bytes(base)).hexdigest()
  if base_sha!=manifest['base_params_sha256']:raise ValueError('Original checkpoint differs')
  token_path=Path(manifest['tokens_file'])
  if hashlib.sha256(token_path.read_bytes()).hexdigest()!=manifest['tokens_sha256']:raise ValueError('Cached features changed')
  tokens=np.load(token_path,allow_pickle=False)['tokens']
  records=json.loads((args.cache_dir/'records.json').read_text())
  indexes=[i for i,r in enumerate(records)if r['cohort']=='author']
  keys=('Dense_3','Dense_4','Dense_5','Dense_6')
  block=TransformerBlock(n_embd=192,n_head=runtime.config.n_head_global,cfg=runtime.config)
  mask=jnp.tri(150)
  for a,b in ((0,1),(0,2),(1,2)):mask=mask.at[jnp.arange(50)*3+a,jnp.arange(50)*3+b].set(1)
  @jax.jit
  def predict(x,last):
    x=block.apply({'params':base['StARBlock_5']['TransformerBlock_1']},x,mask=mask,train=False).reshape(-1,50,3,192)
    x=nn.LayerNorm().apply({'params':base['LayerNorm_0']},x[jnp.arange(x.shape[0]),last,1:,:])
    return tuple(x[:,0 if h==0 else 1]@base[k]['kernel']for h,k in enumerate(keys))
  predictions={}
  for start in range(0,len(indexes),8):
    batch=indexes[start:start+8]
    heads=jax.device_get(predict(tokens[batch],np.asarray([records[i]['actual_steps']-1 for i in batch],np.int32)))
    for i,pred in zip(batch,np.stack([np.argmax(h,-1)for h in heads],-1).tolist()):predictions[i]=pred
  archive=Path('/Users/leyanwang/tools/KataCR-full-transfer-20261010.tar.gz')
  digest=hashlib.sha256()
  with archive.open('rb')as f:
    for chunk in iter(lambda:f.read(8*1024*1024),b''):digest.update(chunk)
  if digest.hexdigest()!=manifest['archive_sha256']:raise ValueError('Author source archive changed')
  by_member={}
  episode_hash={e['member']:e['sha256']for e in manifest['episodes']if e['cohort']=='author'}
  for i in indexes:by_member.setdefault(records[i]['episode'],[]).append(i)
  rows=[]
  with tarfile.open(archive,'r:gz')as tar:
    for member in tar:
      if member.name not in by_member:continue
      blob=tar.extractfile(member).read()
      if hashlib.sha256(blob).hexdigest()!=episode_hash[member.name]:raise ValueError('Author episode changed')
      data=np.load(io.BytesIO(lzma.decompress(blob)),allow_pickle=True).item()
      plays=[i for i,a in enumerate(data['action'])if a['card_id']]
      for i in by_member[member.name]:
        r=records[i]
        anchor=r['anchor']
        future=next(t for t in plays if t>=anchor)
        observed_elixir=data['state'][anchor]['elixir']
        if observed_elixir is not None:observed_elixir=float(observed_elixir)
        rows.append({**r,'prediction':predictions[i],'elixir':observed_elixir,
          'target_verified':True,'card_cost':None,'enemy_recent':False,'event_time':future,
          'elixir_source':'original author state','cost_gate_unknown':True})
  if len(rows)!=len(indexes):raise ValueError('Missing author episodes')
  groups={f'{split}/{mode}':[r for r in rows if r['split']==split and r['mode']==mode]
    for split in ('train','validation','test')for mode in sorted({r['mode']for r in rows})}
  results={name:{rule:score(rs,t)for rule,t in (('original',None),('force10',10),('force9',9))}for name,rs in groups.items()}
  result={'phone_used':False,'training_started':False,'base_sha256':base_sha,
    'comparison':results,'elixir_histogram':{str(n):sum(r['elixir']==n for r in rows)for n in range(11)},
    'unknown_elixir':sum(r['elixir']is None for r in rows),
    'rows':len(rows),'unique_episode_anchors':len({(r['episode'],r['anchor'])for r in rows}),
    'limitations':['Correlated author windows and multiple sampling modes, not independent games.',
      'Author card-cost metadata not joined: proxy_gate_ready is not evaluated (zero), not a claim no legal actions exist.',
      'Use forced_* for changed head-label disagreement, not optimal-defense or win ground truth.',
      'Teacher-forced observations remain recorded human history; cannot measure interactive wait time saved.',
      'Original weights only; no adapter or phone calls.']}
  if hashlib.sha256(serialization.to_bytes(runtime.train_state.params)).hexdigest()!=base_sha:raise ValueError('Source params changed')
  (args.output_dir/'result.json').write_text(json.dumps(result,indent=2))
  (args.output_dir/'trace.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in rows))
  print(json.dumps({'rows':len(rows),'groups':len(results),'elixir_histogram':result['elixir_histogram']}),flush=True)


if __name__=='__main__':main()
