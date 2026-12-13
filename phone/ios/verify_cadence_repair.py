"""Verify selected cadence policy through the complete original model; offline."""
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
  p.add_argument('--experiment',type=Path,required=True)
  p.add_argument('--cache',type=Path,required=True)
  p.add_argument('--diagnostic-weights',type=Path,
    help='Verify an unaccepted artifact only; never create a policy selection')
  args=p.parse_args()
  diagnostic=args.diagnostic_weights is not None
  output=args.experiment/('DIAGNOSTIC_INTEGRATION.json'if diagnostic else'INTEGRATION.json')
  if output.exists():raise FileExistsError('fresh integration result required')
  receipt=json.loads((args.experiment/'PROVENANCE.json').read_text())
  for source,expected in receipt['hashes'].items():
    if hashlib.sha256(Path(source).read_bytes()).hexdigest()!=expected:raise ValueError('Sealed input changed: '+source)
  if diagnostic:
    path=args.diagnostic_weights.resolve(strict=True)
    selection={'kind':'residual','weights':str(path),'weights_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
      'cache_manifest_sha256':hashlib.sha256((args.cache/'manifest.json').read_bytes()).hexdigest()}
  else:selection=json.loads((args.experiment/'SELECTION.json').read_text())
  manifest=json.loads((args.cache/'manifest.json').read_text())
  if selection['cache_manifest_sha256']!=hashlib.sha256((args.cache/'manifest.json').read_bytes()).hexdigest():raise ValueError('Selection cache mismatch')
  os.environ.update(JAX_PLATFORMS='cpu',KATACR_CONTROL='none',KATACR_TAP_MODE='dry',MPLCONFIGDIR='/private/tmp/katacr-repair-integration-mpl')
  os.environ.pop('KATACR_ENABLE_LIVE_TAPS',None)
  def offline(*a,**kw):raise OSError('offline integration forbids network/phone')
  socket.socket.connect=offline;socket.create_connection=offline;socket.getaddrinfo=offline
  import numpy as np
  import jax
  from flax import serialization
  from offline_bbd_runtime import load_shadow
  from extract_bbd_states import offline_filter_units
  from cadence_action_adapter import initialize_adapter,forward_adapter,decode_heads
  from cadence_runtime_adapter import CadenceRuntimeAdapter
  shadow=load_shadow(args.experiment)
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.policy.offline.dataset import build_feature
  from katacr.constants.label_list import idx2unit
  runtime=shadow.PolicyRuntime(shadow.DEFAULT_CHECKPOINT_ROOT/shadow.DEFAULT_POLICY_RELATIVE,3,3.)
  base=runtime.train_state.params
  base_sha=hashlib.sha256(serialization.to_bytes(base)).hexdigest()
  if base_sha!=manifest['base_params_sha256']:raise ValueError('Base checkpoint changed')
  params=None
  if selection['kind']=='residual':
    path=Path(selection['weights'])
    if hashlib.sha256(path.read_bytes()).hexdigest()!=selection['weights_sha256']:raise ValueError('Selected adapter changed')
    params=serialization.from_bytes(initialize_adapter(),path.read_bytes())
  wrapper=CadenceRuntimeAdapter(runtime,params)
  records=json.loads((args.cache/'records.json').read_text())
  token_file=Path(manifest['tokens_file'])
  if hashlib.sha256(token_file.read_bytes()).hexdigest()!=manifest['tokens_sha256']:raise ValueError('Tokens changed')
  tokens=np.load(token_file,allow_pickle=False)['tokens']
  samples=[next((i,r)for i,r in enumerate(records)if r['split']=='validation'and r['mode']==mode and not r.get('trim_rejected',False))
    for mode in ('dense','phone_irregular_10s','phone_confirmation_gap_10s')]
  by_episode={}
  with tarfile.open('/Users/leyanwang/tools/KataCR-full-transfer-20261010.tar.gz','r:gz')as tar:
    for name in {r['episode']for _,r in samples}:
      blob=tar.extractfile(name).read()
      expected=next(e['sha256']for e in manifest['episodes']if e['member']==name)
      if hashlib.sha256(blob).hexdigest()!=expected:raise ValueError('Source episode changed')
      by_episode[name]=np.load(io.BytesIO(lzma.decompress(blob)),allow_pickle=True).item()
  template={'block':base['StARBlock_5']['TransformerBlock_1'],'norm':base['LayerNorm_0'],
    'heads':{k:base[k]for k in ('Dense_3','Dense_4','Dense_5','Dense_6')}}
  checks=[]
  for i,r in samples:
    replay=by_episode[r['episode']]
    features=[]
    for index in r['indices']:
      state,_=offline_filter_units(replay['state'][index],idx2unit=idx2unit)
      previous={'card_id':0,'xy':None}if index==0 else replay['action'][index-1]
      features.append(build_feature(state,previous))
    n=len(features)
    inputs=({k:runtime._pad([s[k]for s,a in features],50)for k in runtime.state_keys},
      {k:runtime._pad([a[k]for s,a in features],50)for k in runtime.action_keys},
      runtime._pad([np.float32(3)]*n,50),
      runtime._pad([np.int32(min(int(replay['state'][j]['time']),runtime.config.max_timestep))for j in r['indices']],50))
    actual=wrapper.predict_inputs(*inputs,last_position=n-1,time_features=np.asarray([r['time_features']],np.float32),
      hand_cards=np.asarray([r['hand_cards']],np.int32),non_native=r['non_native'])
    if params is not None:
      expected=jax.device_get(forward_adapter(params,template,tokens[i:i+1],np.array([n-1],np.int32),
        np.array([r['time_features']],np.float32),np.array([r['hand_cards']],np.int32),np.array([r['non_native']]),runtime.config))
      error=max(float(np.max(np.abs(actual['outputs'][key]-np.asarray(value))))for key,value in expected.items())
      decoded=jax.device_get(decode_heads(expected,np.array([r['non_native']])))
      same=all(np.array_equal(actual['decoded'][key],value)for key,value in decoded.items())
    else:
      prediction=[int(actual['decoded'][key][0])for key in ('slot','y','x','delay')]
      error=0.;same=prediction==r['original_prediction']
    if error>2e-4 or not same:raise ValueError('Full-model cadence integration mismatch')
    checks.append({'mode':r['mode'],'real_steps':n,'max_logit_difference':error,'decoded_equal':bool(same)})
  unchanged=hashlib.sha256(serialization.to_bytes(base)).hexdigest()==base_sha
  if not unchanged:raise ValueError('Original weights mutated')
  result={'phone_used':False,'source_weights_unchanged':unchanged,'base_sha256':base_sha,
    'selected_adapter_sha256':selection.get('weights_sha256'),'checks':checks,
    'passed':True,'live_connected_or_enabled':False,'diagnostic_only':diagnostic,
    'eligibility_decided_by_this_check':False,
    'note':'Integration equivalence is not policy quality acceptance; no selection is written.'}
  output.write_text(json.dumps(result,indent=2))
  print(json.dumps(result),flush=True)


if __name__=='__main__':main()
