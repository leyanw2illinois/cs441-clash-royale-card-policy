"""Reintegrate saved last-global-block weights and verify real full forwards."""
import argparse
import copy
import hashlib
import io
import json
import lzma
import os
import socket
import tarfile
from pathlib import Path


def main():
  parser=argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--cache-dir",type=Path,required=True)
  parser.add_argument("--weights",type=Path,nargs="+",required=True)
  parser.add_argument("--output",type=Path,required=True)
  args=parser.parse_args()
  if args.output.exists():
    raise FileExistsError("fresh verification output required")
  os.environ.update(JAX_PLATFORMS="cpu",KATACR_CONTROL="none",KATACR_TAP_MODE="dry",MPLCONFIGDIR="/private/tmp/katacr-temporal-mpl")
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS",None)
  def offline(*a,**k):
    raise OSError("offline model verification forbids network/device access")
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
  shadow=load_shadow(args.output.parent)
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.policy.offline.starformer import TransformerBlock
  from katacr.policy.offline.dataset import build_feature
  from katacr.constants.label_list import idx2unit
  runtime=shadow.PolicyRuntime(shadow.DEFAULT_CHECKPOINT_ROOT/shadow.DEFAULT_POLICY_RELATIVE,3,3.)
  base=runtime.train_state.params
  original_sha=hashlib.sha256(serialization.to_bytes(base)).hexdigest()
  manifest=json.loads((args.cache_dir/"manifest.json").read_text())
  if original_sha!=manifest["base_params_sha256"]:
    raise ValueError("base model changed")
  records=json.loads((args.cache_dir/"records.json").read_text())
  samples=[next((i,r)for i,r in enumerate(records)if r["cohort"]=="author"and r["split"]=="test"and r["mode"]==mode)for mode in ("8","1_prefix16")]
  token_path=Path(manifest["tokens_file"])
  if hashlib.sha256(token_path.read_bytes()).hexdigest()!=manifest["tokens_sha256"]:
    raise ValueError("frozen tokens changed")
  tokens=np.load(token_path,allow_pickle=False)["tokens"]
  member_name=samples[0][1]["episode"]
  source=next(m for m in manifest["episodes"]if m.get("member")==member_name)
  if any(r["episode"]!=member_name for _,r in samples):
    raise ValueError("verification samples must share a replay")
  with tarfile.open("/Users/leyanwang/tools/KataCR-full-transfer-20261010.tar.gz","r:gz")as archive:
    member=archive.getmember(member_name)
    if member.size>64*1024*1024:
      raise ValueError("unexpected replay size")
    blob=archive.extractfile(member).read()
  if hashlib.sha256(blob).hexdigest()!=source["sha256"]:
    raise ValueError("replay hash changed")
  replay=np.load(io.BytesIO(lzma.decompress(blob)),allow_pickle=True).item()
  keys=("Dense_3","Dense_4","Dense_5","Dense_6")
  template={"block":base["StARBlock_5"]["TransformerBlock_1"],"norm":base["LayerNorm_0"],"heads":{k:base[k]for k in keys}}
  module=TransformerBlock(n_embd=192,n_head=runtime.config.n_head_global,cfg=runtime.config)
  mask=jnp.tri(150)
  mask=mask.at[jnp.arange(50)*3,jnp.arange(50)*3+1].set(1)
  mask=mask.at[jnp.arange(50)*3,jnp.arange(50)*3+2].set(1)
  mask=mask.at[jnp.arange(50)*3+1,jnp.arange(50)*3+2].set(1)
  @jax.jit
  def decomposed(params,token,last):
    x=module.apply({"params":params["block"]},token,mask=mask,train=False).reshape(1,50,3,192)[:,last,1:,:]
    x=nn.LayerNorm().apply({"params":params["norm"]},x)
    return tuple(x[:,0 if h==0 else 1]@params["heads"][k]["kernel"]for h,k in enumerate(keys))
  checks=[]
  for path in args.weights:
    adapted=serialization.from_bytes(template,path.read_bytes())
    full=copy.deepcopy(base)
    full["StARBlock_5"]["TransformerBlock_1"]=adapted["block"]
    full["LayerNorm_0"]=adapted["norm"]
    for key in keys:
      full[key]=adapted["heads"][key]
    for cache_index,record in samples:
      features=[]
      for index in record["indices"]:
        state,_=offline_filter_units(replay["state"][index],idx2unit=idx2unit)
        features.append(build_feature(state,replay["action"][index-1]))
      n=len(features)
      inputs=({k:runtime._pad([s[k]for s,a in features],50)for k in runtime.state_keys},
        {k:runtime._pad([a[k]for s,a in features],50)for k in runtime.action_keys},runtime._pad([np.float32(3)]*n,50),
        runtime._pad([np.int32(min(replay["state"][i]["time"],runtime.config.max_timestep))for i in record["indices"]],50))
      actual=jax.device_get(runtime._forward(full,*inputs))
      expected=jax.device_get(decomposed(adapted,tokens[cache_index:cache_index+1],np.int32(n-1)))
      error=max(float(np.max(np.abs(head[:,n-1]-reference)))for head,reference in zip(actual,expected))
      same=all(np.argmax(head[:,n-1])==np.argmax(ref)for head,ref in zip(actual,expected))
      if error>2e-4 or not same:
        raise ValueError("saved temporal-block integration mismatch")
      checks.append({"weights":str(path),"mode":record["mode"],"actual_steps":n,"maximum_error":error,"all_heads_argmax_equal":bool(same)})
  if hashlib.sha256(serialization.to_bytes(base)).hexdigest()!=original_sha:
    raise ValueError("original model mutated")
  args.output.write_text(json.dumps({"phone_used":False,"source_params_unchanged":True,"base_sha256":original_sha,"checks":checks},indent=2))
  print(json.dumps(checks),flush=True)


if __name__=="__main__":
  main()
