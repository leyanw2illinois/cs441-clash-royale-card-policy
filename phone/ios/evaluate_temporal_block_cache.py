"""Frozen-candidate evaluation only: never optimizes or changes weights."""
import argparse
import hashlib
import json
import os
import socket
from pathlib import Path


def main():
  parser=argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--cache-dir",type=Path,required=True)
  parser.add_argument("--weights",type=Path,nargs="+",required=True)
  parser.add_argument("--output",type=Path,required=True)
  parser.add_argument("--split",choices=("test","validation","all"),default="test")
  parser.add_argument("--chronological",action="store_true",help="Evaluate chronological records per battle; report coverage separately")
  args=parser.parse_args()
  if args.output.exists(): raise FileExistsError("fresh evaluation output required")
  os.environ.update(JAX_PLATFORMS="cpu",KATACR_CONTROL="none",KATACR_TAP_MODE="dry",MPLCONFIGDIR="/private/tmp/katacr-temporal-mpl")
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS",None)
  def offline(*a,**k):raise OSError("frozen evaluation forbids network/devices")
  socket.socket.connect=offline
  socket.create_connection=offline
  socket.getaddrinfo=offline
  import numpy as np
  import jax
  import jax.numpy as jnp
  import flax.linen as nn
  from flax import serialization
  from offline_bbd_runtime import load_shadow
  shadow=load_shadow(args.output.parent)
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.policy.offline.starformer import TransformerBlock
  runtime=shadow.PolicyRuntime(shadow.DEFAULT_CHECKPOINT_ROOT/shadow.DEFAULT_POLICY_RELATIVE,3,3.)
  base=runtime.train_state.params
  manifest=json.loads((args.cache_dir/"manifest.json").read_text())
  if hashlib.sha256(serialization.to_bytes(base)).hexdigest()!=manifest["base_params_sha256"]:raise ValueError("base mismatch")
  records=json.loads((args.cache_dir/"records.json").read_text())
  token_path=Path(manifest["tokens_file"])
  if hashlib.sha256(token_path.read_bytes()).hexdigest()!=manifest["tokens_sha256"]:raise ValueError("cache changed")
  tokens=np.load(token_path,allow_pickle=False)["tokens"]
  keys=("Dense_3","Dense_4","Dense_5","Dense_6")
  template={"block":base["StARBlock_5"]["TransformerBlock_1"],"norm":base["LayerNorm_0"],"heads":{k:base[k]for k in keys}}
  models={"original":template}
  hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest()for p in args.weights}
  for p in args.weights:models[str(p)]=serialization.from_bytes(template,p.read_bytes())
  block=TransformerBlock(n_embd=192,n_head=runtime.config.n_head_global,cfg=runtime.config)
  mask=jnp.tri(150)
  mask=mask.at[jnp.arange(50)*3,jnp.arange(50)*3+1].set(1)
  mask=mask.at[jnp.arange(50)*3,jnp.arange(50)*3+2].set(1)
  mask=mask.at[jnp.arange(50)*3+1,jnp.arange(50)*3+2].set(1)
  @jax.jit
  def predict(params,tokens,last):
    x=block.apply({"params":params["block"]},tokens,mask=mask,train=False).reshape(-1,50,3,192)
    x=nn.LayerNorm().apply({"params":params["norm"]},x[jnp.arange(x.shape[0]),last,1:,:])
    return tuple(x[:,0 if h==0 else 1]@params["heads"][k]["kernel"]for h,k in enumerate(keys))
  comparison={}
  selected=[i for i,r in enumerate(records)if r["cohort"]=="bbd"and (args.split=="all"or r["split"]==args.split)]
  group_key="episode"if args.chronological else "mode"
  for mode in sorted({records[i][group_key]for i in selected}):
    indices=np.asarray([i for i in selected if records[i][group_key]==mode])
    target=np.asarray([records[i]["target"]for i in indices])
    last=np.asarray([records[i]["actual_steps"]-1 for i in indices],np.int32)
    position=np.asarray([records[i]["position_ok"]for i in indices])&(target[:,3]<20)
    output={}
    for name,params in models.items():
      batches=[]
      for start in range(0,len(indices),8):
        batches.append(np.stack([np.argmax(np.asarray(h),-1)for h in jax.device_get(predict(params,tokens[indices[start:start+8]],last[start:start+8]))],-1))
      pred=np.concatenate(batches)
      near,wait=target[:,3]<=2,target[:,3]>=10
      correct_slot_position=position&(target[:,0]>=0)&(pred[:,0]==target[:,0])
      lateral=correct_slot_position&(np.abs(target[:,2]-8.5)>=2)
      def average(v,flag):return float(np.mean(v[flag]))if np.any(flag)else None
      output[name]={"n":len(indices),"near_n":int(near.sum()),"wait_n":int(wait.sum()),"position_n":int(position.sum()),
        "false_wait":average(pred[:,3]>2,near),"premature_play":average(pred[:,3]<=2,wait),
        "delay_mae_frames":float(np.mean(np.abs(pred[:,3]-target[:,3]))),
        "slot_accuracy":average(pred[:,0]==target[:,0],(target[:,0]>=0)&(target[:,3]<20)),
        "position_l1":average(np.abs(pred[:,1:3]-target[:,1:3]).sum(-1),position),
        "position_correct_slot_n":int(correct_slot_position.sum()),
        "position_l1_correct_slot":average(np.abs(pred[:,1:3]-target[:,1:3]).sum(-1),correct_slot_position),
        "opposite_lane_n":int(lateral.sum()),
        "opposite_lane_fraction":average((pred[:,2]<9)!=(target[:,2]<9),lateral),
        "predictions":pred.tolist()}
    comparison[mode]={"models":output,"targets":target.tolist(),"actual_steps":[int(i+1)for i in last],
      "records":[records[int(i)]for i in indices] if args.chronological else None}
  if any(hashlib.sha256(p.read_bytes()).hexdigest()!=hashes[str(p)]for p in args.weights):raise ValueError("candidate changed")
  result={"phone_used":False,"evaluation_only":True,"weights_unchanged":True,"weights_sha256":hashes,
    "split":args.split,"comparison":comparison,
    "limitations":["Chronological teacher-forced replay on quality-approved states only; skipped intervals are NOT successful decisions. Not interactive rollout or win-rate evaluation."if args.chronological else "Supplementary dense clips selected by state-quality availability, not a full-match benchmark.",
      "Multiple windows/modes from the same action are correlated; do not treat them as independent games.",
      "No training or threshold tuning based on this evaluation."]}
  args.output.write_text(json.dumps(result,indent=2))
  print(json.dumps({"comparison":{m:{k:{f:v for f,v in score.items()if f!="predictions"}for k,score in d["models"].items()}for m,d in comparison.items()}}),flush=True)


if __name__=="__main__":main()
