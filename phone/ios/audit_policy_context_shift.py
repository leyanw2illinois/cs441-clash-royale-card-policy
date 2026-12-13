"""Paired, offline same-current-state context/RTG/mirror sensitivity audit.

Uses only the previously SHA-audited author replay, not phones or user frozen
test data. Training-seen expert replay is NOT held-out performance evidence.
"""
import argparse
import hashlib
import io
import json
import lzma
import os
import socket
from pathlib import Path

TRUSTED_REPLAY_SHA256 = "3f06735e3613f4fb57f14dda6b8b6ca63acbd4ea5400204fd8d0d97f33c46001"


def history_indices(anchor, plays, sparse):
  if anchor < 245:
    raise ValueError("anchor must permit 50 genuine sparse observations")
  indexes=set(range(anchor-245,anchor+1,5)) if sparse else set(range(anchor-49,anchor+1))
  if sparse:
    indexes.update(index+1 for index in plays if anchor-245 <= index < anchor)
  indexes=sorted(indexes)[-50:]
  if len(indexes)!=50 or indexes[-1]!=anchor:
    raise ValueError("history must retain 50 unique observations and the actual current frame")
  missing=[index+1 for index in plays if indexes[0]-1 <= index < anchor and index+1 not in indexes]
  if missing:
    raise ValueError("sparse audit may not discard action-successor observations")
  return indexes


def main():
  parser=argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--replay",type=Path,default=Path("/private/tmp/katacr-policy-smoke/WTY_20240419_golem_ai_episodes_2.npy.xz"))
  parser.add_argument("--output",type=Path,required=True)
  args=parser.parse_args()
  if args.output.exists():
    raise FileExistsError("choose a new audit output file")
  blob=args.replay.read_bytes()
  if hashlib.sha256(blob).hexdigest()!=TRUSTED_REPLAY_SHA256:
    raise ValueError("pickle-containing replay must match the previously audited source hash")
  os.environ["JAX_PLATFORMS"]="cpu"
  os.environ["JAX_PLATFORM_NAME"]="cpu"
  os.environ["KATACR_CONTROL"]="none"
  os.environ["KATACR_TAP_MODE"]="dry"
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS",None)
  def no_network(*args,**kwargs):
    raise OSError("offline context audit forbids network and device connections")
  socket.socket.connect=no_network
  socket.create_connection=no_network
  socket.getaddrinfo=no_network
  import numpy as np
  import jax
  import training_camp_shadow as shadow
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.policy.offline.dataset import build_feature
  from katacr.constants.label_list import idx2unit
  from policy_unit_filter import filter_policy_units
  replay=np.load(io.BytesIO(lzma.decompress(blob)),allow_pickle=True).item()
  states,actions,rewards=replay["state"],replay["action"],np.asarray(replay["reward"])
  n=min(len(states),len(actions),len(rewards))
  plays=[index for index in range(n) if actions[index]["card_id"]]
  n=plays[-1]+1
  eligible=[index-2 for index in plays if index>=251]
  if len(eligible)<3:
    raise ValueError("need three late-episode action anchors for full sparse windows")
  anchors=[eligible[index] for index in np.linspace(0,len(eligible)-1,3,dtype=int)]
  root=Path("/Users/leyanwang/tools/KataCR-mac-checkpoints")
  runtime=shadow.PolicyRuntime(root/shadow.DEFAULT_POLICY_RELATIVE,3,3.0)
  rtgs=np.cumsum(rewards[:n][::-1])[::-1].astype(np.float32)
  results=[]
  for anchor in anchors:
    target=next(index for index in plays if index>=anchor)
    group={"anchor_frame":anchor,"current_game_time":int(states[anchor]["time"]),
      "current_cards":list(map(int,states[anchor]["cards"])),"current_elixir":int(states[anchor]["elixir"]),
      "expert_next_action":{ "frame":target,"delay_source_frames":target-anchor,
        "slot":int(actions[target]["card_id"]),"xy":list(map(float,actions[target]["xy"]))},"cases":[]}
    for name,sparse,flip,use_expert_rtg in (("dense_fixed_rtg3",False,False,False),
       ("sparse_action_preserving_fixed_rtg3",True,False,False),
       ("dense_mirrored_fixed_rtg3",False,True,False),
       ("dense_original_expert_rtg",False,False,True)):
      indexes=history_indices(anchor,plays,sparse)
      state_features,action_features=[],[]
      for index in indexes:
        state,_=filter_policy_units(states[index],idx2unit=idx2unit)
        previous=actions[index-1] if index else {"card_id":0,"xy":None}
        s,a=build_feature(state,previous,lr_flip=flip)
        state_features.append(s);action_features.append(a)
      inputs=({key:np.stack([s[key] for s in state_features])[None] for key in runtime.state_keys},
              {key:np.stack([a[key] for a in action_features])[None] for key in runtime.action_keys},
              (rtgs[indexes] if use_expert_rtg else np.full(50,3,np.float32))[None],
              np.array([min(states[index]["time"],runtime.config.max_timestep) for index in indexes],np.int32)[None])
      heads=jax.device_get(runtime._forward(runtime.train_state.params,*inputs))
      current_hash=hashlib.sha256()
      for prefix,values in (("state",inputs[0]),("previous_action",inputs[1])):
        for key in sorted(values):
          value=values[key][:,-1]
          current_hash.update((prefix+key+str(value.shape)+str(value.dtype)).encode())
          current_hash.update(value.tobytes())
      selected,y,x,delay=[int(np.argmax(head[0,-1])) for head in heads]
      probs=shadow._softmax(np.asarray(heads[-1][0,-1]))
      case={"case":name,"real_observations":len(indexes),"source_indexes":indexes,
        "current_state_same_except_explicit_mirror":True,
        "current_state_and_previous_action_sha256":current_hash.hexdigest(),
        "game_time_span_seconds":int(states[indexes[-1]]["time"])-int(states[indexes[0]]["time"]),
        "current_rtg":float(inputs[2][0,-1]),"prediction":{"slot":selected+1,"x":x,"y":y,"delay":delay},
        "near_action_probability":float(np.sum(probs[:3])),
        "last_heads":{key:np.asarray(head[0,-1]).tolist() for key,head in zip(("select","y","x","delay"),heads)}}
      group["cases"].append(case)
      print(json.dumps({"anchor":anchor,"case":name,"span":case["game_time_span_seconds"],"prediction":case["prediction"]}),flush=True)
    dense,sparse,mirror,expert=group["cases"]
    if not dense["current_state_and_previous_action_sha256"]==sparse["current_state_and_previous_action_sha256"]==expert["current_state_and_previous_action_sha256"]:
      raise ValueError("paired context cases accidentally changed the current state/action")
    group["paired_results"]={"sparse_changes_prediction":dense["prediction"]!=sparse["prediction"],
      "expert_rtg_changes_prediction":dense["prediction"]!=expert["prediction"],
      "mirror_matches_exact_expected_action":mirror["prediction"]=={**dense["prediction"],"x":17-dense["prediction"]["x"]}}
    results.append(group)
  result={"schema":"katacr.policy_context_shift_audit/v1","offline_only":True,"phone_used":False,
    "replay_sha256":TRUSTED_REPLAY_SHA256,"anchors":results,
    "limitations":["One possibly training-seen author episode, three anchors: not a generalization benchmark.",
       "Dense and action-preserving sparse histories end at the same actual recorded state; neither simulates live trajectories.",
       "Fixed RTG3 replicates current conditioning; expert future-return sums are offline reference only and must not be used as live inputs.",
       "Sensitivity or lack of mirror equivariance does not identify the better action or prove the causes of a particular phone loss.",
       "No JSON events were converted into invented hand, elixir, movement or bar state; no weights trained or saved."]}
  args.output.parent.mkdir(parents=True,exist_ok=True)
  with args.output.open("x",encoding="utf-8") as output:
    output.write(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
  main()
