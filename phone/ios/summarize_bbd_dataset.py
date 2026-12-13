"""Audit usable state features and prepare a targeted human review queue."""
import argparse
import hashlib
import io
import json
import lzma
import os
import socket
from collections import Counter
from pathlib import Path


def main():
  parser=argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--dataset",type=Path,required=True)
  parser.add_argument("--output-dir",type=Path,required=True)
  args=parser.parse_args()
  if args.output_dir.exists():
    raise FileExistsError("fresh report directory required")
  args.output_dir.mkdir(parents=True)
  os.environ.update(JAX_PLATFORMS="cpu",KATACR_CONTROL="none",KATACR_TAP_MODE="dry",MPLCONFIGDIR="/private/tmp/katacr-temporal-mpl")
  def offline(*a,**k): raise OSError("offline dataset audit forbids network/devices")
  socket.socket.connect=offline
  socket.create_connection=offline
  socket.getaddrinfo=offline
  import numpy as np
  from offline_bbd_runtime import load_shadow
  shadow=load_shadow(args.output_dir)
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.policy.offline.dataset import build_feature
  summary=json.loads((args.dataset/"summary.json").read_text())
  counts=Counter()
  errors=Counter()
  feature_errors=[]
  review=[]
  for item in summary["battles"]:
    blob=Path(item["file"]).read_bytes()
    if hashlib.sha256(blob).hexdigest()!=item["sha256"]:
      raise ValueError("compiled dataset hash mismatch")
    data=np.load(io.BytesIO(lzma.decompress(blob)),allow_pickle=True).item()
    counts.update(frames=len(data["rows"]),usable_frames=sum(r["valid"]for r in data["rows"]),
      actions=len(data["action_audit"]),verified_actions=len(data["verified_actions"]),
      spatial_corroborations=sum(a["spatial_verified"]for a in data["verified_actions"]),
      held_slot_annotations=data["held_slot_annotations"])
    for row,state in zip(data["rows"],data["state"]):
      errors.update(row["errors"])
      if state is not None:
        counts["unit_observations"]+=len(state["unit_infos"])
        counts["bar_image_crops"]+=sum(u.get(k)is not None for u in state["unit_infos"]for k in ("bar1","bar2"))
        counts["unknown_unit_classes"]+=sum(u.get("cls")is None for u in state["unit_infos"])
      if row["valid"]:
        try:
          s,a=build_feature(state,{"card_id":0,"xy":None})
          assert s["arena"].shape==(32,18,386)
          assert 0<=min(s["cards"])and max(s["cards"])<11
          assert 0<=int(s["elixir"])<=10
          assert np.isfinite(s["arena"]).all()
          counts["feature_validated_frames"]+=1
        except Exception as error:
          feature_errors.append({"battle_tag":item["battle_tag"],"index":row["index"],"error":str(error)})
    for action in data["action_audit"]:
      if not action["accepted"]or not action["spatial_verified"]:
        review.append({"battle_tag":item["battle_tag"],"event":action,
          "video":"/Users/leyanwang/Downloads/battle_of_BBD.MP4",
          "review_needed":"hand_slot_and_spend"if not action["accepted"]else "spell_effect_or_deployment_location",
          "do_not_guess_unknown_fields":True})
  with (args.output_dir/"review_queue.jsonl").open("x")as target:
    for row in review: target.write(json.dumps(row)+"\n")
  output={"phone_used":False,"dataset":str(args.dataset),"counts":dict(counts),"failure_reasons":dict(errors),
    "feature_errors":feature_errors,"review_queue_events":len(review),"battles":summary["battles"],
    "quality":"silver machine state estimates, not manually labeled unit/HP ground truth",
    "reward_status":"unknown; supervised adaptation uses explicit fixed RTG3, not fabricated RL rewards"}
  (args.output_dir/"data_quality.json").write_text(json.dumps(output,indent=2))
  print(json.dumps({"counts":dict(counts),"feature_errors":feature_errors,"review_queue_events":len(review)}),flush=True)


if __name__=="__main__": main()
