"""Verify indexed original JPEG stream and join actual actions by wall/host clocks."""
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument("--recording",type=Path,required=True)
  p.add_argument("--live",type=Path,required=True)
  p.add_argument("--output-dir",type=Path,required=True)
  args=p.parse_args()
  args.output_dir.mkdir(parents=True,exist_ok=False)
  import cv2
  import numpy as np
  summary=json.loads((args.recording/"summary.json").read_text())
  rows=[json.loads(line)for line in (args.recording/"frames.jsonl").read_text().splitlines()]
  sha=hashlib.sha256()
  dimensions={}
  offset=0
  sample_indices=set(np.linspace(0,len(rows)-1,min(20,len(rows)),dtype=int).tolist())
  with (args.recording/"frames.mjpeg").open("rb")as video:
    for i,row in enumerate(rows):
      if row["frame"]!=i or row["offset"]!=offset:raise ValueError("index discontinuity")
      if i and row["arrival_monotonic_ns"]<rows[i-1]["arrival_monotonic_ns"]:raise ValueError("clock reversed")
      frame=video.read(row["bytes"])
      if not frame.startswith(b"\xff\xd8")or not frame.endswith(b"\xff\xd9"):raise ValueError("invalid JPEG envelope")
      sha.update(frame);offset+=len(frame)
      if i in sample_indices:
        image=cv2.imdecode(np.frombuffer(frame,np.uint8),cv2.IMREAD_COLOR)
        if image is None:raise ValueError("sample JPEG decode failed")
        dimensions[str(image.shape)]=dimensions.get(str(image.shape),0)+1
        cv2.imwrite(str(args.output_dir/f"frame_{i:06}.jpg"),image)
    if video.read(1):raise ValueError("unindexed trailing bytes")
  if sha.hexdigest()!=summary["mjpeg_sha256"]or len(rows)!=summary["frames"]or offset!=summary["bytes"]:raise ValueError("recording integrity mismatch")
  actions=[]
  def nearest(captured_at):
    if not captured_at or not rows:return None
    timestamp=datetime.fromisoformat(captured_at.replace("Z","+00:00")).timestamp()
    elapsed=timestamp-summary["wall_time_start_ns"]/1e9
    best=min(rows,key=lambda r:abs(r["elapsed_seconds"]-elapsed))
    return {"frame":best["frame"],"offset":best["offset"],"elapsed_seconds":best["elapsed_seconds"],
      "host_clock_delta_seconds":best["elapsed_seconds"]-elapsed,
      "quality":"cross_connection_host_delivery_alignment_not_exact_exposure_identity"}
  for path in sorted(args.live.glob("action_*/result.json")):
    action=json.loads(path.read_text())
    actions.append({"file":str(path),"event":action.get("event"),"action":action.get("action"),"card":action.get("recognized_card"),
      "game_time":action.get("game_time"),"taps_sent":action.get("taps_sent"),
      "card_consumed_confirmed":action.get("card_consumed_confirmed"),"placement_confirmed":action.get("placement_confirmed"),
      "source_frame":action.get("model_source_frame"),"tap1_ms":action.get("tap1_ms"),"tap2_ms":action.get("tap2_ms"),
      "source_frame_to_place_ms":action.get("source_frame_to_place_ms"),
      "nearest_recorded_source":nearest(action.get("model_source_frame",{}).get("captured_at"))})
  events_path=args.live/"events.jsonl"
  decisions=[]
  if events_path.exists():
    for line in events_path.read_text().splitlines():
      event=json.loads(line)
      if event.get("event")!="decision_tick":continue
      aligned=nearest(event.get("captured_at"))
      decisions.append({"source":aligned,"game_time":event.get("game_time"),"cards":event.get("cards"),
        "elixir":event.get("elixir"),"opponent_perception":event.get("opponent_perception"),
        "policy_unit_filter":event.get("policy_unit_filter"),"card_correction":event.get("card_correction"),
        "label_quality":"machine_silver_not_expert_or_unit_HP_ground_truth",
        "alignment_usable":bool(aligned and abs(aligned["host_clock_delta_seconds"])<=.1)})
  with (args.output_dir/"silver_decisions.jsonl").open("x")as target:
    for row in decisions:target.write(json.dumps(row)+"\n")
  live=json.loads((args.live/"summary.json").read_text())
  result={"recording":str(args.recording),"integrity_verified":True,"frame_count":len(rows),"bytes":offset,
    "jpeg_sha256":sha.hexdigest(),"sampled_frames_decoded":len(sample_indices),"sample_dimensions":dimensions,
    "received_fps":summary["received_fps"],"recording_stop_reason":summary["stop_reason"],
    "silver_decisions":len(decisions),"decisions_host_aligned_within_100ms":sum(d["alignment_usable"]for d in decisions),
    "behavior":"original_2024_policy_nonexpert_failure_data","expert_imitation_approved":False,
    "training_camp_identity":live.get("trainer_confirmation"),"live_result":live.get("live_result"),"actions":actions,
    "limitations":["Raw recording includes navigation/prewarm/result; not every frame is a battle training state.",
      "Host JPEG delivery time is not device exposure time or exact tap execution time.",
      "Hand rotation proves card consumption, not exact deployment location or a successful defense.",
      "No numeric tower HP, modern-unit labels or RL rewards fabricated. Loss data must not be treated as expert imitation."]}
  (args.output_dir/"audit.json").write_text(json.dumps(result,indent=2))
  print(json.dumps({k:v for k,v in result.items()if k not in ("actions","limitations")}),flush=True)


if __name__=="__main__":main()
