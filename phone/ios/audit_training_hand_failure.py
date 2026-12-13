"""Offline exact-JPEG hand/Next classifier diagnostic after last verified play.

Expected identities come from the last saved decision after confirmed rotation;
this diagnostic neither reconstructs a live clock nor authorizes any input.
"""
import argparse
import hashlib
import json
import os
import socket
from collections import Counter
from pathlib import Path


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument("--recording",type=Path,required=True)
  p.add_argument("--live",type=Path,required=True)
  p.add_argument("--output-dir",type=Path,required=True)
  p.add_argument("--start",type=float,required=True)
  p.add_argument("--duration",type=float,default=10)
  p.add_argument("--min-hand-art-support",type=float,default=0.)
  args=p.parse_args()
  args.output_dir.mkdir(parents=True,exist_ok=False)
  os.environ.update(JAX_PLATFORMS="cpu",MPLCONFIGDIR="/private/tmp/katacr-hand-audit-mpl")
  def offline(*a,**kw):raise OSError("offline hand diagnostic forbids device/network connections")
  socket.socket.connect=offline
  socket.create_connection=offline
  import cv2
  import numpy as np
  import training_camp_shadow as shadow
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.classification.predict import CardClassifier
  from katacr.classification.elixir.predict import ElixirClassifier
  from katacr.build_dataset.utils.split_part import process_part
  events=[json.loads(line)for line in (args.live/"events.jsonl").read_text().splitlines()]
  last=next(r for r in reversed(events)if r.get("event")=="decision_tick")
  expected=last["cards"]
  card=CardClassifier(shadow.DEFAULT_CHECKPOINT_ROOT/"CardClassification-checkpoints")
  cost=ElixirClassifier(shadow.DEFAULT_CHECKPOINT_ROOT/"ElixirClassification-checkpoints")
  corrector=shadow.KnownDeckCardCorrector(card,cost,min_hand_art_support=args.min_hand_art_support)
  rows=[json.loads(line)for line in (args.recording/"frames.jsonl").read_text().splitlines()]
  selected=[r for r in rows if args.start<=r["elapsed_seconds"]<=args.start+args.duration]
  counts=Counter()
  records=[]
  saved=0
  with (args.recording/"frames.mjpeg").open("rb")as source:
    for row in selected:
      source.seek(row["offset"])
      blob=source.read(row["bytes"])
      image=cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_COLOR)
      if image is None:raise ValueError("source JPEG decode failed")
      cards=corrector.process_part3(process_part(image,3),pil=False)
      d=dict(corrector.last_diagnostics)
      contradictory=bool(d["accepted"]and cards!=expected)
      counts["strict_contradictions"if contradictory else "strict_consistent"if d["accepted"]else "rejected"]+=1
      records.append({"frame":row["frame"],"elapsed_seconds":row["elapsed_seconds"],"diagnostics":d,
        "expected_post_play_cards":expected,"strict_contradiction":contradictory,"source_jpeg_sha256":hashlib.sha256(blob).hexdigest()})
      if contradictory and saved<8:
        (args.output_dir/f'contradiction_{row["frame"]:06}.jpg').write_bytes(blob)
        saved+=1
  with (args.output_dir/"frames.jsonl").open("x")as target:
    for record in records:target.write(json.dumps(record)+"\n")
  result={"phone_used":False,"mode":"isolated_classifier_not_exact_live_cycle_replay",
    "expected_source_frame":last["frame_id"],"expected_source_time":last["captured_at"],"expected_cards":expected,
    "counts":dict(counts),"frames":len(records),"original_four_card_crops_and_cost_thresholds":True,
    "min_hand_art_support":args.min_hand_art_support,
    "limitations":["Separate MJPEG connection, host timestamps only; cannot identify the exact unseen offending live frame with certainty.",
      "No future events enter classifier; expected identity is a diagnostic comparison, never classifier input."]}
  (args.output_dir/"summary.json").write_text(json.dumps(result,indent=2))
  print(json.dumps(result),flush=True)


if __name__=="__main__":main()
