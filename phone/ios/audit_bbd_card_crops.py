"""Offline crop sensitivity experiment. Candidate is not deployed or accepted as truth."""
import argparse
import json
import os
import socket
from pathlib import Path


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument("--review-dir",type=Path,required=True)
  p.add_argument("--output-dir",type=Path,required=True)
  args=p.parse_args()
  args.output_dir.mkdir(exist_ok=False,parents=True)
  os.environ["JAX_PLATFORMS"]="cpu"
  def offline(*a,**kw):raise OSError("offline only")
  socket.socket.connect=offline
  socket.create_connection=offline
  import cv2
  import numpy as np
  from offline_bbd_runtime import load_shadow
  shadow=load_shadow(args.output_dir)
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.classification.predict import CardClassifier
  from katacr.classification.elixir.predict import ElixirClassifier
  from katacr.build_dataset.constant import part3_bbox_params
  from katacr.build_dataset.utils.split_part import extract_bbox
  card=CardClassifier(shadow.DEFAULT_CHECKPOINT_ROOT/"CardClassification-checkpoints")
  cost=ElixirClassifier(shadow.DEFAULT_CHECKPOINT_ROOT/"ElixirClassification-checkpoints")
  corrector=shadow.KnownDeckCardCorrector(card,cost)
  params=[(.047,.924,.100,.049)]+[(x,.840,.185,.104)for x in (.222,.410,.600,.785)]
  records=[]
  panels=[]
  for file in sorted(args.review_dir.glob("*.png")):
    frame=cv2.imread(str(file))
    old_part=extract_bbox(frame,0,.808,1,.155,target_size=(600,200))
    old=[extract_bbox(old_part,*b)for b in part3_bbox_params]
    new=[extract_bbox(frame,*b)for b in params]
    result={"file":str(file)}
    for name,images in (("old",old),("candidate",new)):
      probs=corrector._model_probabilities(card,images,rgb=False)
      result[name]={"cards":[card.idx2card[str(int(i))]for i in np.argmax(probs,-1)],"confidence":np.max(probs,-1).tolist()}
    records.append(result)
    if file.name.endswith("_0.8.png"):
      panel=np.zeros((160,480,3),np.uint8)
      panel[24:]=cv2.resize(frame[int(frame.shape[0]*.81):],(480,136))
      cv2.putText(panel,file.stem,(4,17),cv2.FONT_HERSHEY_SIMPLEX,.38,(255,255,255),1)
      panels.append(panel)
  if panels:
    while len(panels)%3:panels.append(np.zeros_like(panels[0]))
    cv2.imwrite(str(args.output_dir/"hand_review.jpg"),np.concatenate([np.concatenate(panels[i:i+3],axis=1)for i in range(0,len(panels),3)]))
  (args.output_dir/"result.json").write_text(json.dumps({"phone_used":False,"candidate_full_frame_xywh":params,"records":records},indent=2))
  print(json.dumps(records),flush=True)


if __name__=="__main__":main()
