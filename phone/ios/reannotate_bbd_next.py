"""Reclassify exact original video frames, Next ROI only; reuse unchanged arena/OCR.

Original strict frames remain untouched. Rejected frames require the original
assignment/cost/empty gates plus >=.99 Next confidence. No API hand identity.
"""
import argparse
import hashlib
import io
import json
import lzma
import os
import socket
from pathlib import Path


def main():
  executed_source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument("--input-dir",type=Path,required=True)
  p.add_argument("--output-dir",type=Path,required=True)
  args=p.parse_args()
  args.output_dir.mkdir(exist_ok=False,parents=True)
  os.environ.update(JAX_PLATFORMS="cpu",MPLCONFIGDIR="/private/tmp/bbd-crop-mpl")
  def offline(*a,**kw):raise OSError("offline annotation only")
  socket.socket.connect=offline
  socket.create_connection=offline
  import cv2
  import numpy as np
  from offline_bbd_runtime import load_shadow
  from extract_bbd_states import video_frames
  shadow=load_shadow(args.output_dir)
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.classification.predict import CardClassifier
  from katacr.classification.elixir.predict import ElixirClassifier
  from katacr.build_dataset.utils.split_part import extract_bbox
  card=CardClassifier(shadow.DEFAULT_CHECKPOINT_ROOT/"CardClassification-checkpoints")
  cost=ElixirClassifier(shadow.DEFAULT_CHECKPOINT_ROOT/"ElixirClassification-checkpoints")
  corrector=shadow.KnownDeckCardCorrector(card,cost)
  original_probabilities=corrector._card_probabilities
  def classify(part,pil):
    probs,raw,empty=original_probabilities(part,pil)
    candidate=corrector._model_probabilities(card,[extract_bbox(current_frame, .047,.924,.100,.049)],rgb=False)[0]
    probs[0]=0
    empty[0]=0
    for k,v in enumerate(candidate):
      label=shadow.normalize_policy_card_name(card.idx2card[str(k)])
      if label in corrector.deck:probs[0,corrector.deck.index(label)]+=v
      elif label=="empty":empty[0]+=v
    raw=list(raw)
    raw[0]=card.idx2card[str(int(candidate.argmax()))]
    return probs,raw,empty
  corrector._card_probabilities=classify
  output=[]
  manifest=json.loads((args.input_dir/"summary.json").read_text())
  for item in manifest["battles"]:
    path=Path(item["state_path"])
    blob=path.read_bytes()
    if hashlib.sha256(blob).hexdigest()!=item["sha256"]:raise ValueError("source changed")
    data=np.load(io.BytesIO(lzma.decompress(blob)),allow_pickle=True).item()
    targets=[i for i,r in enumerate(data["rows"])if data["state"][i]is not None and "hand_or_next_ambiguous"in r.get("errors",[])]
    count=0
    if targets:
      times=[data["rows"][i]["source_pts"]for i in targets]
      frames=video_frames(Path("/Users/leyanwang/Downloads/battle_of_BBD.MP4"),max(0,times[0]-.05),times[-1]-times[0]+.2,exact_pts=times)
      seen=0
      for pts,current_frame in frames:
        i=targets[seen]
        row=data["rows"][i]
        if abs(pts-row["source_pts"])>.0001:raise ValueError("exact source frame mismatch")
        seen+=1
        part=extract_bbox(current_frame,0,.808,1,.155,target_size=(600,200))
        cards=corrector.process_part3(part,pil=False)
        diag=dict(corrector.last_diagnostics)
        next_prob=corrector._model_probabilities(card,[extract_bbox(current_frame,.047,.924,.100,.049)],rgb=False)[0]
        diag["next_roi_confidence"]=float(next_prob.max())
        same_hand=diag["raw_cards"][1:]==row["card_correction"].get("raw_cards",[])[1:]
        if diag["accepted"]and next_prob.max()>=.99 and same_hand:
          row["original_card_correction"]=row["card_correction"]
          row.update(cards=cards,card_correction=diag,next_roi_annotation={"full_frame_xywh":[.047,.924,.100,.049],"source_pts":pts,"quality":"classifier_silver_not_manual_truth"})
          row["errors"]=[e for e in row["errors"]if e!="hand_or_next_ambiguous"]
          row["valid"]=not row["errors"]
          data["state"][i]={**data["state"][i],"cards":[int(card.card2idx[c])for c in cards]}
          count+=1
      if seen!=len(targets):raise ValueError(f"missing exact frames {seen}/{len(targets)}")
    target=args.output_dir/path.name
    buffer=io.BytesIO()
    np.save(buffer,data,allow_pickle=True)
    target.write_bytes(lzma.compress(buffer.getvalue()))
    output.append({"battle_tag":data["battle"]["battle_tag"],"state_path":str(target),"sha256":hashlib.sha256(target.read_bytes()).hexdigest(),"next_roi_recovered":count,"attempted":len(targets),"source_sha256":item["sha256"]})
    print(json.dumps(output[-1]),flush=True)
  (args.output_dir/"summary.json").write_text(json.dumps({"phone_used":False,"battles":output,
    "preprocessing":"Author extract_bbox target_size=(600,200), INTER_CUBIC; only Next crop replaced; original raw four-hand labels must agree",
    "script_sha256":executed_source_sha},indent=2))


if __name__=="__main__":main()
