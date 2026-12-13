"""Independent 10fps source-PTS elixir-spend audit of isolated 4-elixir plays."""
import argparse
import json
import os
import re
import socket
from pathlib import Path


def main():
  parser=argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output-dir",type=Path,required=True)
  args=parser.parse_args()
  if args.output_dir.exists():
    raise FileExistsError("fresh audit directory required")
  args.output_dir.mkdir(parents=True)
  os.environ.update(JAX_PLATFORMS="cpu",KATACR_CONTROL="none",KATACR_TAP_MODE="dry",OMP_NUM_THREADS="1",MPLCONFIGDIR="/private/tmp/katacr-temporal-mpl")
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS",None)
  def offline(*a,**k):
    raise OSError("offline timing audit forbids network/device access")
  socket.socket.connect=offline
  socket.create_connection=offline
  socket.getaddrinfo=offline
  import numpy as np
  import cv2
  from offline_bbd_runtime import load_shadow
  from extract_bbd_states import video_frames
  shadow=load_shadow(args.output_dir)
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  results=[]
  data=json.loads(Path("/Users/leyanwang/Downloads/battle_of_BBD_aligned.json").read_text())
  with shadow.KataCRRuntimePatches(shadow.DEFAULT_CHECKPOINT_ROOT,shadow.DEFAULT_PADDLEOCR_ROOT):
    from katacr.ocr_text.paddle_ocr import OCR
    from katacr.build_dataset.utils.split_part import process_part,extract_bbox
    ocr=OCR(use_gpu=False,lang="en")
    for battle in sorted(data["battles"],key=lambda b:b["video"]["start_s"]):
      own=[e for e in battle["events"]if e["is_bbd"]and not e["is_ability"]]
      eligible=[e for e in own if e["card"]in ("hog-rider","musketeer","fireball")and all(abs(e["video_t"]-p["video_t"])>1.2 for p in own if p is not e)]
      selected=[eligible[int(i)]for i in np.linspace(0,len(eligible)-1,min(3,len(eligible)),dtype=int)]
      for event in selected:
        frames=list(video_frames(Path("/Users/leyanwang/Downloads/battle_of_BBD.MP4"),event["video_t"]-.6,1.4,fps=10))
        crops=[extract_bbox(process_part(frame,3),*shadow.IOS_ELIXIR_BBOX)for pts,frame in frames]
        readings=ocr([crop.copy()for crop in crops],det=False,pil=False)
        rows=[]
        for (pts,frame),crop,reading in zip(frames,crops,readings):
          candidates=[]
          for item in reading or []:
            if isinstance(item,(list,tuple))and len(item)==2 and isinstance(item[0],str):
              label,confidence=item
              if re.fullmatch(r"\s*\d{1,2}\s*",label)and float(confidence)>=.85 and int(label)<=10:
                candidates.append((int(label),float(confidence)))
          value,confidence=max(candidates,key=lambda p:p[1])if candidates else (None,None)
          rows.append({"source_pts":pts,"elixir":value,"confidence":confidence})
        spends=[]
        for pre,post in zip(rows,rows[1:]):
          if pre["elixir"]is not None and post["elixir"]is not None and 3<=pre["elixir"]-post["elixir"]<=4:
            spends.append({"interval_source_pts":[pre["source_pts"],post["source_pts"]],
              "interval_relative_to_API_seconds":[pre["source_pts"]-event["video_t"],post["source_pts"]-event["video_t"]],
              "elixir_before":pre["elixir"],"elixir_after":post["elixir"]})
        for index in (0,len(frames)//2,len(frames)-1):
          cv2.imwrite(str(args.output_dir/f'{battle["battle_tag"]}_{event["t_tick"]}_{index}.png'),crops[index])
        result={"battle_tag":battle["battle_tag"],"card":event["card"],"API_video_t":event["video_t"],
          "readings":rows,"spend_candidates":spends,"verified_unique_spend":len(spends)==1,
          "limitation":"Confident numeric OCR and isolated known 4-elixir play; still machine annotation, not manual truth."}
        results.append(result)
        (args.output_dir/"result.json").write_text(json.dumps({"phone_used":False,"events":results},indent=2))
        print(json.dumps({"battle":battle["battle_tag"],"card":event["card"],"spends":spends}),flush=True)


if __name__=="__main__":
  main()
