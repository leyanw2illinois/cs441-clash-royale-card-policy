"""Extract source-PTS modern-unit review evidence, never auto-label API XY as a box."""
import argparse
import hashlib
import json
from pathlib import Path
from extract_bbd_states import video_frames


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument("--output-dir",type=Path,required=True)
  p.add_argument("--offsets",type=float,nargs=2,default=(.8,1.6))
  args=p.parse_args()
  args.output_dir.mkdir(exist_ok=False,parents=True)
  import cv2
  import numpy as np
  source=Path("/Users/leyanwang/Downloads/battle_of_BBD_aligned.json")
  blob=source.read_bytes()
  battles=sorted(json.loads(blob)["battles"],key=lambda b:b["video"]["start_s"])
  records=[]
  for battle in battles:
    modern=[c for c in battle["opponent_deck"]if "-hero"in c or "-ev"in c or c in ("goblin-demolisher","berserker")]
    for variant in modern:
      family=variant.split("-hero")[0].split("-ev")[0]
      event=next((e for e in battle["events"]if not e["is_bbd"]and not e["is_ability"]and e["card"]==family),None)
      if event is None:continue
      stem=f'{battle["battle_tag"]}_{variant}'
      images=[]
      evidence=[]
      for offset in args.offsets:
        pts,image=next(video_frames(Path("/Users/leyanwang/Downloads/battle_of_BBD.MP4"),event["video_t"]+offset,.1,limit=1,fps=5))
        target=args.output_dir/f"{stem}_{offset}.png"
        if not cv2.imwrite(str(target),image):raise OSError("image export failed")
        # Approximate grid-derived API marker is REVIEW ONLY, not a unit box.
        x=int((.021+.96*event["x_view"]/18000)*645)
        y=int((.073+.7*event["y_view"]/32000)*1398)
        marked=image.copy()
        cv2.drawMarker(marked,(x,y),(0,255,255),cv2.MARKER_CROSS,25,2)
        cv2.putText(marked,f"{variant} +{offset}s",(12,35),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2)
        images.append(cv2.resize(marked,(323,699)))
        evidence.append({"file":str(target),"source_pts":pts,"sha256":hashlib.sha256(target.read_bytes()).hexdigest()})
      panel=args.output_dir/f"{stem}_pair.jpg"
      cv2.imwrite(str(panel),np.concatenate(images,axis=1))
      records.append({"battle_tag":battle["battle_tag"],"variant_in_deck":variant,"family":family,
        "event_time":event["video_t"],"event_xy_cells":[event["x_view"]/1000,event["y_view"]/1000],
        "variant_on_this_cycle":"unverified; evolution slot does not prove evolved deployment",
        "unit_box":None,"visual_review":"pending","evidence":evidence,"panel":str(panel)})
      print(json.dumps({"extracted":stem}),flush=True)
  (args.output_dir/"review.json").write_text(json.dumps({"phone_used":False,"aligned_sha256":hashlib.sha256(blob).hexdigest(),"records":records},indent=2))


if __name__=="__main__":main()
