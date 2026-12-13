"""Extract bounded TRAIN-only rejected-event visual review, without auto-labeling."""
import argparse
import hashlib
import json
from pathlib import Path
from extract_bbd_states import video_frames


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument('--output-dir',type=Path,required=True)
  p.add_argument('--offsets',type=float,nargs=6,default=(-1.2,-.6,-.2,.2,.6,1.2))
  p.add_argument('--event-limit',type=int,choices=(1,2),default=2)
  args=p.parse_args()
  args.output_dir.mkdir(parents=True,exist_ok=False)
  import cv2
  import numpy as np
  compiled=Path('/Users/leyanwang/tools/KataCR-bbd-states/20261015-final-compiled')
  source=Path('/Users/leyanwang/Downloads/battle_of_BBD.MP4')
  records=[]
  for tag in ('00YYY0RULR89','00YYY0RUQVLR','00YYY0RURCUQ'):
    action_path=compiled/f'{tag}.npy.actions.json'
    actions=json.loads(action_path.read_text())
    for action in [a for a in actions if not a['accepted']][:args.event_limit]:
      stem=f'{tag}_event{action["event_index"]:03}'
      panels=[]
      # API time only chooses a review interval, never supplies a visible label.
      for offset in args.offsets:
        pts,frame=next(video_frames(source,action['video_t']+offset,.12,limit=1,fps=10))
        name=f'{stem}_{offset:+.1f}.png'
        target=args.output_dir/name
        if not cv2.imwrite(str(target),frame):raise OSError('image write failed')
        crop=cv2.resize(frame[int(frame.shape[0]*.808):int(frame.shape[0]*.98)],(600,180))
        cv2.putText(crop,f'{pts:.6f}s / {offset:+.1f}',(4,16),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,255,255),1)
        panels.append(crop)
        records.append({'battle_tag':tag,'event_index':action['event_index'],'split':'train',
          'source_pts':pts,'source_video':str(source),'file':str(target),
          'image_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
          'hand_labels':None,'next_label':None,'elixir_label':None,
          'quality':'unreviewed_original_pixels_not_training_truth',
          'action_audit_sha256':hashlib.sha256(action_path.read_bytes()).hexdigest()})
      cv2.imwrite(str(args.output_dir/f'{stem}_hands.jpg'),np.concatenate(panels,axis=0))
  (args.output_dir/'review.json').write_text(json.dumps({'phone_used':False,
    'source_unchanged':True,'records':records,'note':'No held-out test groups used; no guessed unit/HP/slot or location labels.'},indent=2))
  print(json.dumps({'frames':len(records),'output':str(args.output_dir)}),flush=True)


if __name__=='__main__':main()
