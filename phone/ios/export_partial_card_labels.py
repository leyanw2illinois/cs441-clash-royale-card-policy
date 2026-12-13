"""Export visually reviewed TRAIN-only card crops; unknowns stay masked."""
import argparse
import hashlib
import json
from pathlib import Path


def expand_panel(panel):
  if 'hand_by_frame' in panel:
    return list(zip(panel['hand_by_frame'],panel['next_by_frame'],panel['elixir_by_frame']))
  pre,last=panel['first_five_frames'],panel['last_frame']
  return [(pre['hand'],pre['next'],e)for e in pre['elixir']]+[(last['hand'],last['next'],last['elixir'])]


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument('--experiment',type=Path,required=True)
  p.add_argument('--output-dir',type=Path,required=True)
  args=p.parse_args()
  if not str(args.output_dir.resolve()).startswith('/Users/leyanwang/tools/'):
    raise ValueError('Perception dataset must be stored under tools, not Drive')
  args.output_dir.mkdir(parents=True,exist_ok=False)
  import cv2
  import numpy as np
  from offline_bbd_runtime import load_shadow
  profile_dir=args.experiment/'partial_card_export_profile'
  profile_dir.mkdir(parents=True,exist_ok=True)
  shadow=load_shadow(profile_dir)
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.build_dataset.utils.split_part import process_part,extract_bbox
  from katacr.build_dataset.constant import part3_bbox_params
  rows=[]
  unknown=0
  for directory,labels_name in (('rejected_train_review','reviewed_labels.json'),
      ('rejected_train_review','second_event_labels.json'),('earlier_train_review','reviewed_labels.json')):
    root=args.experiment/directory
    manifest=json.loads((root/'review.json').read_text())
    labels_path=root/labels_name
    labels=json.loads(labels_path.read_text())
    if labels['complete_policy_state_approved']:raise ValueError('Expected partial-only labels')
    for panel in labels['panels']:
      sources=[r for r in manifest['records'] if r['battle_tag']==panel['battle_tag'] and r['event_index']==panel['event_index']]
      values=expand_panel(panel)
      if len(sources)!=len(values):raise ValueError('Annotation/source length differs')
      for source,(hand,next_card,elixir) in zip(sources,values):
        if source['split']!='train':raise ValueError('Only TRAIN frames allowed')
        blob=Path(source['file']).read_bytes()
        if hashlib.sha256(blob).hexdigest()!=source['image_sha256']:raise ValueError('Reviewed source image changed')
        frame=cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_COLOR)
        part=process_part(frame,3)
        for slot,label in enumerate([next_card,*hand]):
          if label is None:
            unknown+=1
            continue
          if label not in shadow.HOG_26_DECK:raise ValueError('Unexpected label')
          crop=(extract_bbox(frame,.047,.924,.100,.049) if slot==0 else extract_bbox(part,*part3_bbox_params[slot]))
          name=f'{directory}_{source["battle_tag"]}_e{source["event_index"]}_{source["source_pts"]:.6f}_s{slot}.png'
          target=args.output_dir/name
          if not cv2.imwrite(str(target),crop):raise OSError('Crop export failed')
          rows.append({'file':str(target),'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
            'label':label,'slot':slot,'split':'train','source_pts':source['source_pts'],
            'battle_tag':source['battle_tag'],'source_image_sha256':source['image_sha256'],
            'annotation_sha256':hashlib.sha256(labels_path.read_bytes()).hexdigest(),
            'quality':'assistant_visual_partial_perception_label',
            'policy_imitation_approved':False,'unit_or_hp_labels':None})
  (args.output_dir/'labels.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in rows))
  summary={'phone_used':False,'crops':len(rows),'unknown_slots_masked':unknown,
    'source_frames':54,'split':'train_only_no_validation_claim','policy_states_added':0,
    'no_new_model_trained':True,'next_crop':'full-frame xywh .047,.924,.100,.049',
    'hand_crop':'original author process_part(3) and part3_bbox_params',
    'limitation':'Adjacent selected-card frames are correlated; split by game before future classifier evaluation.'}
  (args.output_dir/'summary.json').write_text(json.dumps(summary,indent=2))
  print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
