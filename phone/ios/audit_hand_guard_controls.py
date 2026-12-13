"""Offline paired guard audit; failed-game predictions are not expert labels."""
import argparse
import hashlib
import json
import os
import socket
from collections import Counter
from pathlib import Path


def main():
  parser=argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--output-dir',type=Path,required=True)
  args=parser.parse_args()
  args.output_dir.mkdir(parents=True,exist_ok=False)
  os.environ.update(JAX_PLATFORMS='cpu',MPLCONFIGDIR='/private/tmp/katacr-control-mpl')
  def offline(*a,**kw):
    raise OSError('offline audit forbids phone/network connections')
  socket.socket.connect=offline
  socket.create_connection=offline
  import cv2
  import numpy as np
  import training_camp_shadow as shadow
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.classification.predict import CardClassifier
  from katacr.classification.elixir.predict import ElixirClassifier
  from katacr.build_dataset.utils.split_part import process_part
  card=CardClassifier(shadow.DEFAULT_CHECKPOINT_ROOT/'CardClassification-checkpoints')
  cost=ElixirClassifier(shadow.DEFAULT_CHECKPOINT_ROOT/'ElixirClassification-checkpoints')
  corrector=shadow.KnownDeckCardCorrector(card,cost)
  counts=Counter()
  records=[]
  panels=[]

  def evaluate(blob,identity,receipt=None):
    image=cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_COLOR)
    if image is None:raise ValueError('source image decode failed')
    part=process_part(image,3)
    corrector.min_hand_art_support=0.
    corrector.process_part3(part,pil=False)
    baseline=dict(corrector.last_diagnostics)
    corrector.min_hand_art_support=.01
    corrector.process_part3(part,pil=False)
    guarded=dict(corrector.last_diagnostics)
    if guarded['accepted'] and (not baseline['accepted'] or guarded['cards']!=baseline['cards']):
      raise AssertionError('rejection-only guard changed/created accepted assignment')
    counts['samples']+=1
    counts['baseline_accepted']+=int(baseline['accepted'])
    counts['guarded_accepted']+=int(guarded['accepted'])
    extra=baseline['accepted'] and not guarded['accepted']
    counts['additional_rejections']+=int(extra)
    if receipt:
      counts['receipt_samples']+=1
      counts['receipt_baseline_accepted']+=int(baseline['accepted'])
      counts['receipt_guarded_accepted']+=int(guarded['accepted'])
    records.append({'source':identity,'source_sha256':hashlib.sha256(blob).hexdigest(),
      'baseline':baseline,'guarded':guarded,'receipt_evidence':receipt,
      'ground_truth_labels':None,'expert_imitation_approved':False})
    if extra or receipt:
      panel=cv2.resize(part,(600,160))
      cv2.putText(panel,identity[:75],(4,18),cv2.FONT_HERSHEY_SIMPLEX,.36,(0,255,255),1)
      panels.append(panel)

  root=Path(__file__).resolve().parent/'test_out/phone_collection_20261015'
  for session in (1,2):
    live=root/f'live{session:02}'
    for receipt_path in sorted(live.glob('action_*/result.json')):
      receipt=json.loads(receipt_path.read_text())
      evaluate((receipt_path.parent/'before.png').read_bytes(),
        f'session{session}/{receipt_path.parent.name}/before',
        {'card':receipt.get('card'),'consumed_confirmed':receipt.get('card_consumed_confirmed'),
         'note':'Execution receipt, not independent five-slot identity truth.'})
    recording=Path(f'/Users/leyanwang/tools/KataCR-phone-data/20261015-session{session:02}')
    audit=json.loads((root/f'final_audit{session:02}/audit.json').read_text())
    actions=audit['actions']
    begin=min(a['nearest_recorded_source']['elapsed_seconds'] for a in actions)
    # Fixed 60-second window after first action, at most one frame/second.
    # Includes transitions and eventual result; no assumed truth is supplied.
    rows=[json.loads(line) for line in (recording/'frames.jsonl').read_text().splitlines()]
    buckets=set()
    with (recording/'frames.mjpeg').open('rb')as source:
      for row in rows:
        elapsed=row['elapsed_seconds']
        bucket=int(elapsed-begin)
        if elapsed<begin or elapsed>begin+60 or bucket in buckets:continue
        buckets.add(bucket)
        source.seek(row['offset'])
        evaluate(source.read(row['bytes']),f'session{session}/raw{row["frame"]}@{elapsed:.2f}')
  (args.output_dir/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
  if panels:
    while len(panels)%2:panels.append(np.zeros_like(panels[0]))
    sheet=np.concatenate([np.concatenate(panels[i:i+2],axis=1)for i in range(0,len(panels),2)],axis=0)
    cv2.imwrite(str(args.output_dir/'additional_rejections_and_receipts.jpg'),sheet)
  result={'phone_used':False,'counts':dict(counts),'guard_floor':.01,
    'rejection_only_invariant_passed':True,'live_enabled':False,
    'limitations':['Unlabeled raw-frame coverage audit, not accuracy or policy improvement.',
      'Receipts prove card consumption, not independent complete hand identities.',
      'Both recordings are nonexpert failures, not imitation targets.']}
  (args.output_dir/'summary.json').write_text(json.dumps(result,indent=2))
  print(json.dumps(result),flush=True)


if __name__=='__main__':main()
