"""Original classifier diagnostic on reviewed TRAIN crops, not a test score."""
import argparse
import hashlib
import json
import os
import socket
from collections import Counter,defaultdict
from pathlib import Path


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument('--dataset',type=Path,required=True)
  p.add_argument('--output-dir',type=Path,required=True)
  args=p.parse_args()
  args.output_dir.mkdir(parents=True,exist_ok=False)
  os.environ['JAX_PLATFORMS']='cpu'
  def offline(*a,**kw):raise OSError('Offline diagnostic forbids phone/network')
  socket.socket.connect=offline
  socket.create_connection=offline
  import cv2
  import numpy as np
  from offline_bbd_runtime import load_shadow
  shadow=load_shadow(args.output_dir)
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.classification.predict import CardClassifier
  model=CardClassifier(shadow.DEFAULT_CHECKPOINT_ROOT/'CardClassification-checkpoints')
  rows=[json.loads(line)for line in (args.dataset/'labels.jsonl').read_text().splitlines()]
  counts=defaultdict(Counter)
  predictions=[]
  misses=[]
  for row in rows:
    if row['split']!='train':raise ValueError('Expected TRAIN only')
    blob=Path(row['file']).read_bytes()
    if hashlib.sha256(blob).hexdigest()!=row['sha256']:raise ValueError('crop changed')
    crop=cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_COLOR)
    probs=shadow.KnownDeckCardCorrector._model_probabilities(model,[crop],rgb=False)[0]
    predicted=model.idx2card[str(int(probs.argmax()))]
    normalized=shadow.normalize_policy_card_name(predicted)
    correct=normalized==row['label']
    for group in ('all','next'if row['slot']==0 else 'hand',row['label']):
      counts[group]['n']+=1
      counts[group]['correct']+=int(correct)
    predictions.append({**row,'original_predicted':predicted,'correct':correct,'confidence':float(probs.max())})
    if not correct:
      panel=cv2.resize(crop,(180,140))
      cv2.putText(panel,f'{row["label"]}>{predicted}'[:28],(2,15),cv2.FONT_HERSHEY_SIMPLEX,.33,(0,255,255),1)
      misses.append(panel)
  if misses:
    while len(misses)%4:misses.append(np.zeros_like(misses[0]))
    cv2.imwrite(str(args.output_dir/'misclassified.jpg'),np.concatenate([np.concatenate(misses[i:i+4],axis=1)for i in range(0,len(misses),4)]))
  (args.output_dir/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in predictions))
  summary={'phone_used':False,'new_model_trained':False,'counts':{k:dict(v)for k,v in counts.items()},
    'dataset_sha256':hashlib.sha256((args.dataset/'labels.jsonl').read_bytes()).hexdigest(),
    'scope':'TRAIN-only correlated partial-crop diagnostic, not held-out validation or joint cost/deck acceptance',
    'original_weights_unchanged':True}
  (args.output_dir/'summary.json').write_text(json.dumps(summary,indent=2))
  print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
