"""Existing-development timing-only safe-release ceiling; no model/phone I/O."""
import argparse
import hashlib
import json
from pathlib import Path


def audit(rows):
  output={}
  for name,selected in (("author_phone",[r for r in rows if r['cohort']=='author'and r['mode']!='dense']),
      ("bbd",[r for r in rows if r['cohort']=='bbd'])):
    subset=[r for r in selected if r['target'][3]<=2 and r['baseline_prediction'][3]>2]
    counts={'all_development_windows':len(selected),'near_false_wait_n':len(subset),
      'verified_wrong_slot_n':0,'slot_unknown_n':0,'correct_slot_xy_unknown_n':0,
      'correct_slot_large_l1_n':0,'safe_consistency_releasable_n':0}
    details=[]
    for r in subset:
      p=r['baseline_prediction'];t=r['target']
      if not r.get('slot_target_mask',r.get('target_verified',True)):
        category='slot_unknown_n';distance=None
      elif p[0]!=t[0]:category='verified_wrong_slot_n';distance=None
      elif not r.get('position_target_mask',r.get('position_ok',False)):
        category='correct_slot_xy_unknown_n';distance=None
      else:
        distance=abs(p[1]-t[1])+abs(p[2]-t[2])
        category='safe_consistency_releasable_n'if distance<=2 else'correct_slot_large_l1_n'
      counts[category]+=1
      details.append({'episode':r['episode'],'anchor':r['anchor'],'mode':r['mode'],
        'category':category,'clean_prediction':p,'target':t,'l1_if_comparable':distance})
    output[name]={'counts':counts,'rows':details}
  return output


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument('--records',type=Path,required=True)
  p.add_argument('--output',type=Path,required=True)
  args=p.parse_args()
  # Discard train/test before reading target or prediction quality fields.
  rows=[r for r in json.loads(args.records.read_text())if r['split']=='validation']
  result={'phone_used':False,'new_model_forward':False,'test_quality_read':False,
    'source_sha256':hashlib.sha256(args.records.read_bytes()).hexdigest(),'groups':audit(rows),
    'meaning':'Demonstration-consistency ceiling only. Not tactical safety proof or newly trained model performance. Unknown labels cannot establish safe new release.'}
  with args.output.open('x')as f:json.dump(result,f,indent=2)
  print(json.dumps({k:v['counts']for k,v in result['groups'].items()}))


if __name__=='__main__':main()
