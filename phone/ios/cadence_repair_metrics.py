"""Paired fixed acceptance rules for cadence repair; no threshold fitting."""
import math


def metrics(records,predictions):
  if len(records)!=len(predictions):raise ValueError('unpaired predictions')
  out={'n':len(records),'near_n':0,'false_wait_n':0,'wait_n':0,'premature_n':0,
    'slot_n':0,'wrong_slot_n':0,'position_n':0,'position_l1_sum':0,
    'position_exact_n':0,'long_wait_n':0}
  for r,p in zip(records,predictions):
    slot,y,x,delay=map(int,p)
    if not(0<=slot<4 and 0<=y<32 and 0<=x<18 and 0<=delay<=20):raise ValueError('bad prediction')
    target=r['target']
    out['long_wait_n']+=delay>=10
    near=target[3]<=2
    wait=target[3]>=10
    out['near_n']+=near
    out['false_wait_n']+=near and delay>2
    out['wait_n']+=wait
    out['premature_n']+=wait and delay<=2
    active=target[3]<20
    if active and target[0]>=0:
      out['slot_n']+=1
      out['wrong_slot_n']+=slot!=target[0]
    if active and r['position_ok']:
      out['position_n']+=1
      d=abs(y-target[1])+abs(x-target[2])
      out['position_l1_sum']+=d
      out['position_exact_n']+=d==0
  for name,num,den in (('false_wait','false_wait_n','near_n'),('premature','premature_n','wait_n'),
      ('wrong_slot','wrong_slot_n','slot_n'),('position_l1','position_l1_sum','position_n')):
    out[name]=out[num]/out[den]if out[den]else None
  return out


def paired_check(records,baseline,candidate):
  before,after=metrics(records,baseline),metrics(records,candidate)
  failures=[]
  for field in ('false_wait','premature','wrong_slot_n','position_l1'):
    a,b=before[field],after[field]
    if a is not None and b is not None and b>a+1e-9:failures.append(field)
  common=[]
  for r,a,b in zip(records,baseline,candidate):
    target=r['target']
    if r['position_ok']and target[3]<20 and target[0]>=0 and a[0]==b[0]==target[0]:
      common.append((target,a,b))
  if common:
    old_l1=sum(abs(a[1]-t[1])+abs(a[2]-t[2])for t,a,b in common)/len(common)
    new_l1=sum(abs(b[1]-t[1])+abs(b[2]-t[2])for t,a,b in common)/len(common)
    if new_l1>old_l1+1e-9:failures.append('common_correct_slot_l1')
    lane=[(t,a,b)for t,a,b in common if abs(t[2]-8.5)>=2]
    old_lane=sum((a[2]<9)!=(t[2]<9)for t,a,b in lane)
    new_lane=sum((b[2]<9)!=(t[2]<9)for t,a,b in lane)
    if new_lane>old_lane:failures.append('opposite_lane_n')
  else:old_l1=new_l1=None;lane=[];old_lane=new_lane=0
  return {'baseline':before,'candidate':after,'failures':failures,
    'common_correct_slot_n':len(common),'common_correct_slot_l1':[old_l1,new_l1],
    'lane_n':len(lane),'opposite_lane_n':[old_lane,new_lane]}


def assess_views(records,predictions,*,split):
  """Candidate uses dense + trimmed phones; compare each to original full view."""
  if len(records)!=len(predictions):raise ValueError('unpaired assessment lengths')
  keys=[(r['episode'],r['anchor'],r['mode'])for r in records if r['split']==split]
  if len(keys)!=len(set(keys)):raise ValueError('duplicate assessment key')
  by_key={(r['episode'],r['anchor'],r['mode']):(r,p)for r,p in zip(records,predictions)if r['split']==split}
  groups={}
  failures=[]
  improvement=0
  dense_anchors={(e,a)for e,a,m in by_key if m=='dense'}
  if not dense_anchors:failures.append('missing_dense_coverage')
  for mode in ('dense','phone_irregular','phone_confirmation_gap'):
    source=[(r,p)for (e,a,m),(r,p)in by_key.items()if m==mode]
    if {(r['episode'],r['anchor'])for r,p in source}!=dense_anchors or not source:
      failures.append(mode+':unpaired_anchor_coverage')
    target_records=[];original=[];new=[]
    for r,_ in source:
      key=(r['episode'],r['anchor'],mode if mode=='dense'else mode+'_10s')
      if key not in by_key:
        failures.append(mode+':coverage')
        continue
      rr,p=by_key[key]
      if rr['target']!=r['target'] or rr['indices'][-1]!=r['anchor'] or r['indices'][-1]!=r['anchor']:
        raise ValueError('paired physical views disagree on target or current anchor')
      target_records.append(rr)
      original.append(r['original_prediction'])
      new.append(list(map(int,p)))
    result=paired_check(target_records,original,new)
    if len(target_records)!=len(source):result['failures'].append('coverage')
    if mode=='dense'and original!=new:result['failures'].append('native_not_identical')
    if mode!='dense':improvement+=result['baseline']['false_wait_n']-result['candidate']['false_wait_n']
    groups[mode]=result
    failures.extend(mode+':'+s for s in result['failures'])
  if improvement<1:failures.append('no_near_wait_improvement')
  return {'split':split,'groups':groups,'false_wait_reduction':improvement,
    'passed':not failures,'failures':failures}
