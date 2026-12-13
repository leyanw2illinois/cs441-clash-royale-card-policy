"""Offline paired 9/10-elixir release audit on frozen original-policy replay.

No phone, optimizer or interactive rollout. Changing delay does not change the
card/XY heads or make the recorded subsequent states counterfactually valid.
"""
import argparse
import hashlib
import io
import json
import lzma
import math
import socket
from collections import Counter,defaultdict
from pathlib import Path

COSTS={'cannon':3,'musketeer':4,'ice-golem':2,'the-log':2,'hog-rider':4,'skeletons':1,'ice-spirit':1,'fireball':4}


def release_delay(delay,elixir,threshold):
  if threshold is None:return delay
  if (isinstance(elixir,(int,float))and not isinstance(elixir,bool)and math.isfinite(elixir)
      and elixir==int(elixir)and threshold<=elixir<=10 and 2<delay<=20):return 0
  return delay


def score(rows,threshold):
  c=Counter(n=len(rows))
  unique=defaultdict(set)
  for r in rows:
    slot,y,x,delay=r['prediction']
    target=r['target']
    effective=release_delay(delay,r['elixir'],threshold)
    changed=effective!=delay
    ready=effective<=2 and r['card_cost']is not None and r['elixir']>=r['card_cost'] and y>=17
    near=target[3]<=2
    wait=target[3]>=10
    c['delay_wait']+=effective>2
    c['long_delay_at_least_2s']+=effective>=10
    c['forced_windows']+=changed
    c['near_n']+=near
    c['missed_near']+=near and effective>2
    c['wait_n']+=wait
    c['premature_delay']+=wait and effective<=2
    c['proxy_gate_ready']+=ready
    c['new_ready']+=ready and changed
    c['ready_premature']+=ready and wait
    c['new_ready_premature']+=ready and wait and changed
    known=bool(r['target_verified']and target[0]>=0 and target[3]<20)
    if effective<=2 and known:
      c['immediate_verified_slot_n']+=1
      c['immediate_wrong_slot']+=slot!=target[0]
      if r['position_ok']and slot==target[0]:
        distance=abs(y-target[1])+abs(x-target[2])
        c['immediate_correct_slot_xy_n']+=1
        c['immediate_correct_slot_xy_l1_sum']+=distance
        c['immediate_correct_slot_xy_over2']+=distance>2
    if changed:
      c['forced_outside_own_half']+=y<17
      c['forced_verified_slot_n']+=known
      c['forced_wrong_slot']+=known and slot!=target[0]
      if r['position_ok']and known and slot==target[0]:
        c['forced_correct_slot_xy_n']+=1
        c['forced_correct_slot_xy_over2']+=abs(y-target[1])+abs(x-target[2])>2
        c['forced_correct_slot_xy_l1_sum']+=abs(y-target[1])+abs(x-target[2])
    if ready and known:
      c['ready_verified_slot_n']+=1
      c['ready_wrong_slot']+=slot!=target[0]
      c['new_ready_verified_slot_n']+=changed
      c['new_ready_wrong_slot']+=changed and slot!=target[0]
    if ready and not known:c['ready_unknown_slot_truth']+=1
    position=bool(r['position_ok']and known and slot==target[0])
    if ready and position:
      distance=abs(y-target[1])+abs(x-target[2])
      c['ready_correct_slot_xy_n']+=1
      c['ready_correct_slot_xy_l1_sum']+=distance
      c['ready_correct_slot_xy_over2']+=distance>2
      if changed:
        c['new_ready_correct_slot_xy_n']+=1
        c['new_ready_correct_slot_xy_l1_sum']+=distance
        c['new_ready_correct_slot_xy_over2']+=distance>2
      if abs(target[2]-8.5)>=2:
        c['ready_lane_comparable_n']+=1
        c['ready_opposite_human_lane']+=(x<9)!=(target[2]<9)
    if ready:
      unique['ready_target_events'].add((r['episode'],r['event_time']))
      if changed:unique['new_ready_target_events'].add((r['episode'],r['event_time']))
    if ready and r['enemy_recent']:
      c['enemy_recent_ready']+=1
      c['enemy_recent_new_ready']+=changed
      c['enemy_recent_ready_premature']+=wait
  result=dict(c)
  result.update({k:len(v)for k,v in unique.items()})
  for key,numerator,denominator in (
      ('missed_near_fraction','missed_near','near_n'),('premature_delay_fraction','premature_delay','wait_n'),
      ('ready_wrong_slot_fraction','ready_wrong_slot','ready_verified_slot_n'),
      ('ready_xy_l1_correct_slot','ready_correct_slot_xy_l1_sum','ready_correct_slot_xy_n')):
    result[key]=c[numerator]/c[denominator]if c[denominator]else None
  return result


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument('--comparison',type=Path,required=True)
  p.add_argument('--compiled',type=Path,required=True)
  p.add_argument('--output-dir',type=Path,required=True)
  args=p.parse_args()
  args.output_dir.mkdir(parents=True,exist_ok=False)
  def offline(*a,**kw):raise OSError('Offline comparison forbids phone/network')
  socket.socket.connect=offline
  socket.create_connection=offline
  socket.getaddrinfo=offline
  import numpy as np
  source=json.loads(args.comparison.read_text())
  if not source.get('evaluation_only')or not source.get('weights_unchanged'):raise ValueError('Frozen evaluation required')
  manifest=json.loads((args.compiled/'summary.json').read_text())
  episodes={}
  for item in manifest['battles']:
    blob=Path(item['file']).read_bytes()
    if hashlib.sha256(blob).hexdigest()!=item['sha256']:raise ValueError('Compiled data hash changed')
    episodes[item['battle_tag']]=np.load(io.BytesIO(lzma.decompress(blob)),allow_pickle=True).item()
  all_rows=[]
  for tag,group in source['comparison'].items():
    records,targets,preds=group['records'],group['targets'],group['models']['original']['predictions']
    if not len(records)==len(targets)==len(preds):raise ValueError('Unpaired cached results')
    for record,target,pred in zip(records,targets,preds):
      row=episodes[tag]['rows'][record['anchor']]
      if not row['valid']or abs(row['source_pts']-record['source_pts'])>1e-6:raise ValueError('Exact state/PTS mismatch')
      if target!=record['target']:raise ValueError('Target mismatch')
      elixir=row['elixir']
      if not isinstance(elixir,(int,float))or isinstance(elixir,bool)or not math.isfinite(elixir)or not 0<=elixir<=10:raise ValueError('Invalid recognized elixir')
      card=row['cards'][pred[0]+1]
      all_rows.append({**record,'prediction':pred,'target':target,'elixir':elixir,
        'predicted_card':card,'card_cost':COSTS.get(card)})
  results={}
  groups={'all':all_rows}
  groups.update({f'split/{split}':[r for r in all_rows if r['split']==split]for split in ('train','validation','test')})
  groups.update({f'battle/{tag}':[r for r in all_rows if r['episode']==tag]for tag in episodes})
  for name,rows in groups.items():
    results[name]={rule:score(rows,threshold)for rule,threshold in (('original',None),('force10',10),('force9',9))}
  result={'phone_used':False,'training_started':False,'source_comparison_sha256':hashlib.sha256(args.comparison.read_bytes()).hexdigest(),
    'model':'frozen original 2024 StARformer epoch3; not rejected adapter',
    'rules':'delay>2 ->0 at elixir>=threshold; same current-frame slot and XY; no queued or stale suggestion',
    'proxy_gates':'known-card cost, affordability, own-side y>=17; NOT all live gates',
    'comparison':results,'recognized_elixir_histogram':dict(Counter(r['elixir']for r in all_rows)),
    'limitations':['Teacher-forced pointwise comparisons, not interactive rollouts or wins.',
      'Windows overlap and are correlated; counts are not cards actually played or seconds saved.',
      'Human future action disagreement is not tactical error ground truth; near<=0.4s, wait>=2s on original 5Hz labels.',
      'Only verified upcoming-slot and corroborated XY labels score selection/placement; unknowns stay unknown.',
      'enemy_recent means API opponent deployment in past 3s, not verified threat or optimal defense.',
      'No lower-level scene, capture freshness, cooldown, minimum interval, Trainer or card-cycle live test is simulated.']}
  (args.output_dir/'result.json').write_text(json.dumps(result,indent=2))
  (args.output_dir/'trace.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in all_rows))
  print(json.dumps({'all':results['all'],'validation':results['split/validation'],'test':results['split/test'],'elixir':result['recognized_elixir_histogram']},indent=2))


if __name__=='__main__':main()
