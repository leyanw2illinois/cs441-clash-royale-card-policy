"""Read-only offline coverage/wait attribution, without invented tactical truth."""
import argparse
import json
from collections import Counter,defaultdict
from pathlib import Path


def summarize_records(records):
  grouped=defaultdict(list)
  for row in records:grouped['/'.join(row[k]for k in ('cohort','split','mode'))].append(row)
  result={}
  for key,rows in grouped.items():
    result[key]={'n':len(rows),'near':sum(r['target'][3]<=2 for r in rows),
      'wait':sum(r['target'][3]>=10 for r in rows),
      'verified_slot_active':sum(r['target'][0]>=0 and r['target'][3]<20 for r in rows),
      'verified_position_active':sum(r['position_ok'] and r['target'][3]<20 for r in rows),
      'unique_episode_anchor':len({(r['episode'],r['anchor'])for r in rows}),
      'span_seconds_range':[min(r['span']for r in rows),max(r['span']for r in rows)]}
  return result


def summarize_events(events):
  ticks=[r for r in events if r.get('event')=='decision_tick']
  groups=defaultdict(Counter)
  trace=[]
  for r in ticks:
    c=r.get('raw_candidate')
    if not c:continue
    units=r.get('opponent_perception',{}).get('policy_units',[])
    non_towers=[u for u in units if not u.get('is_tower')]
    added=r.get('opponent_perception',{}).get('added_unit_counts',{})
    reason=r.get('candidate_rejected','not_rejected_at_decision')
    flags=['all','opponent_units_present'if non_towers else 'no_detected_opponent_units',
      'short_history'if c['history_steps']<16 else 'history_at_least_16']
    if r['elixir']>=10:flags.append('full_elixir')
    if any(v>0 for v in added.values()):flags.append('detected_opponent_count_increase')
    for flag in flags:
      groups[flag]['n']+=1
      groups[flag][reason]+=1
    trace.append({'frame_id':r['frame_id'],'game_time':r['game_time'],
      'history_steps':c['history_steps'],'elixir':r['elixir'],
      'detected_opponent_non_tower_count':len(non_towers),
      'detected_added_unit_counts':added,'predicted_delay_5fps_steps':c['delay'],
      'candidate_rejected':r.get('candidate_rejected'),
      'observed_threat_ground_truth':None,'optimal_response_ground_truth':None})
  return {'ticks':len(ticks),'candidate_ticks':len(trace),
    'groups':{k:dict(v)for k,v in groups.items()},'trace':trace}


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument('--records',type=Path,required=True)
  p.add_argument('--collection',type=Path,required=True)
  p.add_argument('--output-dir',type=Path,required=True)
  args=p.parse_args()
  args.output_dir.mkdir(parents=True,exist_ok=False)
  results={'phone_used':False,'new_training_started':False,
    'coverage':summarize_records(json.loads(args.records.read_text())),'live_failures':{},
    'limitations':['Detected enemy presence/count increase is not independent threat truth.',
      'A rejected candidate is not necessarily a tactical mistake or an affordable safe action.',
      'Repeated anchors/modes and adjacent video states are not independent deployments.',
      'Original phone failures are not expert imitation labels or RL rewards.']}
  for name in ('live01','live02'):
    rows=[json.loads(line)for line in (args.collection/name/'events.jsonl').read_text().splitlines()]
    summary=summarize_events(rows)
    trace=summary.pop('trace')
    (args.output_dir/f'{name}_trace.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in trace))
    results['live_failures'][name]=summary
  (args.output_dir/'summary.json').write_text(json.dumps(results,indent=2))
  print(json.dumps(results['live_failures'],indent=2))


if __name__=='__main__':main()
