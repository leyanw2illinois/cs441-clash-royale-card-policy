"""Re-score saved offline traces with paired rules; no inference or phone IO."""
import argparse
import hashlib
import json
from pathlib import Path
from compare_elixir_release import score


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument('--bbd-trace',type=Path,required=True)
  p.add_argument('--author-trace',type=Path,required=True)
  p.add_argument('--output',type=Path,required=True)
  args=p.parse_args()
  result={'phone_used':False,'weights_modified':False,'training_started':False,'datasets':{},'trace_sha256':{}}
  for name,path in (('bbd',args.bbd_trace),('author',args.author_trace)):
    rows=[json.loads(line)for line in path.read_text().splitlines()]
    groups={'all':rows}
    for split in ('train','validation','test'):
      groups[f'split/{split}']=[r for r in rows if r['split']==split]
    for mode in sorted({r['mode']for r in rows}):
      for split in ('train','validation','test'):
        groups[f'{split}/{mode}']=[r for r in rows if r['mode']==mode and r['split']==split]
    for episode in sorted({r['episode']for r in rows}):
      groups[f'episode/{episode}']=[r for r in rows if r['episode']==episode]
    result['datasets'][name]={'windows':len(rows),'unique_episode_anchors':len({(r['episode'],r['anchor'])for r in rows}),
      'high_elixir9_windows':sum(r['elixir']==9 for r in rows),'full_elixir10_windows':sum(r['elixir']==10 for r in rows),
      'unknown_elixir_windows':sum(r['elixir']is None for r in rows),
      'comparison':{key:{rule:score(rs,t)for rule,t in (('original',None),('force10',10),('force9',9))}for key,rs in groups.items()}}
    result['trace_sha256'][name]=hashlib.sha256(path.read_bytes()).hexdigest()
  result['limitations']=['Correlated teacher-forced windows, not real elapsed wait savings or card deployments.',
    'Author card-cost/proxy-ready gates unavailable; only raw head suggestion statistics are compared there.',
    'Disagreement from recorded human future actions/locations is not proof of wrong tactical defense.',
    'No new blind test and no threshold optimization or live deployment.']
  with args.output.open('x')as f:json.dump(result,f,indent=2)
  print(json.dumps({name:{k:v for k,v in d.items()if k!='comparison'}for name,d in result['datasets'].items()}))


if __name__=='__main__':main()
