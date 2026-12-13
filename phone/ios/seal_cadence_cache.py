"""Bind deterministic cache rows/tokens/protocol before viewing new scores."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument('--experiment',type=Path,required=True)
  p.add_argument('--cache',type=Path,required=True)
  args=p.parse_args()
  root=Path(__file__).resolve().parent
  protocol=json.loads((args.experiment/'PROTOCOL.json').read_text())
  old=root/'test_out/three_hour_experiment_20261015/round01/manifest.json'
  if digest(old)!=protocol['split']['author_train']['manifest_sha256']:raise ValueError('Pinned train selection changed')
  manifest=json.loads((args.cache/'manifest.json').read_text())
  rows=json.loads((args.cache/'records.json').read_text())
  if digest(Path(manifest['tokens_file']))!=manifest['tokens_sha256']:raise ValueError('Token cache changed')
  if manifest['script_sha256']!=digest(root/'build_phone_cadence_cache.py'):raise ValueError('Executed cache builder provenance differs')
  if any(r['split']=='validation'and'20240512_122400'not in r['episode']or
      r['split']=='test'and'20240512_133140'not in r['episode']for r in rows):raise ValueError('Whole-group split mismatch')
  if len({(r['episode'],r['anchor'],r['mode'])for r in rows})!=len(rows):raise ValueError('Duplicate rows')
  if any(r['indices']!=sorted(set(r['indices']))or r['indices'][-1]!=r['anchor']or
      r['actual_steps']!=len(r['indices'])or not 4<=r['actual_steps']<=50 for r in rows):raise ValueError('Invalid real-frame history')
  sources=[args.cache/'records.json',args.cache/'manifest.json',args.experiment/'PROTOCOL.json',
    args.experiment/'AMENDMENT_01.json',args.experiment/'IMPLEMENTATION_METADATA.json',
    root/'cadence_action_adapter.py',root/'cadence_repair_loss.py',root/'cadence_repair_metrics.py']
  receipt={'phone_used':False,'performance_metrics_revealed':False,'rows':len(rows),
    'hashes':{str(f.resolve()):digest(f)for f in sources},
    'fallback_counts':{s:sum(r.get('trim_rejected',False)for r in rows if r['split']==s)for s in ('train','validation','test')}}
  with(args.experiment/'PROVENANCE.json').open('x')as f:json.dump(receipt,f,indent=2)
  # Counts/provenance are not holdout prediction quality.
  print(json.dumps({'sealed':True,'rows':len(rows),'model_scores_revealed':False}))


if __name__=='__main__':main()
