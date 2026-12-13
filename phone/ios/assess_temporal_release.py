"""Fail-closed audit of existing wait/XY non-regression; never deploys a model."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def assess(arm,integration):
  failures=[]
  chosen=arm.get('chosen_step')
  selected=next((r for r in arm.get('history',[])if r.get('step')==chosen),None)
  if selected is None or selected.get('validation_gate_failures')!=[]:
    failures.append({'reason':'selected_validation_checkpoint_not_proven_eligible'})
  tests=arm.get('comparison',{})
  if not tests:failures.append({'reason':'missing_cohort_comparisons'})
  for cohort,pair in tests.items():
    for metric in ('false_wait','premature_play','position_l1'):
      original,adapted=(pair.get(k,{}).get(metric)for k in ('original','adapted'))
      if not all(isinstance(v,(int,float))and not isinstance(v,bool)and math.isfinite(v)for v in (original,adapted)):
        failures.append({'cohort':cohort,'metric':metric,'reason':'missing_or_nonfinite_metric'})
      elif adapted>original+1e-9:
        failures.append({'cohort':cohort,'metric':metric,'original':original,'adapted':adapted,'reason':'regression'})
  checks=integration.get('checks',[])
  if integration.get('source_params_unchanged')is not True or len(checks)<2 or any(
      c.get('all_heads_argmax_equal')is not True or not isinstance(c.get('maximum_error'),(int,float))
      or not math.isfinite(c['maximum_error'])or c['maximum_error']>2e-4 for c in checks):
    failures.append({'reason':'full_model_integration_or_source_integrity_not_proven'})
  return {'offline_nonregression_passed':not failures,'failures':failures,
    'deploy_authorized_by_this_audit':False,'phone_used':False,
    'note':'Existing inspected cohorts only; no new blind-test claim. Live runtime/provenance/safety checks remain separate.'}


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument('--result',type=Path,required=True)
  p.add_argument('--integration',type=Path,required=True)
  p.add_argument('--output',type=Path,required=True)
  args=p.parse_args()
  result=assess(json.loads(args.result.read_text())['arms']['author_plus_bbd'],json.loads(args.integration.read_text()))
  result['input_sha256']={str(f):hashlib.sha256(f.read_bytes()).hexdigest()for f in (args.result,args.integration)}
  with args.output.open('x')as target:json.dump(result,target,indent=2)
  print(json.dumps(result),flush=True)


if __name__=='__main__':main()
