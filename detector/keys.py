import json
R='results/'
for fn in ('play_eval','play_eval_q2a','play_eval_q2b'):
  d=json.load(open(R+fn+'.json'))
  for k,v in d['result'].items():
    print(fn,k,[x for x in v.keys()])
    break
  break
