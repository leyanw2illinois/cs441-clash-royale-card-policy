import json
R='results/'
rows={}
for fn in ('play_eval','play_eval_q2a','play_eval_q2b'):
  d=json.load(open(R+fn+'.json'))
  for k,v in d['result'].items(): rows[k]=v['per_card']
names=list(rows)
cards=sorted(set().union(*[set(r) for r in rows.values()]))
for c in cards:
  vals=[rows[n].get(c,{}) for n in names]
  print(c, vals[0].get('plays'), ' '.join('%s/%s'%(v.get('hit'),v.get('hit_enemy')) for v in vals))
