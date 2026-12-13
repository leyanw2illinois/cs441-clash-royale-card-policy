import json
R='results/'
def L(n): return json.load(open(R+n+'.json'))
SP=['arrows','freeze','giant-snowball','lightning','zap','fireball','the-log','poison','rocket','tornado','earthquake','rage','barbarian-barrel','goblin-barrel','graveyard','royal-delivery','clone','bar','bar-level','dagger-duchess-tower-bar','furnace','tombstone','miner','mini-pekka','ice-wizard','giant-skeleton']
for d in (1,2):
  for s in ('authorval','realtest'):
    b,f,n=L(f'base_d{d}_{s}'),L(f'ft_real_d{d}_{s}'),L(f'ft_nospell_d{d}_{s}')
    print(f'== d{d} {s} overall map50/map base %.3f/%.3f ft %.3f/%.3f nospell %.3f/%.3f'%(b['map50'],b['map'],f['map50'],f['map'],n['map50'],n['map']))
    for c in SP:
      if c in b['per_class'] and c in n['per_class']:
        g=lambda x:x['per_class'].get(c,{}).get('map50',float('nan'))
        print('  %-26s %.3f %.3f %.3f'%(c,g(b),g(f),g(n)))
    dl=sorted(((n['per_class'][c]['map50']-b['per_class'][c]['map50'],c) for c in n['per_class'] if c in b['per_class']))
    print('  worst vs base:',[(c,round(x,2)) for x,c in dl[:6]])
for fn in ('play_eval','play_eval_q2a','play_eval_q2b'):
  for k,v in L(fn)['result'].items():
    print(fn,k,v['hit'],v['hit_enemy'],round(v['fp_per_frame'],3),v['fp_top'][:4])
