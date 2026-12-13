import pickle, sys, json
from collections import Counter
sys.path.insert(0, 'fl_hm'); import flsh_lib
from fl_seat import CARD_ID
d = pickle.load(open('out/replay1/var_flshadow/flsh_fl_general.pkl', 'rb'))
print({n: CARD_ID.get(n) for n in ['Cannon', 'IceSpirits', 'Log', 'Skeletons', 'HogRider', 'Fireball', 'IceGolemite', 'Musketeer']})
c = Counter()
for r in d['rows']:
    for k in range(4):
        c[(r['hand'][k], r['cand'][k] is not None, r['pend'][k])] += 1
print(c)
print(json.dumps(d['summary']['adapter_stats'])[:600])
print(json.dumps(d['summary']['perspective'])[:400])
print(json.dumps(d['summary']['opp_seen'])[:2500])
print(d['summary']['opp_action_executed_card_ids'])
