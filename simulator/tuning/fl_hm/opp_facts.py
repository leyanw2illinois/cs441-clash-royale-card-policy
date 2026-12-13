"""fl_hm (NEW): what adapter v1 showed the FL shadow of the opponent's cards (from the shadow summary and unit log)."""
import gzip, json, pickle, os, sys
sys.path.insert(1, '.')
RUN = '../out/replay1/' + os.environ.get('FLSH_RUN', 'var_flshadow_m2') + '/'
import flsh_lib
from fl_seat import SUPPORT
d = pickle.load(open(RUN + 'flsh_fl_general.pkl', 'rb'))['summary']
out = {'catalogue': {n: SUPPORT.get(n, {}).get('card_id') for n in ['Tesla', 'Ghost', 'Vines', 'GiantBuffer', 'ArcherQueen', 'RamRider', 'Assassin', 'Zap']},
       'form_availability': {n: SUPPORT.get(n, {}).get('form_availability') for n in ['Tesla', 'Ghost', 'Vines', 'GiantBuffer', 'ArcherQueen', 'RamRider', 'Assassin', 'Zap']},
       'episode_tags': d['episode'].get('tags'), 'episode_deck1': d['episode'].get('deck1'),
       'opp_seen': d['opp_seen'], 'opp_action_executed_card_ids': d['opp_action_executed_card_ids'],
       'adapter_stats': d['adapter_stats']}
ul = json.load(gzip.open(RUN + 'flsh_unit_log.json.gz', 'rt'))['ticks']
q = {}
for t in range(3230, 3360, 5):
    us = [u for u in ul.get(str(t), []) if u[2] == 1 and 'ArcherQueen' in u[1]]
    q[t] = [(u[1], u[4], u[5], u[6]) for u in us]
out['archer_queen_in_seat0_obs_3230_3355'] = q
us2 = {}
for t, us in ul.items():
    for u in us:
        if u[2] == 1:
            us2.setdefault(u[1], [int(t), int(t)])
            us2[u[1]][1] = int(t)
out['opp_rows_in_seat0_obs_first_last_tick'] = us2
json.dump(out, open('opp_facts.json', 'w'), indent=1, default=str)
print('OPP_DONE')
