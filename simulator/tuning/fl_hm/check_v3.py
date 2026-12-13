"""fl_hm (NEW): check that the shadow run var_flshadow reproduced replay v3 (out/replay1) exactly."""
import csv, gzip, json, sys
R = sys.argv[1] if len(sys.argv) > 1 else 'out/replay1/'
A, Bd = R, R + (sys.argv[2] if len(sys.argv) > 2 else 'var_flshadow') + '/'
out = {}
ta, tb = open(A + 'timeline.csv').read(), open(Bd + 'timeline.csv').read()
out['timeline_identical'] = ta == tb
out['timeline_rows'] = ta.count('\n') - 1
da = [r[:7] for r in csv.reader(open(A + 'damage_events.csv'))]
db = [r[:7] for r in csv.reader(open(Bd + 'damage_events.csv'))]
out['damage_rows'] = [len(da) - 1, len(db) - 1]
out['damage_tick_tower_hp_identical'] = da == db
ra, rb = json.load(open(A + 'replay_result.json')), json.load(open(Bd + 'replay_result.json'))
key = lambda p: (p['side'], p['rec_t'], p['card'], p['t'], p['at'], p['outcome'], p.get('col'), p.get('row'))
pa, pb = sorted(map(key, ra['plays'])), sorted(map(key, rb['plays']))
out['plays'] = [len(pa), len(pb)]
out['plays_identical'] = pa == pb
out['abilities_identical'] = [(a['rec_t'], a['at'], a['outcome']) for a in ra['abilities']] == [(a['rec_t'], a['at'], a['outcome']) for a in rb['abilities']]
for k in ('end_tick', 'crowns', 'winner'):
    out[k] = [ra[k], rb[k]]
fr = json.load(gzip.open(A + 'states.json.gz', 'rt'))['frames']
ul = json.load(gzip.open(Bd + 'flsh_unit_log.json.gz', 'rt'))['ticks']
n = same = 0
first_diff = None
for f in fr:
    t = f['tick']
    if str(t) not in ul:
        continue
    a = sorted((e[0], e[1], e[2], e[4], e[5], e[6]) for e in f['entities'])
    b = sorted((e[0], e[1], e[2], e[4], e[5], e[6]) for e in ul[str(t)])
    n += 1
    if a == b:
        same += 1
    elif first_diff is None:
        first_diff = t
out['entity_frames_compared'] = n
out['entity_frames_identical'] = same
out['first_entity_diff_tick'] = first_diff
print(json.dumps(out))
