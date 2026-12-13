import json, glob, pyarrow.parquet as pq
f = sorted(glob.glob('/home/leyanw2/katacr-reproduction/data/hf_firstlight/replays/*.parquet'))[0]
t = pq.read_table(f, columns=['replay_tag','payload_json']).slice(0,3).to_pydict()
for tag, pj in zip(t['replay_tag'], t['payload_json']):
    p = json.loads(pj)
    print('TAG', tag)
    for k in ('replay','source','validation'):
        print(' ', k, json.dumps(p[k])[:700])
    ev = p['events']
    print('  last_ev_tick', ev[-1].get('replay_tick_20hz'), 'time', ev[-1].get('time_seconds'), 'kinds', sorted(set(e['kind'] for e in ev)))
    pl = p['battle']['team']['players'][0]
    print('  player', {k: pl[k] for k in pl if k != 'deck'})
