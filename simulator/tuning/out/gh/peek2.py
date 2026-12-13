import json, glob, pyarrow.parquet as pq
f = sorted(glob.glob('/home/leyanw2/katacr-reproduction/data/hf_firstlight/replays/*.parquet'))[0]
t = pq.read_table(f, columns=['replay_tag','payload_json']).slice(0,1).to_pydict()
p = json.loads(t['payload_json'][0])
ev = p['events']
print(json.dumps(ev[0]))
ab = [e for e in ev if e['kind'] != 'play_card']
print('ABILITY', json.dumps(ab[0]) if ab else None)
print('LAST', ev[-1]['replay_tick_20hz'], ev[-1].get('time_seconds'), p['replay']['duration'])
