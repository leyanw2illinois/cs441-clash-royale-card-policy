import json, gzip
S = json.load(gzip.open('out/replay1/states.json.gz')); fr = S['frames']
prev = None
for f in fr:
    hp = [u[6] for u in f['entities'] if u[3] == 'tower' and u[2] == 1 and u[4] == 3500]
    v = hp[0] if hp else 'dead'
    if f['tick'] >= 4200 and v != prev:
        print(f['tick'], f['tick'] / 20, v, f['crowns'])
    prev = v
R = json.load(open('out/replay1/replay_result.json'))
print('last plays', [(p['side'], p['card'], p['t'] / 20) for p in R['plays']][-4:])
