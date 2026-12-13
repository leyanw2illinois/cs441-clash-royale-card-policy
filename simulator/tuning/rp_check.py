import json, gzip
from collections import Counter
d = json.load(open('out/replay1/replay_result.json'))
print('outcomes', Counter((p['side'], p['outcome']) for p in d['plays']))
print('refusal reasons', Counter((r[1], r[3]) for r in d['refusals']))
for p in d['plays']:
    if p['outcome'] != 'on_time':
        print('NOT_ON_TIME', p['side'], p['card'], p['t'], p['outcome'], p['at'], p['reason'])
S = json.load(gzip.open('out/replay1/states.json.gz', 'rt'))
fr = {f['tick']: f for f in S['frames']}
for tk in (200, 214, 290, 340):
    f = fr[tk]
    print(tk, [e for e in f['entities'] if e[3] != 'tower'][:6])
