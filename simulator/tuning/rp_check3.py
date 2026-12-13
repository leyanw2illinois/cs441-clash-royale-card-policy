import json, gzip, csv
O = 'out/replay1/'
S = json.load(gzip.open(O + 'states.json.gz'))
R = json.load(open(O + 'replay_result.json'))
fr = S['frames']
print('meta keys', list(S['meta'].keys())[:8], 'nframes', len(fr), 'last tick', fr[-1]['tick'])
print('frame keys', list(fr[0].keys()))
def towers(f):
    out = {}
    for u in f['entities']:
        if u[3] == 'tower':
            out[(u[2], u[4])] = u[6]
    return out
for sec in (74, 80, 90, 120, 150, 180, 184, 200, 214):
    t = sec * 20
    f = min(fr, key=lambda f: abs(f['tick'] - t))
    tw = towers(f)
    print(sec, f['tick'], 'oppL(3500)', tw.get((1, 3500), 'dead'), 'userL(3500)', tw.get((0, 3500), 'dead'), 'oppR', tw.get((1, 14500), 'dead'), 'userR', tw.get((0, 14500), 'dead'), 'kings', tw.get((0, 9000)), tw.get((1, 9000)))
f = fr[-1]; print('END', f['tick'], f['tick'] / 20, towers(f), 'crowns', f.get('crowns'))
print('end_tick', R.get('end_tick'), 'winner', R.get('winner'), 'crowns', R.get('crowns'))
from collections import Counter
print(Counter((p['side'], p['outcome']) for p in R['plays']))
# hog 68s
hog = [u for u in fr[0]['entities']][:0]
ids = None
for f in fr:
    if 1367 <= f['tick'] <= 1700:
        hs = [u for u in f['entities'] if u[1] == 'HogRider' and u[2] == 0]
        ts = [u for u in f['entities'] if u[1].startswith('Tesla') and u[2] == 1]
        if f['tick'] % 20 == 0 or (1430 <= f['tick'] <= 1470 and f['tick'] % 6 == 0):
            print(f['tick'], 'hog', [(u[0], u[4], u[5], u[6]) for u in hs], 'tesla', [(u[0], u[4], u[5], u[6]) for u in ts])
