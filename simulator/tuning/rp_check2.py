import json, gzip
S = json.load(gzip.open('out/replay1/states.json.gz', 'rt'))
def tw(f, side, x):
    for e in f['entities']:
        if e[3] == 'tower' and e[2] == side and e[4] == x:
            return e[6]
    return 0
prev = None
for f in S['frames']:
    a = tw(f, 0, 3500)
    if a != prev:
        print('team_left', f['tick'], a)
        prev = a
    if f['tick'] > 900: break
prev = None
for f in S['frames']:
    a = tw(f, 1, 3500)
    if a != prev and (a == 0 or prev == 3052):
        print('opp_x3.5', f['tick'], a)
    prev = a
print('nframes', len(S['frames']), 'max ents', max(len(f['entities']) for f in S['frames']), 'overflow', max(f['overflow'] for f in S['frames']))
print('elixir t0', S['frames'][0]['elixir'])
