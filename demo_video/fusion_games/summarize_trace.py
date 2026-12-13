"""Print a trace's plays, mode segments, tower events and counters (to pick moments to look at)."""
import gzip, json, sys, collections
D = json.load(gzip.open(sys.argv[1], 'rt'))
print('check', D['check'])
print('counts', collections.Counter((p['seat'], p['who'], p['mode']) for p in D['plays']),
      'events', collections.Counter(e['type'] for e in D['events']))
print('fl ok false', sum(1 for r in D['fl'] if not r['ok']), 'of', len(D['fl']), 'exec', sum(1 for r in D['fl'] if r['exec']))
seg = []; cur = None
for f in D['frames']:
    if f['mode'] != cur: seg.append((f['t'], f['mode'])); cur = f['mode']
print('segments', seg)
prev = None
for f in D['frames']:
    tw = f['tw']
    if prev is not None:
        for j in range(6):
            if prev[j] > 0 and tw[j] <= 0: print('TOWER DOWN', f['t'], j)
            if prev[j] - tw[j] >= 300: print('tower hit', f['t'], j, prev[j], '->', tw[j])
    prev = tw
for p in D['plays']:
    print('%7.2f %s %-6s %-4s %-11s (%2d,%2d)' % (p['t'], p['seat'], p['who'], p['mode'], p['card'], p['x'], p['y']))
print([e for e in D['events'] if e['type'] == 'dropped'])
print('final tw', D['frames'][-1]['tw'], D['result']['crowns_for'], D['result']['crowns_against'], D['result']['t_end'])
