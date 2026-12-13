import json
T = '/home/leyanw2/katacr-reproduction/sim/crforge-cache/tables/16.635.8/'
c = json.load(open(T + 'characters.json'))['rows']['Assassin']['columns']
print({k: v for k, v in c.items() if any(s in k.lower() for s in ('dash', 'immune', 'hitspeed', 'loadtime', 'range', 'hitpoints', 'damage')) and v not in (None, '', 0, False)})
