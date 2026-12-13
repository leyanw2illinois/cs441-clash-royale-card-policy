import json
T = '/home/leyanw2/katacr-reproduction/sim/crforge-cache/tables/16.635.8/'
c = json.load(open(T + 'buildings.json'))['rows']['Cannon']['columns']
print('Cannon', {k: v for k, v in c.items() if ('life' in k.lower() or 'decay' in k.lower() or 'time' in k.lower()) and v not in (None, '', 0, False)})
q = json.load(open(T + 'characters.json'))['rows']['ArcherQueen']['columns']
print('AQ', {k: q.get(k) for k in ('Range', 'SightRange', 'HitSpeed', 'LoadTime', 'Hitpoints', 'CollisionRadius')})
