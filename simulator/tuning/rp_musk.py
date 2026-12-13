import json
T = '/home/leyanw2/katacr-reproduction/sim/crforge-cache/tables/16.635.8/'
R = json.load(open(T + 'characters.json'))['rows']
for n in ('Musketeer', 'Assassin', 'IceGolemite', 'Ram'):
    c = R[n]['columns']
    print(n, {k: c.get(k) for k in ('HitSpeed', 'LoadTime', 'Range', 'SightRange', 'CollisionRadius', 'Hitpoints', 'Damage', 'Projectile', 'TargetOnlyBuildings', 'DashImmuneToDamageTime') if c.get(k) not in (None, '', False)})
