import json, glob
T = '/home/leyanw2/katacr-reproduction/sim/crforge-cache/tables/16.635.8/'
for fn in ('buildings.json', 'characters.json'):
    R = json.load(open(T + fn))['rows']
    for n in ('Cannon', 'Ram'):
        if n in R:
            c = R[n]['columns']
            print(fn, n, {k: c.get(k) for k in ('HitSpeed', 'LoadTime', 'Range', 'DeployTime', 'CollisionRadius', 'Hitpoints', 'Damage', 'Projectile', 'TargetOnlyBuildings', 'SightRange', 'LoadFirstHit', 'LoadAfterRetarget') if c.get(k) is not None})
