import json
T = '/home/leyanw2/katacr-reproduction/sim/crforge-cache/tables/16.635.8/'
for fn, names in (('projectiles.json', ('FireballSpell', 'LogProjectileRolling')), ('characters.json', ('GiantBuffer',))):
    R = json.load(open(T + fn))['rows']
    for n in names:
        c = R[n]['columns']
        keep = {k: v for k, v in c.items() if any(s in k.lower() for s in ('damage', 'radius', 'hitpoint', 'range', 'hitspeed', 'loadtime', 'push', 'crown', 'speed'))}
        print(fn, n, json.dumps(keep)[:420])
