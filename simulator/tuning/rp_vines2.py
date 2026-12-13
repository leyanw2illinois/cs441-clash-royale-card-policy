import json
T = '/home/leyanw2/katacr-reproduction/sim/crforge-cache/tables/16.635.8/'
for fn, keys in (('actions.json', ('"Vines_Action_Group"',)), ('game_object_filters.json', ('enemy_troops_for_vines',)), ('spells_other.json', ('"Vines"',))):
    s = open(T + fn).read()
    for k in keys:
        i = s.find(k)
        while i >= 0:
            print('==', fn, k, i); print(s[i: i + 2500]); print()
            i = s.find(k, i + 1)
            if i > 0 and fn == 'spells_other.json': break
