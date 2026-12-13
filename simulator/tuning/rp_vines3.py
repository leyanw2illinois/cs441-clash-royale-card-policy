import json
T = '/home/leyanw2/katacr-reproduction/sim/crforge-cache/tables/16.635.8/'
s = open(T + 'actions.json').read()
for k in ('"Vines_Apply_Snare_Medium": {', '"Vines_Apply_Snare_XLarge": {'):
    i = s.find(k); print(s[i: i + 900].replace('\n', ' '))
