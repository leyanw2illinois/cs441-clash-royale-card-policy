import json, glob, os
T = '/home/leyanw2/katacr-reproduction/sim/crforge-cache/tables/16.635.8/'
for fn in sorted(glob.glob(T + '*.json')):
    try:
        R = json.load(open(fn)).get('rows', {})
    except Exception:
        continue
    for n, r in R.items():
        if 'Vines' in n:
            c = {k: v for k, v in r.get('columns', {}).items() if v not in (None, '', False, 0) and not any(s in k for s in ('Effect', 'Export', 'File', 'Sound', 'Icon', 'Prefab', 'TID', 'Scale', 'Shadow', 'Prestige'))}
            print(os.path.basename(fn), n, json.dumps(c))
