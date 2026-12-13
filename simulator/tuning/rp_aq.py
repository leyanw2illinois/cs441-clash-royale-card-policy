import json, glob, os
T = '/home/leyanw2/katacr-reproduction/sim/crforge-cache/tables/16.635.8/'
for fn in sorted(glob.glob(T + '*.json')):
    try: R = json.load(open(fn)).get('rows', {})
    except Exception: continue
    if not isinstance(R, dict): continue
    for n, row in R.items():
        c = row.get('columns') or row.get('fields') or {}
        s = json.dumps(c)
        if n.startswith('ArcherQueen') or 'ArcherQueenRapid' in s or 'ArcherQueen_Ability' in s:
            keep = {k: v for k, v in c.items() if v not in (None, '', 0, False, [], {}) and not any(x in k for x in ('Effect', 'Sound', 'SWF', 'File', 'Export', 'TID', 'Icon', 'Asset', 'Skin', 'Image'))}
            print('##', os.path.basename(fn), n, json.dumps(keep)[:700])
