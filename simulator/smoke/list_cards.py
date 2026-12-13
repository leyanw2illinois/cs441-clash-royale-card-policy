import json,sys,os
T=os.path.expanduser('~/katacr-reproduction/sim/crforge-cache/tables/16.635.8')
for f in ['spells_characters','spells_buildings','spells_other','spells_evolved','spells_hero_form']:
    d=json.load(open(f'{T}/{f}.json'))
    rows = d if isinstance(d,list) else d.get('rows', d)
    if isinstance(rows,dict):
        print(f, 'dict keys', list(rows)[:5]); names=list(rows)
    else:
        names=[r.get('name') or r.get('Name') for r in rows]
    names=[n for n in names if n]
    print(f, len(names), ' '.join(names))
