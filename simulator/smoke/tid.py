import json,os
T=os.path.expanduser('~/katacr-reproduction/sim/crforge-cache/tables/16.635.8')
d=json.load(open(f'{T}/spells_characters.json'))['rows']
print(' '.join(f"{n}:{r['columns'].get('ManaCost')}" for n,r in d.items() if r['columns'].get('Rarity')=='Legendary'))
