src = open('rp_replay.py').read()
def rep(a, b):
    global src
    assert src.count(a) == 1, a
    src = src.replace(a, b)
rep("plays[side].append(dict(side=side, t=int(e['t_tick']),", "plays[side].append(dict(side=side, rx=int(e['x']), ry=int(e['y']), t=int(e['t_tick']),")
rep("voc = list(v.vocabulary)\n", '''voc = list(v.vocabulary)
from jpype import JClass
REC = JClass('org.crforge.core.battle.data.BattleRecords')(v._tables)
PS = JClass('org.crforge.core.battle.deploy.PlacementSearch')
UF = v.unit_facts()
def fp_of(f):
    try:
        return int(PS.footprint(REC.unit(voc[f.unit])))
    except Exception as ex:
        return None
allb = {}
for cid, f in UF.items():
    if f.building:
        allb[voc[cid] if cid < len(voc) else cid] = (voc[f.unit], fp_of(f))
P('ALL building cards (card: unit, footprint):', sorted(allb.items(), key=lambda kv: str(kv[0])))
P('EVEN-footprint building cards:', sorted(str(k) for k, (u, fp) in allb.items() if fp is not None and fp % 2 == 0))
def bld(kebab):
    f = UF.get(v.card_id(cn.KEBAB2CF[kebab]))
    if f is None or not f.building:
        return None
    return fp_of(f)
FP = {c: bld(c) for sd in (0, 1) for c in bases[sd]}
P('deck building footprints', FP)
for sd in (0, 1):
    for p in plays[sd]:
        rx, ry = p['rx'], p['ry']
        p['expect'] = [rx, 32000 - ry]
        whole = abs(rx - round(rx / 1000) * 1000) <= 2 and abs(ry - round(ry / 1000) * 1000) <= 2
        p['whole'] = whole
        if whole and FP.get(p['card']) is not None and FP[p['card']] % 2 == 0:
            X, Y = int(round(rx / 1000)), int(round((32000 - ry) / 1000))
            old = (p['col'], p['row'])
            p['col'], p['row'] = (X - 1, Y) if sd == 0 else (18 - X, 31 - Y)
            p['fixed'] = True
            P('FIXED even building', sd, p['card'], p['t'], 'rec', (rx, ry), 'old tile', old, 'new tile', (p['col'], p['row']))
        elif whole:
            P('whole-coordinate play NOT an even building (unchanged)', sd, p['card'], p['t'], (rx, ry))
''')
rep("frames = []\n", "frames = []\nseen_ids = set()\nspawns = []\n")
rep("        frames.append({'tick': t,", "        for u in units:\n            if u[0] not in seen_ids:\n                seen_ids.add(u[0]); spawns.append([t] + u)\n        frames.append({'tick': t,")
rep("json.dump({'plays': res,", '''bpos = []
for p in res:
    if p['outcome'] in ('on_time', 'late') and FP.get(p['card']) is not None:
        cand = [sp for sp in spawns if sp[3] == p['side'] and p['at'] <= sp[0] <= p['at'] + 40 and sp[4] == 'character']
        cand.sort(key=lambda sp: (sp[5] - p['expect'][0]) ** 2 + (sp[6] - p['expect'][1]) ** 2)
        if cand:
            sp = cand[0]
            bpos.append([p['side'], p['card'], p['t'] / 20, p['expect'], [sp[5], sp[6]], sp[2]])
            P('BUILDING', p['side'], p['card'], p['t'] / 20, 'expected', p['expect'], 'sim', [sp[5], sp[6]], sp[2])
json.dump({'building_positions': bpos, 'plays': res,''')
open('rp_replay2.py', 'w').write(src)
print('patched ok')
