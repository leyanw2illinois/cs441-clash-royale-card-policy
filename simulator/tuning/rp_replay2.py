"""rp_replay.py (2026-12-10): replay one recorded human battle open-loop in crforge, both seats scripted."""
import sys, json, gzip, csv, time
sys.path.insert(0, '.')
import numpy as np
import bs_harness as BH
import cardnames as cn
import gh_core as gc
import gh_deal as gd
from crforge_env import LadderConfig, VectorBattle

OUT = 'out/replay1/'
SEED = 466500
SLACK = 40
SMOKE = '--smoke' in sys.argv
B = json.load(open(OUT + 'battle_20261210_00YYYJLGPQRC.json'))[0]
log = open(OUT + 'run_log.txt', 'w')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); log.write(s + '\n'); log.flush()

# ---- plays: RoyaleAPI frame, team at high y (checked), same as data.side_view for the team side (no flip)
ev = sorted(B['events'], key=lambda e: e['t_tick'])
team_y = [e['y'] for e in ev if e['side'] == 'team' and not e['is_ability'] and e['x'] is not None]
P('team median y', float(np.median(team_y)), '(>=16000 -> team at high y, no flip)')
plays = {0: [], 1: []}
abilities = []
for e in ev:
    side = 0 if e['side'] == 'team' else 1
    if e['is_ability'] or e['x'] is None:
        abilities.append((side, e['t_tick'], e['card'])); continue
    x, y = int(e['x']) // 1000, int(e['y']) // 1000
    col, row = (x, 31 - y) if side == 0 else (17 - x, y)
    plays[side].append(dict(side=side, rx=int(e['x']), ry=int(e['y']), t=int(e['t_tick']), card=gc.split_card(e['card'])[0], raw=e['card'], x=x, y=y, col=col, row=row))
P('positioned plays', len(plays[0]), len(plays[1]), 'abilities dropped', abilities)

decks = {0: [c for c in B['team_deck'] if gc.base(c) not in gc.TOWER_CARDS],
         1: [c for c in B['opponent_deck'] if gc.base(c) not in gc.TOWER_CARDS]}
bases = {s: [gc.split_card(c)[0] for c in decks[s]] for s in (0, 1)}
flags = {s: {gc.split_card(c)[0]: gc.split_card(c)[1] for c in decks[s]} for s in (0, 1)}
order = {s: gc.reconstruct_order(bases[s], [p['card'] for p in plays[s]]) for s in (0, 1)}
P('decks', decks, 'flags', flags)
P('reconstructed deal orders', order)

cfg = LadderConfig(decision_ticks=1, level=11, tower_level=11, max_ticks=8000, mask_version=1, arena='Arena_T')
v = VectorBattle(1, 1, install=str(BH.INSTALL), tables=str(BH.TABLES), config=cfg)
v.set_autoreset(False)
s = v.schema
voc = list(v.vocabulary)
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
KIND = {c: k for k, c in s.kinds.items()}
oracle = gd.DealOracle(v._tables)
fcode = lambda f: s.slot_evolution if f == 1 else (s.slot_hero if f == 2 else 0)
setup = {}
for side in (0, 1):
    want = order[side] or bases[side]
    r = oracle.arrange(SEED, side, [cn.KEBAB2CF[c] for c in want], [fcode(flags[side][c]) for c in want])
    if r is None:
        P('side', side, 'deal arrange FAILED -> crforge own shuffle')
        setup[side] = ([cn.KEBAB2CF[c] for c in bases[side]], [fcode(flags[side][c]) for c in bases[side]])
    else:
        setup[side] = (list(r[0]), list(r[1]))
    P('side', side, 'deck passed', setup[side])
v.reset([SEED], [setup[0][0]], [setup[1][0]], slots1=[setup[1][1]], slots0=[setup[0][1]])

hx = lambda k: np.ravel(s.header[k]).astype(int)
HAND, HPEND = hx('hand_card'), hx('hand_pending')
hv = lambda o, k: int(o[hx(k)[0]])
I = {k: int(np.ravel(s.info[k])[0]) for k in s.info.keys()}
for side in (0, 1):
    o = v.observations[0, side]
    P('side', side, 'dealt hand', [voc[int(c)] for c in o[HAND]], 'elixir', hv(o, 'elixir') / 10000)

queue = {0: list(plays[0]), 1: list(plays[1])}
res = []          # per play outcome
refusals = []     # every refusal (tick, side, card, reason)
last_reason = {}
frames = []
seen_ids = set()
spawns = []
tl_rows = []
t0 = time.time()
end_tick = None
max_tick = 1200 if SMOKE else 8000

def towers_of(o0):
    c = s.columns(o0); n = hv(o0, 'entity_count')
    tw = {}
    for j in range(n):
        if int(c['kind'][j]) == s.kinds['tower']:
            tw[(int(c['side'][j]), int(c['x'][j]))] = (int(c['hp'][j]), int(c['max_hp'][j]), voc[int(c['row'][j])])
    return tw

def tower_hps(o0):
    tw = towers_of(o0)
    g = lambda sd, x: tw.get((sd, x), (0,))[0]
    return [g(0, 3500), g(0, 14500), g(0, 9000), g(1, 3500), g(1, 14500), g(1, 9000)]

while True:
    o0 = v.observations[0, 0]; o1 = v.observations[0, 1]
    t = hv(o0, 'tick')
    inf = v.infos[0]
    if t % 2 == 0:
        c = s.columns(o0); n = hv(o0, 'entity_count')
        units = [[int(c['id'][j]), voc[int(c['row'][j])], int(c['side'][j]), KIND.get(int(c['kind'][j]), '?'),
                  int(c['x'][j]), int(c['y'][j]), int(c['hp'][j]), int(c['max_hp'][j])] for j in range(n)]
        for u in units:
            if u[0] not in seen_ids:
                seen_ids.add(u[0]); spawns.append([t] + u)
        frames.append({'tick': t, 't': t / 20.0, 'elixir': [hv(o0, 'elixir') / 10000, hv(o1, 'elixir') / 10000],
                       'crowns': [int(inf[I['crowns_0']]), int(inf[I['crowns_1']])], 'overflow': hv(o0, 'entity_overflow'),
                       'entities': units})
    if t % 20 == 0:
        c = s.columns(o0); n = hv(o0, 'entity_count')
        uc = [0, 0]
        for j in range(n):
            if int(c['kind'][j]) == s.kinds['character']:
                uc[int(c['side'][j])] += 1
        tl_rows.append([t // 20] + tower_hps(o0) + [hv(o0, 'elixir') / 10000, hv(o1, 'elixir') / 10000,
                       int(inf[I['crowns_0']]), int(inf[I['crowns_1']]), uc[0], uc[1]])
    done = int(inf[I['winner']]) != -1 or hv(o0, 'result') != s.results['running']
    if done or t >= max_tick:
        end_tick = t; break
    actions = np.full((1, 2), s.wait, np.int32)
    sub = [None, None]
    for side in (0, 1):
        o = v.observations[0, side]
        q = queue[side]
        while q and t > q[0]['t'] + SLACK:
            p = q.pop(0)
            res.append(dict(p, outcome='dropped', at=None, reason=last_reason.get(id(p), '?')))
        if q and t >= q[0]['t']:
            p = q[0]
            hand = [voc[int(cc)] if cc >= 0 and not o[HPEND[k]] else None for k, cc in enumerate(o[HAND])]
            cf = cn.KEBAB2CF[p['card']]
            if cf not in hand:
                why = 'NOT_IN_HAND(precheck)' if cf not in [voc[int(cc)] for cc in o[HAND] if cc >= 0] else 'CARD_PENDING(precheck)'
                refusals.append((t, side, p['card'], why)); last_reason[id(p)] = why
            else:
                actions[0, side] = s.play(hand.index(cf), p['col'], p['row']); sub[side] = p
    ill = v.infos[0, [I['illegal_0'], I['illegal_1']]].copy()
    v.step(actions)
    for side in (0, 1):
        p = sub[side]
        if p is None:
            continue
        if v.infos[0, I['illegal_' + str(side)]] > ill[side]:
            why = s.refusals.get(hv(v.observations[0, side], 'last_refusal'), '?')
            refusals.append((t, side, p['card'], why)); last_reason[id(p)] = why
        else:
            queue[side].pop(0)
            res.append(dict(p, outcome='on_time' if t == p['t'] else 'late', at=t, reason=None))

for side in (0, 1):
    for p in queue[side]:
        res.append(dict(p, outcome='dropped' if end_tick > p['t'] + SLACK else 'not_reached', at=None, reason=last_reason.get(id(p), 'game over')))
P('END tick', end_tick, 's', end_tick / 20, 'winner', int(v.infos[0, I['winner']]), 'crowns', int(v.infos[0, I['crowns_0']]), int(v.infos[0, I['crowns_1']]),
  'not_modelled', int(v.infos[0, I['not_modelled']]), 'fault', int(v.infos[0, I['fault']]), 'wall', round(time.time() - t0, 1))
o0 = v.observations[0, 0]
P('final towers', towers_of(o0))
with open(OUT + 'timeline.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['t_s', 'team_left_x3.5', 'team_right_x14.5', 'team_king', 'opp_x3.5', 'opp_x14.5', 'opp_king',
                'elixir_team', 'elixir_opp', 'crowns_team', 'crowns_opp', 'units_team', 'units_opp'])
    w.writerows(tl_rows)
bpos = []
for p in res:
    if p['outcome'] in ('on_time', 'late') and FP.get(p['card']) is not None:
        cand = [sp for sp in spawns if sp[3] == p['side'] and p['at'] <= sp[0] <= p['at'] + 40 and sp[4] == 'character']
        cand.sort(key=lambda sp: (sp[5] - p['expect'][0]) ** 2 + (sp[6] - p['expect'][1]) ** 2)
        if cand:
            sp = cand[0]
            bpos.append([p['side'], p['card'], p['t'] / 20, p['expect'], [sp[5], sp[6]], sp[2]])
            P('BUILDING', p['side'], p['card'], p['t'] / 20, 'expected', p['expect'], 'sim', [sp[5], sp[6]], sp[2])
json.dump({'building_positions': bpos, 'plays': res, 'refusals': refusals, 'abilities_dropped': abilities, 'end_tick': end_tick,
           'crowns': [int(v.infos[0, I['crowns_0']]), int(v.infos[0, I['crowns_1']])],
           'winner': int(v.infos[0, I['winner']]), 'not_modelled': int(v.infos[0, I['not_modelled']]),
           'decks_passed': setup, 'orders': order}, open(OUT + 'replay_result.json', 'w'), indent=1, default=str)
meta = {'battle': B['battle_tag'], 'seed': SEED, 'crforge': 'a8faf6fe', 'level': 11, 'tower_level': 11,
        'frame': 'seat-0 (team = the user) frame: origin at the bottom-left corner seen from the team side; x 0..18000 to the right, y 0..32000 from the team king (y=3000) to the opponent king (y=29000); 1000 units = 1 tile; side 0 = team (bottom), side 1 = opponent (top)',
        'entity_row': ['id', 'name', 'side', 'kind', 'x', 'y', 'hp', 'max_hp'], 'every_ticks': 2, 'tick_hz': 20}
with gzip.open(OUT + 'states.json.gz', 'wt') as f:
    json.dump({'meta': meta, 'frames': frames}, f, separators=(',', ':'))
try:
    open(OUT + 'replay_crforge.json', 'w').write(v.replay_json(0))
    P('replay_json written')
except Exception as e:
    P('replay_json failed', str(e)[:200])
P('RP_DONE')
