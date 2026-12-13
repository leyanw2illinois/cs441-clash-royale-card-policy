"""dg_ micro-test: one hero ability fired once vs not fired, same battle state (crforge fork, seat -1 = same random draws).
usage: dg_abtest.py DECK_IDX N SEED0 MODE [--smoke]
MODE engaged: fork when an enemy troop is within 4 tiles of the hero (ability ready); t59: fork 5.9 s after the hero play;
     ready: fork as soon as the ability mask opens.
Seat 0 = hero deck (plays only the hero at own left lane, col 3 row 10); seat 1 = Hog 2.6 deck, scripted: every troop /
building it can afford at its bridge in the same lane (seat-1 col 14, row 13).  After the fork seat 0 does nothing else.
Writes out/dg/abtest/<deck>_<mode>.json (per fork pair: metrics at ages 0..20 s for tap and wait)."""
import sys, json, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
SIM = Path.home() / 'katacr-reproduction' / 'sim'
INSTALL = SIM / 'crforge' / 'env' / 'build' / 'install' / 'env'
TABLES = SIM / 'crforge-cache' / 'tables' / '16.635.8'
import site, os
site.addsitedir(str(SIM / 'venv' / 'lib' / 'python3.11' / 'site-packages'))
os.environ.setdefault('JAVA_HOME', str(SIM / 'jdk21'))
from crforge_env import VectorBattle, LadderConfig

k, N, S0, MODE = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
SMOKE = '--smoke' in sys.argv
SPEND = '--spend' in sys.argv
assert 470000 <= S0 and S0 + 6 * N < 490000
DECKS = json.load(open(HERE / 'out' / 'bsd' / 'bsd_decks.json'))['decks']
deck0, flags0 = DECKS[k]['cf'], DECKS[k]['flags']
deck1, flags1 = DECKS[0]['cf'], [0] * 8
hero = deck0[flags0.index(2)] if 2 in flags0 else 'ArcherQueen'
cfg = LadderConfig(decision_ticks=2, max_ticks=300 * 20)
v = VectorBattle(N, 2, install=str(INSTALL), tables=str(TABLES), config=cfg)
v2 = VectorBattle(2 * N, 2, install=str(INSTALL), tables=str(TABLES), config=cfg)
s = v.schema
TYPES = v.card_types()
HID = v.card_id(hero)
TU = s.tile_units
CH = s.kinds.get('character'); BU = CH
def F(o, n):
    return s.field(o, n)
if SMOKE:
    print('kinds', s.kinds, 'tile', TU, 'scales', s.scales)
    print('header', [h for h in s.header_fields if h != 'reserved'])
    print('entity', [e for e in s.entity_fields if e != 'reserved'][:30])
seed_next = [S0 + N]
v.reset([S0 + i for i in range(N)], deck0, deck1, slots0=flags0, slots1=flags1)
v2.reset([S0 + i for i in range(2 * N)], deck0, deck1, slots0=flags0, slots1=flags1)
v.set_autoreset(True); v2.set_autoreset(True)
seeds = [S0 + i for i in range(N)]
for i in range(N):
    tries = 0
    while HID not in list(np.ravel(F(v.observations[i, 0], 'hand_card'))) and tries < 60:
        seeds[i] = seed_next[0]; seed_next[0] += 1; tries += 1
        v.reset_env(i, seeds[i])
ESC = s.elixir_scale if hasattr(s, 'elixir_scale') else s.scales.get('elixir_scale', 10000)

def ents(o):
    c = s.columns(o)
    return c

def seat1_action(o1, m1):
    hc = list(np.ravel(F(o1, 'hand_card')))
    for q in range(4):
        if TYPES.get(int(hc[q])) in ('troop', 'building'):
            a = s.play(q, 14, 13)
            if m1[a]:
                return a
    return 0

def seat0_spend(o0, m0):
    hc = list(np.ravel(F(o0, 'hand_card')))
    for q in range(4):
        if TYPES.get(int(hc[q])) in ('troop', 'building'):
            for (cc, rr) in ((3, 10), (4, 11)):
                a = s.play(q, cc, rr)
                if m0[a]:
                    return a
    return 0

def snapshot(vv, j, hero_uid):
    o0, o1 = vv.observations[j, 0], vv.observations[j, 1]
    c0, c1 = ents(o0), ents(o1)
    own_side = SIDE_OWN[0]
    # seat-1 own units = the enemy of the hero side; its own hp is always shown
    m1 = (c1['side'] == own_side) & np.isin(c1['kind'], [CH, BU])
    m0 = (c0['side'] == own_side) & np.isin(c0['kind'], [CH, BU])
    hh = c0['hp'][c0['id'] == hero_uid]
    return dict(el0=float(F(o0, 'elixir')) / ESC, el1=float(F(o1, 'elixir')) / ESC,
                own_towers=int(F(o0, 'own_left_hp') + F(o0, 'own_right_hp') + F(o0, 'own_king_hp')),
                enemy_towers=int(F(o0, 'enemy_left_hp') + F(o0, 'enemy_right_hp') + F(o0, 'enemy_king_hp')),
                enemy_units_hp=int(c1['hp'][m1].sum()), enemy_units=int(m1.sum()),
                own_units_hp=int(c0['hp'][m0].sum()), hero_hp=int(hh[0]) if len(hh) else 0,
                tick=int(F(o0, 'tick')))

SIDE_OWN = [None]
phase = ['pre'] * N; t_play = [None] * N; t_ready = [None] * N; slot_j = [None] * N; huid = [None] * N
forks = {}       # i -> dict
AGES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0]
t0 = time.time()
step = 0
while True:
    A = np.zeros((N, 2), np.int32); A2 = np.zeros((2 * N, 2), np.int32)
    tick = v.observations[:, 0, s.header['tick'][0]]
    for i in range(N):
        if phase[i] in ('done', 'skip', 'forked'):
            continue
        o0, o1 = v.observations[i, 0], v.observations[i, 1]
        m0, m1 = v.masks[i, 0], v.masks[i, 1]
        t = tick[i] / 20.0
        if v.dones[i] or t > 70:
            phase[i] = 'skip'; continue
        A[i, 1] = seat1_action(o1, m1)
        if phase[i] == 'pre':
            hc = list(np.ravel(F(o0, 'hand_card')))
            if HID in hc:
                q = hc.index(HID)
                for (cc, rr) in ((3, 10), (4, 11), (3, 11), (4, 9)):
                    a = s.play(q, cc, rr)
                    if m0[a]:
                        A[i, 0] = a; phase[i] = 'played'; t_play[i] = t; break
            continue
        ab = [j for j in range(s.ability_slots) if m0[s.first_ability + j]]
        if not ab:
            continue
        if t_ready[i] is None:
            t_ready[i] = t; slot_j[i] = ab[0]
            uid = np.ravel(F(o0, 'ability_unit'))
            huid[i] = int(uid[ab[0]]) if len(uid) > ab[0] else int(uid[0])
            if SIDE_OWN[0] is None:
                c0 = ents(o0); sm = c0['side'][c0['id'] == huid[i]]
                SIDE_OWN[0] = int(sm[0]) if len(sm) else 0
                if SMOKE: print('own side code', SIDE_OWN[0], 'hero uid', huid[i], 'ready after', round(t - t_play[i], 2))
        go = False
        if MODE == 'ready':
            go = True
        elif MODE == 't59':
            go = t >= t_play[i] + 5.9
        else:
            c0 = ents(o0)
            hx = c0['x'][c0['id'] == huid[i]]; hy = c0['y'][c0['id'] == huid[i]]
            if len(hx):
                em = (c0['side'] != SIDE_OWN[0]) & np.isin(c0['kind'], [CH, BU])
                if em.any():
                    d = np.sqrt((c0['x'][em] - hx[0]) ** 2.0 + (c0['y'][em] - hy[0]) ** 2.0) / TU
                    go = bool(d.min() <= 4.0)
        if go:
            v2.fork_from(v, i, -1, [2 * i, 2 * i + 1])
            phase[i] = 'forked'
            forks[i] = dict(seed=seeds[i], t_play=t_play[i], t_ready=t_ready[i], t_fork=t, slot=slot_j[i], tap=[], wait=[],
                            tapped=False, refused=None, age_ix=0)
            A[i, :] = 0
    for i, f in forks.items():
        if f.get('fin'):
            continue
        for r, j in ((0, 2 * i), (1, 2 * i + 1)):
            A2[j, 1] = seat1_action(v2.observations[j, 1], v2.masks[j, 1])
            if SPEND:
                A2[j, 0] = seat0_spend(v2.observations[j, 0], v2.masks[j, 0])
        if not f['tapped']:
            A2[2 * i, 0] = s.first_ability + f['slot']; f['tapped'] = True; f['tap_tick'] = int(v2.observations[2 * i, 0, s.header['tick'][0]])
    # record before stepping
    for i, f in forks.items():
        if f.get('fin'):
            continue
        tk = v2.observations[2 * i, 0, s.header['tick'][0]] / 20.0
        age = tk - f['t_fork']
        while f['age_ix'] < len(AGES) and age >= AGES[f['age_ix']] - 1e-6:
            f['tap'].append(snapshot(v2, 2 * i, huid[i])); f['wait'].append(snapshot(v2, 2 * i + 1, huid[i])); f['age_ix'] += 1
        if f['age_ix'] >= len(AGES) or v2.dones[2 * i] or v2.dones[2 * i + 1]:
            f['fin'] = True
    v.step(A); v2.step(A2)
    step += 1
    for i, f in forks.items():
        if f['tapped'] and f['refused'] is None and step > 0:
            pass
    if step % 25 == 0:
        for i, f in forks.items():
            if f['tapped'] and f['refused'] is None and v2.observations[2 * i, 0, s.header['tick'][0]] - f['tap_tick'] >= 30:
                f['refused'] = int(v2.seat_info(2 * i, 0)['illegal_total'])
                f['abl_run_refusal'] = int(v2.seat_info(2 * i, 0)['last_ability_run_refusal'])
    live = [i for i in range(N) if phase[i] not in ('skip', 'forked')] + [i for i, f in forks.items() if not f.get('fin')]
    if not live or step > 4000:
        break
out = dict(deck=k, name=DECKS[k]['name'], hero=hero, mode=MODE, n=N, ages=AGES, forks=list(forks.values()),
           phases=dict((p, phase.count(p)) for p in set(phase)), wall=round(time.time() - t0, 1))
od = HERE / 'out' / 'dg' / 'abtest'; od.mkdir(parents=True, exist_ok=True)
(od / ('%s_%s%s.json' % (DECKS[k]['name'], MODE + ('_spend' if SPEND else ''), '_smoke' if SMOKE else ''))).write_text(json.dumps(out))
print('DONE', DECKS[k]['name'], MODE, out['phases'], 'forks', len(forks), 'wall', out['wall'])
