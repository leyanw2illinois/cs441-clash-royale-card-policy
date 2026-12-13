"""rp_flshadow.py (2026-12-11, NEW file, a copy of rp_replay3.py): replay v3 unchanged (default flags) with shadow
FirstLight General + Hog 2.6 specialist 2 observing seat 0 (the user) every 5 ticks (fl_hm/flsh_lib.py), a per-tick seat-0
state log and a unit log, written to out/replay1/var_flshadow/.  The shadows only read v.observations / v.masks.
Original docstring of rp_replay3.py: replay v3. As rp_replay2.py (even-building tile fix) plus: the Archer Queen ability taps at
their recorded ticks, a per-play evolution form log, a per-tick tower damage log (damage_events.csv), and an optional shift
of every play and tap by --shift=N ticks (variants go to out/replay1/var_*/), --no-ability to leave the taps out."""
import sys, os, json, gzip, csv, time
from collections import Counter
sys.path.insert(0, '.')
import numpy as np
import bs_harness as BH
import cardnames as cn
import gh_core as gc
import gh_deal as gd
from crforge_env import LadderConfig, VectorBattle

SEED = 466500
SLACK = 40
SHIFT = 0
for a_ in sys.argv[1:]:
    if a_.startswith('--shift='):
        SHIFT = int(a_.split('=')[1])
NOABL = '--no-ability' in sys.argv
LEAD = 0
for a_ in sys.argv[1:]:
    if a_.startswith('--abl-lead='):
        LEAD = int(a_.split('=')[1])
UL = None
for a_ in sys.argv[1:]:
    if a_.startswith('--unitlog='):
        UL = tuple(int(x) for x in a_.split('=')[1].split(':'))
ulog = []
BASE = 'out/replay1/'
TAG = None
for a_ in sys.argv[1:]:
    if a_.startswith('--tag='):
        TAG = a_.split('=')[1]
LIFELOG = '--lifelog' in sys.argv
DELAY = {}
OPPSHIFT = 0
AB1 = 0
for a_ in sys.argv[1:]:
    if a_.startswith('--ab1shift='):
        AB1 = int(a_.split('=')[1])
for a_ in sys.argv[1:]:
    if a_.startswith('--oppshift='):
        OPPSHIFT = int(a_.split('=')[1])
for a_ in sys.argv[1:]:
    if a_.startswith('--delay='):
        k_, n_ = a_.split('=')[1].split(':')
        DELAY[k_] = int(n_)
MASKV = int(os.environ.get('FLSH_MASKV', '1'))
TAG = 'flshadow' + ('' if MASKV == 1 else '_m%d' % MASKV)
FULL = SHIFT == 0 and not NOABL and LEAD == 0 and TAG is None
OUT = BASE + 'var_%s/' % TAG if TAG else BASE if FULL else (BASE + 'var_v3b_lead%d/' % LEAD if LEAD else BASE + 'var_shift%+d%s/' % (SHIFT, '_noabl' if NOABL else ''))
os.makedirs(OUT, exist_ok=True)
B = json.load(open(BASE + 'battle_20261210_00YYYJLGPQRC.json'))[0]
log = open(OUT + 'run_log.txt', 'w')
def P(*a):
    s_ = ' '.join(str(x) for x in a); print(s_); log.write(s_ + '\n'); log.flush()
P('rp_flshadow mask_version', MASKV)
P('rp_replay3 ab1shift', AB1, 'oppshift', OPPSHIFT, 'delays', DELAY, 'ability lead ticks', LEAD, 'shift', SHIFT, 'abilities', not NOABL, 'out', OUT)

ev = sorted(B['events'], key=lambda e: e['t_tick'])
P('RES t_tick types', Counter(type(e['t_tick']).__name__ for e in ev), 't_sec==t_tick/20 for all',
  all(abs(float(e['t_sec']) - e['t_tick'] / 20.0) < 1e-6 for e in ev))
P('RES t_tick mod 2', dict(Counter(e['t_tick'] % 2 for e in ev)), 'mod 5', dict(Counter(e['t_tick'] % 5 for e in ev)),
  'min gap between events', min(b['t_tick'] - a['t_tick'] for a, b in zip(ev, ev[1:])))
pos = [e for e in ev if e['x'] is not None]
P('RES x mod 1000', Counter(int(e['x']) % 1000 for e in pos).most_common(8), 'y mod 1000', Counter(int(e['y']) % 1000 for e in pos).most_common(8))

plays = {0: [], 1: []}
abilities = []
for e in ev:
    side = 0 if e['side'] == 'team' else 1
    if e['is_ability'] or e['x'] is None:
        abilities.append(dict(side=side, t=int(e['t_tick']) + SHIFT - LEAD + (OPPSHIFT if side == 1 else 0) + (AB1 if int(e['t_tick']) == 3242 else 0), rec_t=int(e['t_tick']), card=e['card'])); continue
    x, y = int(e['x']) // 1000, int(e['y']) // 1000
    col, row = (x, 31 - y) if side == 0 else (17 - x, y)
    dl_ = DELAY.get('%s@%d' % (gc.split_card(e['card'])[0], int(e['t_tick'])), 0)
    plays[side].append(dict(side=side, rx=int(e['x']), ry=int(e['y']), t=int(e['t_tick']) + SHIFT + dl_ + (OPPSHIFT if side == 1 else 0), rec_t=int(e['t_tick']), delay=dl_,
                            card=gc.split_card(e['card'])[0], raw=e['card'], x=x, y=y, col=col, row=row))
P('positioned plays', len(plays[0]), len(plays[1]), 'ability markers', abilities)

decks = {0: [c for c in B['team_deck'] if gc.base(c) not in gc.TOWER_CARDS],
         1: [c for c in B['opponent_deck'] if gc.base(c) not in gc.TOWER_CARDS]}
bases = {s_: [gc.split_card(c)[0] for c in decks[s_]] for s_ in (0, 1)}
flags = {s_: {gc.split_card(c)[0]: gc.split_card(c)[1] for c in decks[s_]} for s_ in (0, 1)}
order = {s_: gc.reconstruct_order(bases[s_], [p['card'] for p in plays[s_]]) for s_ in (0, 1)}

cfg = LadderConfig(decision_ticks=1, level=11, tower_level=11, max_ticks=8000, mask_version=MASKV, arena='Arena_T')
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
    except Exception:
        return None
def bld(kebab):
    f = UF.get(v.card_id(cn.KEBAB2CF[kebab]))
    if f is None or not f.building:
        return None
    return fp_of(f)
FP = {c: bld(c) for sd in (0, 1) for c in bases[sd]}
for sd in (0, 1):
    for p in plays[sd]:
        rx, ry = p['rx'], p['ry']
        p['expect'] = [rx, 32000 - ry]
        whole = abs(rx - round(rx / 1000) * 1000) <= 2 and abs(ry - round(ry / 1000) * 1000) <= 2
        if whole and FP.get(p['card']) is not None and FP[p['card']] % 2 == 0:
            X, Y = int(round(rx / 1000)), int(round((32000 - ry) / 1000))
            p['col'], p['row'] = (X - 1, Y) if sd == 0 else (18 - X, 31 - Y)
# evolution cost of the evolution-slot cards, from the tables (the count rule: MatchSide.java)
for sd in (0, 1):
    for c in bases[sd]:
        if flags[sd][c] == 1:
            try:
                mc = REC.matchCard(cn.KEBAB2CF[c])
                MC = JClass('org.crforge.core.battle.match.MatchCard')
                P('EVO cost (DarkElixirCost of evolved row)', sd, c, int(mc.formRow(MC.EVO_FORM).darkElixirCost()))
            except Exception as ex:
                P('EVO cost lookup failed', sd, c, str(ex)[:160])
KIND = {c: k for k, c in s.kinds.items()}
oracle = gd.DealOracle(v._tables)
fcode = lambda f: s.slot_evolution if f == 1 else (s.slot_hero if f == 2 else 0)
setup = {}
for side in (0, 1):
    want = order[side] or bases[side]
    r = oracle.arrange(SEED, side, [cn.KEBAB2CF[c] for c in want], [fcode(flags[side][c]) for c in want])
    setup[side] = ([cn.KEBAB2CF[c] for c in bases[side]], [fcode(flags[side][c]) for c in bases[side]]) if r is None else (list(r[0]), list(r[1]))
    P('side', side, 'deck passed', setup[side], 'arranged' if r is not None else 'ARRANGE FAILED')
v.reset([SEED], [setup[0][0]], [setup[1][0]], slots1=[setup[1][1]], slots0=[setup[0][1]])

hx = lambda k: np.ravel(s.header[k]).astype(int)
HAND, HPEND, HFORM = hx('hand_card'), hx('hand_pending'), hx('hand_form')
AB_CH, AB_ST, AB_CD, AB_CHG, AB_UNIT = (hx('ability_champion'), hx('ability_state'), hx('ability_cooldown_ms'),
                                       hx('ability_charges'), hx('ability_unit'))
hv = lambda o, k: int(o[hx(k)[0]])
I = {k: int(np.ravel(s.info[k])[0]) for k in s.info.keys()}
o = v.observations[0, 0]
P('RES play_delay_ticks', hv(o, 'play_delay_ticks'), 'decision_ticks', hv(o, 'decision_ticks'), 'time_ms at tick', hv(o, 'tick'), hv(o, 'time_ms'),
  'ability header widths', len(AB_CH), 'hand_form width', len(HFORM))
try:
    BUFN = list(v.buff_names() if callable(v.buff_names) else v.buff_names)
except Exception as ex:
    BUFN = None; P('buff names unavailable', str(ex)[:100])
bname = lambda b: (BUFN[b] if BUFN is not None and 0 <= b < len(BUFN) else b) if b >= 0 else None

COLS = ['id', 'kind', 'side', 'row', 'x', 'y', 'hp', 'max_hp', 'target', 'attack_ms', 'load_ms', 'flags', 'state',
        'ability_ticks', 'hit_speed_percent', 'speed_percent', 'deploy_ms', 'buff_0', 'buff_1', 'buff_2', 'shield']
def units_of(o_):
    c = s.columns(o_); n = hv(o_, 'entity_count')
    out = []
    for j in range(n):
        d = {k: int(c[k][j]) for k in COLS}
        d['name'] = voc[d['row']] if 0 <= d['row'] < len(voc) else str(d['row'])
        d['kindn'] = KIND.get(d['kind'], '?')
        out.append(d)
    return out
TWN = {3500: 'left', 14500: 'right', 9000: 'king'}

# ---- life log (--lifelog): every unit's life, every HP loss with an inferred attacker, projectile shooters
LIFE = {}
UDMG = []
SHOOTER = {}
CLOAK = []
SPELLNAMES = ('FireballSpell', 'LogProjectile', 'LogProjectileRolling', 'ZapSpell', 'Zap')
def lifelog_step(tn, pre, post):
    pre_by = {u['id']: u for u in pre}
    post_by = {u['id']: u for u in post}
    for u in post:
        if u['id'] not in LIFE:
            LIFE[u['id']] = dict(id=u['id'], name=u['name'], side=u['side'], kind=u['kindn'], spawn_tick=tn, hp_spawn=u['hp'],
                                 max_hp=u['max_hp'], spawn_x=u['x'], spawn_y=u['y'], last_tick=tn, death_tick=None, last_hit=None)
            if u['kindn'] == 'projectile':
                cand = [s_ for s_ in post if s_['side'] == u['side'] and s_['kindn'] in ('character', 'tower') and s_['id'] != u['id']]
                cand = sorted(cand, key=lambda s_: (0 if s_['target'] == u['target'] else 1, (s_['x'] - u['x']) ** 2 + (s_['y'] - u['y']) ** 2))
                sh = cand[0] if cand else None
                if sh is not None and ((sh['x'] - u['x']) ** 2 + (sh['y'] - u['y']) ** 2) ** .5 < 2500 and not (u['name'] in SPELLNAMES or 'Spell' in u['name']):
                    SHOOTER[u['id']] = (sh['id'], sh['name'])
                else:
                    SHOOTER[u['id']] = (None, 'spell ' + u['name'])
        else:
            LIFE[u['id']]['last_tick'] = tn
    for uid, u in pre_by.items():
        if uid in LIFE and uid not in post_by and LIFE[uid]['death_tick'] is None:
            LIFE[uid]['death_tick'] = tn
    for uid, u in pre_by.items():
        if u['kindn'] not in ('character', 'tower'):
            continue
        hb = u['hp']; ha = post_by[uid]['hp'] if uid in post_by else 0
        if ha >= hb or hb <= 0:
            continue
        opp = 1 - u['side']
        cands = []
        for a in pre:
            if a['side'] != opp:
                continue
            d = int(((a['x'] - u['x']) ** 2 + (a['y'] - u['y']) ** 2) ** .5)
            if a['kindn'] == 'projectile' and a['id'] not in post_by and (a['target'] == uid or d < 3000):
                sid, sn = SHOOTER.get(a['id'], (None, a['name']))
                cands.append((0 if a['target'] == uid else 1, sid, '%s via %s' % (sn if sid is None else '%s#%d' % (sn, sid), a['name']), d))
            elif a['kindn'] == 'area' and d < 4000:
                cands.append((2, a['id'], 'area %s#%d' % (a['name'], a['id']), d))
            elif a['kindn'] in ('character', 'tower') and a['target'] == uid and d < 2500:
                cands.append((3, a['id'], '%s#%d (melee/instant)' % (a['name'], a['id']), d))
        cands.sort(key=lambda c: (c[0], c[3]))
        best = cands[0] if cands else (9, None, 'unknown', -1)
        UDMG.append(dict(tick=tn, t_s=tn / 20.0, victim_id=uid, victim=u['name'], victim_side=u['side'], damage=ha - hb, hp_after=ha,
                         attacker_id=best[1], attacker=best[2], others=';'.join(c[2] for c in cands[1:4])))
        LIFE[uid]['last_hit'] = best[2]
    for u in post:
        if 'ArcherQueen' == u['name'] and u['flags'] & 4:
            tg = [a for a in post if a['side'] != u['side'] and a['target'] == u['id']]
            CLOAK.append(dict(tick=tn, queen=u['id'], hp=u['hp'], targeting=';'.join('%s#%d' % (a['name'], a['id']) for a in tg)))
def lifelog_write(res):
    runs = sorted([(p['at'] + 20, p) for p in res if p['at'] is not None], key=lambda z: z[0])
    out = []
    for L in sorted(LIFE.values(), key=lambda L: L['spawn_tick']):
        if L['kind'] == 'projectile':
            continue
        src = [p for rt, p in runs if p['side'] == L['side'] and rt <= L['spawn_tick'] <= rt + 60]
        L['card_play'] = ('%s@%.2f' % (src[-1]['card'], src[-1]['rec_t'] / 20.0)) if src and L['kind'] != 'tower' else ''
        L['spawn_s'] = L['spawn_tick'] / 20.0
        L['death_s'] = None if L['death_tick'] is None else L['death_tick'] / 20.0
        out.append(L)
    keys = ['id', 'name', 'side', 'kind', 'card_play', 'spawn_tick', 'spawn_s', 'death_tick', 'death_s', 'last_hit', 'hp_spawn', 'max_hp', 'spawn_x', 'spawn_y']
    with open(OUT + 'unit_lifetimes.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore'); w.writeheader(); w.writerows(out)
    with open(OUT + 'unit_damage_all.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(UDMG[0].keys())); w.writeheader(); w.writerows(UDMG)
    json.dump({'cloak': CLOAK, 'shooter': {str(k): v for k, v in SHOOTER.items()}}, open(OUT + 'lifelog_extra.json', 'w'))

queue = {0: list(plays[0]), 1: list(plays[1])}
abq = [] if NOABL else [dict(a) for a in abilities]
res, refusals, last_reason = [], [], {}
abl_attempts, abl_done, watch = [], [], []
frames, spawns, seen_ids, tl_rows = [], [], set(), []
dmg = []
last_hit = {}
endlog = []
t0 = time.time()
end_tick = None
first_seen_deploy = {}
units = units_of(v.observations[0, 0])
# ---- fl_hm: shadow FirstLight on seat 0
sys.path.insert(1, 'fl_hm')
import flsh_lib
import pickle
SH_DEV = os.environ.get('FLSH_DEVICE', 'cuda')
SHN = [n for n in os.environ.get('FLSH_MODELS', 'fl_general,fl_spec2').split(',') if n]
SH = {}
for n_ in SHN:
    SH[n_] = flsh_lib.Shadow(n_, s, voc, setup[0][0], setup[1][0], list(setup[0][1]), SEED, SH_DEV)
    P('SHADOW', n_, 'loaded', flsh_lib.CK[n_], 'device', SH_DEV, 'deck0', setup[0][0], 'opp_deck', setup[1][0], 'flags0', setup[0][1])
NXT, ERES = hx('next_card'), hx('elixir_reserved')
st_log, u_log = [], {}
t_sh = 0.0
while True:
    o0 = v.observations[0, 0]; o1 = v.observations[0, 1]
    t = hv(o0, 'tick')
    inf = v.infos[0]
    for u in units:
        if u['id'] not in seen_ids:
            seen_ids.add(u['id']); spawns.append([t, u['id'], u['name'], u['side'], u['kindn'], u['x'], u['y'], u['deploy_ms']])
    if t % 2 == 0:
        frames.append({'tick': t, 't': t / 20.0, 'elixir': [hv(o0, 'elixir') / 10000, hv(o1, 'elixir') / 10000],
                       'crowns': [int(inf[I['crowns_0']]), int(inf[I['crowns_1']])], 'overflow': hv(o0, 'entity_overflow'),
                       'entities': [[u['id'], u['name'], u['side'], u['kindn'], u['x'], u['y'], u['hp'], u['max_hp'], u['target']] for u in units]})
    if t % 20 == 0:
        tw = {(u['side'], u['x']): u['hp'] for u in units if u['kindn'] == 'tower'}
        g = lambda sd, x: tw.get((sd, x), 0)
        uc = [sum(1 for u in units if u['kindn'] == 'character' and u['side'] == sd) for sd in (0, 1)]
        tl_rows.append([t // 20, g(0, 3500), g(0, 14500), g(0, 9000), g(1, 3500), g(1, 14500), g(1, 9000),
                        hv(o0, 'elixir') / 10000, hv(o1, 'elixir') / 10000, int(inf[I['crowns_0']]), int(inf[I['crowns_1']]), uc[0], uc[1]])
    if t >= 3560 and (t % 20 == 0 or t >= 4355):
        endlog.append([t, hv(o0, 'time_ms'), hv(o0, 'section'), hv(o0, 'section_type'), hv(o0, 'section_left_ms'), hv(o0, 'overtime'),
                       hv(o0, 'result'), int(inf[I['winner']]), int(inf[I['crowns_0']]), int(inf[I['crowns_1']])])
    done = int(inf[I['winner']]) != -1 or hv(o0, 'result') != s.results['running']
    if done or t >= 8000:
        end_tick = t; break
    # ---- fl_hm: seat-0 state log, unit log, shadow decisions (read only)
    o0s = v.observations[0, 0]
    hand_cf = [voc[int(cc)] if cc >= 0 else None for cc in o0s[HAND]]
    pend_ = [int(o0s[j]) for j in HPEND]
    st_log.append([t, hand_cf, pend_, voc[int(o0s[NXT[0]])] if int(o0s[NXT[0]]) >= 0 else None, hv(o0s, 'elixir'), int(o0s[ERES[0]])])
    if 400 <= t <= 4400:
        u_log[t] = [[u['id'], u['name'], u['side'], u['kindn'], u['x'], u['y'], u['hp']] for u in units]
    if t % 5 == 0:
        ts_ = time.time()
        ub_ = {u['id']: u for u in units}
        for n_, S_ in SH.items():
            S_.step(o0s, v.masks[0, 0], t, hand_cf, pend_, ub_)
        t_sh += time.time() - ts_
    actions = np.full((1, 2), s.wait, np.int32)
    sub = [None, None]
    subab = [None, None]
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
                k = hand.index(cf)
                p['slot_used'] = k
                p['hand_form'] = int(o[HFORM[k]]) if k < len(HFORM) else None
                actions[0, side] = s.play(k, p['col'], p['row']); sub[side] = p
        aq = [a for a in abq if a['side'] == side]
        if sub[side] is None and aq and t >= aq[0]['t']:
            a = aq[0]
            if t > a['t'] + SLACK:
                abq.remove(a); abl_done.append(dict(a, outcome='dropped', at=None)); continue
            champs = [(j, int(o[AB_CH[j]])) for j in range(len(AB_CH))]
            js = [j for j, c in champs if 0 <= c < len(voc) and 'ArcherQueen' in voc[c]]
            queen = [u for u in units if u['side'] == side and u['kindn'] == 'character' and 'ArcherQueen' in u['name']]
            st = dict(t=t, champs=[(j, voc[c] if 0 <= c < len(voc) else c) for j, c in champs], queen_alive=bool(queen),
                      queen=[(u['id'], u['hp'], u['x'], u['y']) for u in queen], elixir=hv(o, 'elixir') / 10000,
                      state=[int(o[AB_ST[j]]) for j in range(len(AB_ST))], cooldown_ms=[int(o[AB_CD[j]]) for j in range(len(AB_CD))],
                      charges=[int(o[AB_CHG[j]]) for j in range(len(AB_CHG))],
                      mask=[bool(v.masks[0, side, s.first_ability + j]) for j in range(s.ability_slots)])
            if not js:
                st['reason'] = 'no Archer Queen in a champion slot'; abl_attempts.append(st); continue
            st['slot'] = js[0]
            actions[0, side] = s.ability(js[0]); subab[side] = (a, st)
    ill = v.infos[0, [I['illegal_0'], I['illegal_1']]].copy()
    v.step(actions)
    o0n = v.observations[0, 0]
    post = units_of(o0n)
    tn = hv(o0n, 'tick')
    if UL and UL[0] <= tn <= UL[1]:
        ulog.append({'tick': tn, 'units': post})
    # ---- tower damage this step (source inferred: the sim exposes no damage source)
    post_by = {u['id']: u for u in post}
    for tw in [u for u in units if u['kindn'] == 'tower']:
        hp_after = post_by[tw['id']]['hp'] if tw['id'] in post_by else 0
        if hp_after == tw['hp']:
            continue
        opp = 1 - tw['side']
        cands = []
        for u in units:
            if u['side'] != opp:
                continue
            d = int(((u['x'] - tw['x']) ** 2 + (u['y'] - tw['y']) ** 2) ** 0.5)
            if u['kindn'] == 'projectile' and u['id'] not in post_by and (u['target'] == tw['id'] or d < 6000):
                cands.append((0 if u['target'] == tw['id'] else 1, 'projectile', u['name'], d))
            elif u['kindn'] == 'area' and d < 6000:
                cands.append((2, 'area', u['name'], d))
            elif u['kindn'] == 'character' and u['target'] == tw['id'] and d <= 7500:
                cands.append((3, 'character', u['name'], d))
        cands.sort(key=lambda c: (c[0], c[3]))
        recent = ['%s@%.2f' % (p['card'], p['at'] / 20.0) for p in res if p['side'] == opp and p['at'] is not None and tn - 200 <= p['at'] <= tn]
        key = (tw['side'], tw['x'])
        first = key not in last_hit or tn - last_hit[key] > 100
        last_hit[key] = tn
        src = cands[0] if cands else (9, 'unknown', '?', -1)
        dmg.append(dict(tick=tn, t_s=tn / 20.0, tower_side='user' if tw['side'] == 0 else 'opp', tower=TWN.get(tw['x'], tw['x']),
                        hp_before=tw['hp'], hp_after=hp_after, delta=hp_after - tw['hp'], source=src[2], source_kind=src[1],
                        source_dist=src[3], attribution='inferred', first_of_push=int(first),
                        candidates=';'.join('%s:%s@%d' % (c[1][0], c[2], c[3]) for c in cands[:5]),
                        attacker_plays_last_10s=' '.join(recent)))
    # ---- play and ability outcomes
    for side in (0, 1):
        p = sub[side]
        if p is not None:
            if v.infos[0, I['illegal_' + str(side)]] > ill[side]:
                why = s.refusals.get(hv(v.observations[0, side], 'last_refusal'), '?')
                refusals.append((t, side, p['card'], why)); last_reason[id(p)] = why
            else:
                queue[side].pop(0)
                res.append(dict(p, outcome='on_time' if t == p['t'] else 'late', at=t, reason=None))
                if side == 0:
                    for S_ in SH.values():
                        S_.add_play(t, p['slot_used'], cn.KEBAB2CF[p['card']], p['col'], p['row'])
        if subab[side] is not None:
            a, st = subab[side]
            on = v.observations[0, side]
            if v.infos[0, I['illegal_' + str(side)]] > ill[side] or not st['mask'][st['slot']]:
                st['reason'] = 'mask closed' if not st['mask'][st['slot']] else ''
                st['reason'] += ' %s / run %s' % (s.refusals.get(hv(on, 'last_refusal'), '?'), s.refusals.get(hv(on, 'last_ability_run_refusal'), '?'))
                abl_attempts.append(st)
            else:
                st['reason'] = 'accepted'; abl_attempts.append(st)
                abq.remove(a); abl_done.append(dict(a, outcome='on_time' if t == a['t'] else 'late', at=t, state_before=st,
                                                    elixir_after=hv(on, 'elixir') / 10000))
                watch.append([side, t, []])
    for w in watch:
        side, ta, rows = w
        dt = tn - ta
        if 0 <= dt <= 300 and (dt <= 40 or dt % 10 == 0 or 60 <= dt <= 110):
            on = v.observations[0, side]
            qn = [u for u in post if u['side'] == side and 'ArcherQueen' in u['name']]
            rows.append(dict(dt=dt, tick=tn, elixir=hv(on, 'elixir') / 10000, run_refusal=s.refusals.get(hv(on, 'last_ability_run_refusal'), '?'), ability_state=[int(on[AB_ST[j]]) for j in range(len(AB_ST))],
                             cooldown_ms=[int(on[AB_CD[j]]) for j in range(len(AB_CD))],
                             queen=[{k: u[k] for k in ('hp', 'flags', 'state', 'ability_ticks', 'hit_speed_percent', 'speed_percent', 'target', 'x', 'y')}
                                    | {'buffs': [bname(u['buff_0']), bname(u['buff_1']), bname(u['buff_2'])]} for u in qn]))
    if LIFELOG:
        lifelog_step(tn, units, post)
    units = post

for side in (0, 1):
    for p in queue[side]:
        res.append(dict(p, outcome='dropped' if end_tick > p['t'] + SLACK else 'not_reached', at=None, reason=last_reason.get(id(p), 'game over')))
for a in abq:
    abl_done.append(dict(a, outcome='not_reached', at=None))
P('END tick', end_tick, 's', end_tick / 20, 'winner', int(v.infos[0, I['winner']]), 'crowns', int(v.infos[0, I['crowns_0']]), int(v.infos[0, I['crowns_1']]),
  'not_modelled', int(v.infos[0, I['not_modelled']]), 'fault', int(v.infos[0, I['fault']]), 'wall', round(time.time() - t0, 1))
P('OUTCOMES', dict(Counter((p['side'], p['outcome']) for p in res)))
for st in abl_attempts:
    P('ABILITY attempt', st)
for a in abl_done:
    P('ABILITY result', {k: a[k] for k in a if k != 'state_before'})
for w in watch:
    for r_ in w[2]:
        P('ABILITY watch', r_)
# evolution forms per play of the evolution-slot cards
evo = []
for p in sorted(res, key=lambda p: (p['side'], p['t'])):
    if flags[p['side']].get(p['card']) == 1 and p['at'] is not None:
        cand = [sp for sp in spawns if sp[3] == p['side'] and p['at'] <= sp[0] <= p['at'] + 40 and sp[4] == 'character']
        cand.sort(key=lambda sp: (sp[5] - p['expect'][0]) ** 2 + (sp[6] - p['expect'][1]) ** 2)
        evo.append([p['side'], p['card'], p['rec_t'] / 20, p.get('hand_form'), cand[0][2] if cand else None])
        P('EVO play', evo[-1])
# deploy time of first spawns (for the deploy convention)
dep = {}
for sp in spawns:
    if sp[4] == 'character' and sp[2] not in dep:
        dep[sp[2]] = sp[7]
P('RES first deploy_ms seen per unit', dep)
for r_ in endlog:
    if r_[0] >= 4350 or r_[0] % 200 == 0:
        P('ENDLOG tick time_ms section type left_ms overtime result winner c0 c1', r_)
with open(OUT + 'damage_events.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(dmg[0].keys()) if dmg else ['tick'])
    w.writeheader(); w.writerows(dmg)
for d in dmg:
    if d['tower'] == 'left' and d['delta'] < -1:
        P('HIT', d['t_s'], d['tower_side'], d['hp_before'], '->', d['hp_after'], d['delta'], d['source'], d['candidates'], '|', d['attacker_plays_last_10s'])
with open(OUT + 'timeline.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['t_s', 'team_left_x3.5', 'team_right_x14.5', 'team_king', 'opp_x3.5', 'opp_x14.5', 'opp_king',
                'elixir_team', 'elixir_opp', 'crowns_team', 'crowns_opp', 'units_team', 'units_opp'])
    w.writerows(tl_rows)
json.dump({'version': 3, 'shift_ticks': SHIFT, 'abilities': abl_done, 'ability_attempts': abl_attempts,
           'ability_watch': [w[2] for w in watch], 'evolution_plays': evo, 'plays': res, 'refusals': refusals, 'end_tick': end_tick,
           'crowns': [int(v.infos[0, I['crowns_0']]), int(v.infos[0, I['crowns_1']])], 'endlog': endlog,
           'winner': int(v.infos[0, I['winner']]), 'not_modelled': int(v.infos[0, I['not_modelled']]),
           'decks_passed': setup, 'orders': order}, open(OUT + 'replay_result.json', 'w'), indent=1, default=str)
if FULL or LEAD:
    meta = {'battle': B['battle_tag'], 'seed': SEED, 'crforge': 'a8faf6fe', 'level': 11, 'tower_level': 11, 'version': 3,
            'frame': 'seat-0 (team = the user) frame: origin at the bottom-left corner seen from the team side; x 0..18000 to the right, y 0..32000 from the team king (y=3000) to the opponent king (y=29000); 1000 units = 1 tile; side 0 = team (bottom), side 1 = opponent (top)',
            'entity_row': ['id', 'name', 'side', 'kind', 'x', 'y', 'hp', 'max_hp', 'target_id'], 'every_ticks': 2, 'tick_hz': 20}
    with gzip.open(OUT + 'states.json.gz', 'wt') as f:
        json.dump({'meta': meta, 'frames': frames}, f, separators=(',', ':'))
    try:
        open(OUT + 'replay_crforge.json', 'w').write(v.replay_json(0))
    except Exception as e:
        P('replay_json failed', str(e)[:200])
if LIFELOG:
    lifelog_write(res)
if UL:
    json.dump(ulog, open(OUT + 'unitlog.json', 'w'), separators=(',', ':'))
    for nm in ('GiantBuffer', 'Cannon', 'Musketeer', 'PrincessTower', 'KingTower'):
        try:
            u = REC.unit(nm)
            vals = {}
            for m in u.getClass().getMethods():
                n = str(m.getName())
                if m.getParameterCount() == 0 and any(k in n.lower() for k in ('hit', 'load', 'range', 'speed', 'deploy', 'damage', 'sight', 'radius', 'name')):
                    try:
                        vals[n] = str(m.invoke(u))
                    except Exception:
                        pass
            P('UNITDATA', nm, vals)
        except Exception as ex:
            P('UNITDATA failed', nm, str(ex)[:150])
P('SHADOW wall s', round(t_sh, 1))
for n_, S_ in SH.items():
    sm_ = S_.summary()
    P('SHADOW', n_, 'decisions', sm_['decisions'], 'checks', sm_['checks'], 'dg_rec', sm_['dg_rec'], 'rec_err', sm_['dg_rec_err'][:3])
    with open(OUT + 'flsh_%s.pkl' % n_, 'wb') as f:
        pickle.dump({'summary': sm_, 'rows': S_.rows}, f)
with gzip.open(OUT + 'flsh_state_log.json.gz', 'wt') as f:
    json.dump({'cols': ['tick', 'hand_slots', 'pending', 'next_card', 'elixir_x1e4', 'reserved_x1e4'], 'rows': st_log}, f)
with gzip.open(OUT + 'flsh_unit_log.json.gz', 'wt') as f:
    json.dump({'cols': ['id', 'name', 'side', 'kind', 'x', 'y', 'hp'], 'frame': 'seat-0 frame (see rp_replay3 meta)', 'ticks': u_log}, f, separators=(',', ':'))
P('RP_DONE')
