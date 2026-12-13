"""dg_: breakdown of the ab_ ON-vs-OFF mirror games (out/ab/eval) per deck: score by fire count, timing after the hero
play, reconstructed elixir at the fire (crforge clock: 6.0 at t 0, 1 per 2.8 s, x2 from 120 s, x3 from 240 s, cap 10;
plays at their logged time; ability cost from the dg_abtest micro-test), and the delay to the side's next play."""
import json, sys, collections, glob, re
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
DECKS = json.load(open(HERE / 'out' / 'bsd' / 'bsd_decks.json'))['decks']
COST = json.load(open(HERE / 'out' / 'dg' / 'costs.json'))['costs']
ABC = {}
for fn in glob.glob(str(HERE / 'out' / 'dg' / 'abtest' / '*_ready.json')):
    J = json.load(open(fn)); ai = J['ages'].index(1.5)
    d = [f['wait'][ai]['el0'] - f['tap'][ai]['el0'] for f in J['forks'] if len(f['tap']) > ai]
    ABC[J['name']] = float(np.round(np.median(d)))
def rate(t):
    return (1.0 if t < 120 else (2.0 if t < 240 else 3.0)) / 2.8
def elixir_at(events, tq):
    """events: sorted (t, cost); elixir just before time tq."""
    e, t = 6.0, 0.0
    for te, c in events:
        if te >= tq: break
        e = min(10.0, e + rate(t) * (te - t)); t = te; e = max(0.0, e - c)
    return min(10.0, e + rate(t) * (tq - t))
res = {}
for d in sorted(glob.glob(str(HERE / 'out' / 'ab' / 'eval' / 'm_*__vs'))):
    m = re.match(r'm_(.+)_d(\d+)\.s(\d)__vs', Path(d).name)
    ck, k = m.group(1), int(m.group(2))
    info = json.loads(open(d + '/bsd_run.json').read())
    seat = 1 if info.get('swap') else 0
    name = DECKS[k]['name']; C = COST[name]; ac = ABC.get(name, ABC.get({'d12_siege': 'd10_other', 'user_gy_gobhut': 'd9_bait'}.get(name, ''), np.nan)); ABC.setdefault(name, ac)
    R = res.setdefault(ck + '|' + name, collections.defaultdict(list))
    for line in open(d + '/games.jsonl'):
        g = json.loads(line)
        if g.get('fault'): continue
        w0 = 1.0 if g['winner'] == 0 else (0.0 if g['winner'] == 1 else 0.5)
        sc_ = w0 if seat == 0 else 1 - w0
        plays = g['plays'] if seat == 0 else g['opp_plays']
        fires = (g.get('abl') or [[], []])[seat]
        hero_cards = set(f[2] for f in fires)
        R['score'].append(sc_); R['nf'].append(len(fires)); R['T'].append(g['t_end'])
        R['ndep'].append(sum(1 for p in plays if p[1] in hero_cards) if hero_cards else -1)
        ev = sorted([(p[0], C.get(p[1], 3)) for p in plays] + [(f[0], ac) for f in fires])
        for f in fires:
            tf = f[0]
            deps = [p[0] for p in plays if p[1] == f[2] and p[0] <= tf]
            R['dt_dep'].append(tf - deps[-1] if deps else np.nan)
            R['el_fire'].append(elixir_at(ev, tf - 1e-6))
            nxt = [p[0] for p in plays if p[0] > tf]
            R['next_play'].append((nxt[0] - tf) if nxt else np.nan)
            R['fire_t'].append(tf)
            R['hero_card'].append(f[2])
        R['gap_all'].extend(list(np.diff([p[0] for p in plays])))
out = {}
for key, R in res.items():
    nf = np.array(R['nf']); scr = np.array(R['score'])
    o = dict(n=len(scr), score=round(float(scr.mean()), 3), ability_cost=ABC.get(key.split('|')[1]), hero=sorted(set(R['hero_card'])))
    for lo, hi, lab in ((0, 0, '0'), (1, 1, '1'), (2, 2, '2'), (3, 99, '3+')):
        sel = (nf >= lo) & (nf <= hi)
        o['score_f' + lab] = [int(sel.sum()), round(float(scr[sel].mean()), 3) if sel.any() else None]
    el = np.array(R['el_fire']); dt = np.array(R['dt_dep']); nx = np.array(R['next_play'])
    if len(el):
        o['el_at_fire_med'] = round(float(np.median(el)), 2)
        o['frac_fire_el_lt_cost_plus2'] = round(float(np.mean(el < (o['ability_cost'] or 0) + 2)), 3)
        o['dt_after_hero_play_med'] = round(float(np.nanmedian(dt)), 2)
        o['frac_dt_lt3s'] = round(float(np.nanmean(dt < 3)), 3)
        o['next_play_after_fire_med'] = round(float(np.nanmedian(nx)), 2)
        o['play_gap_med_all'] = round(float(np.median(R['gap_all'])), 2)
        o['fire_t_med'] = round(float(np.median(R['fire_t'])), 1)
    out[key] = o
(HERE / 'out' / 'dg' / 'abgames.json').write_text(json.dumps(out))
print('ABC', ABC)
for k, o in out.items():
    print(k, o)
