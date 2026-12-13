"""dg_: per deck, game-level weight on lost games and opponent-deck share of z variance in self-play (bsd gen rounds)."""
import json, sys, collections
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from si_train import game_returns
res = {}
for R in (1, 2, 3):
    G0 = HERE / 'out' / 'bsd' / 'gen' / ('r%d' % R)
    recs = []
    for d in sorted(G0.glob('*__*')):
        opp = d.name.rsplit('__', 1)[1]
        info = json.loads((d / 'bsd_run.json').read_text())
        if opp in ('self', 'vs'): opp = 'self:' + Path(info['card1']).stem
        used = json.loads((d / 'bsd_decks_used.json').read_text())
        for s, (G, g) in game_returns(d, 2.0).items():
            recs.append(dict(opp=opp, dk=used[str(s)][0], od=used[str(s)][1], G=G, win=g['winner'] == 0, n=len(g['plays'])))
    keyG = collections.defaultdict(list)
    for r in recs: keyG[(r['opp'], r['dk'])].append(r['G'])
    mu = {k: (np.mean(v), np.std(v) + 1e-9) for k, v in keyG.items()}
    for r in recs:
        m, s = mu[(r['opp'], r['dk'])]; r['z'] = (r['G'] - m) / s; r['w'] = min(np.exp(3 * r['z']), 20) * r['n']
    out = {}
    for k in range(10):
        L = [r for r in recs if r['dk'] == k]
        W = np.array([r['w'] for r in L]); win = np.array([r['win'] for r in L])
        sp = [r for r in L if r['opp'].startswith('self')]
        z = np.array([r['z'] for r in sp]); od = np.array([r['od'] for r in sp])
        between = sum(((od == o).sum() * z[od == o].mean() ** 2) for o in set(od)) / len(z)
        out[k] = dict(win_all=round(float(win.mean()), 3),
                      win_by=dict((g, round(float(np.mean([r['win'] for r in L if r['opp'].split(':')[0] == g])), 3)) for g in ('trainer', 'pool', 'self')),
                      wshare_lost=round(float(W[~win].sum() / W.sum()), 3), self_z_var_from_oppdeck=round(float(between / z.var()), 3))
    res[R] = out
(HERE / 'out' / 'dg' / 'data2.json').write_text(json.dumps(res))
for R in res:
    print('R', R, ' '.join('d%d:%s/%s/%s' % (k, v['win_all'], v['wshare_lost'], v['self_z_var_from_oppdeck']) for k, v in res[R].items()))
