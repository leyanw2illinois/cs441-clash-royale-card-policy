"""dg_ diagnostic: what the bsd self-imitation weights rewarded, per round and deck (read only).
usage: dg_data.py R   -> out/dg/data_rR.json"""
import json, sys, collections
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from si_train import game_returns
R = int(sys.argv[1])
V = torch.load(HERE.parent.parent / 'event_policy' / 'out' / 'pre_v3.pt', map_location='cpu', weights_only=False)['vocab']
HOG = V.index('hog-rider')
G0 = HERE / 'out' / 'bsd' / 'gen' / ('r%d' % R)
runs = []
for d in sorted(G0.glob('*__*')):
    opp = d.name.rsplit('__', 1)[1]
    info = json.loads((d / 'bsd_run.json').read_text())
    if opp in ('self', 'vs'):
        opp = 'self:' + Path(info['card1']).stem
    used = json.loads((d / 'bsd_decks_used.json').read_text())
    Z = np.load(d / 'bs_decisions.npz')
    D = {k: Z[k] for k in ('seed', 'label', 'x', 'y', 't', 'hand', 'hog')}
    runs.append((d.name, opp, used, game_returns(d, 2.0), D))
keyG = {}
for nm, opp, used, Rt, D in runs:
    for s, (G, g) in Rt.items():
        keyG.setdefault(opp + '|deck' + str(used[str(s)][0]), []).append(G)
musd = {k: (float(np.mean(v)), float(np.std(v) + 1e-9)) for k, v in keyG.items()}
rows = []   # per row: deck, opp, oppdeck, seed, z, card, y, t
games = {}
for nm, opp, used, Rt, D in runs:
    for i in range(len(D['seed'])):
        pass
    s = D['seed']
    keep = np.array([int(q) in Rt for q in s])
    dk = np.array([used[str(int(q))][0] for q in s]); od = np.array([used[str(int(q))][1] for q in s])
    mu = np.array([musd[opp + '|deck' + str(k)][0] for k in dk]); sd = np.array([musd[opp + '|deck' + str(k)][1] for k in dk])
    Gs = np.array([Rt[int(q)][0] if int(q) in Rt else 0.0 for q in s])
    z = (Gs - mu) / sd
    card = D['hand'][np.arange(len(s)), D['label']]
    for arr in [(dk, od, s, z, card, D['y'], D['t'], D['x'], np.full(len(s), opp), np.full(len(s), nm))]:
        rows.append((dk[keep], od[keep], s[keep], z[keep], card[keep], D['y'][keep], D['t'][keep], D['x'][keep], np.full(keep.sum(), opp), np.full(keep.sum(), nm)))
    for q, (G, g) in Rt.items():
        k = opp + '|deck' + str(used[str(q)][0])
        games[(nm, q)] = dict(opp=opp, deck=used[str(q)][0], odeck=used[str(q)][1], G=G, z=(G - musd[k][0]) / musd[k][1],
                              win=1.0 if g['winner'] == 0 else 0.0, cf=g['crowns_for'], ca=g['crowns_against'], T=g['t_end'],
                              leak=g.get('leak', 0), n=len(g['plays']),
                              hog=sum(p[1] == 'hog-rider' for p in g['plays']),
                              hog_back=sum(p[1] == 'hog-rider' and p[3] >= 18 for p in g['plays']),
                              enemy_dmg=sum(g['enemy_princess_max'] * 2 + g['enemy_king_max'] for _ in [0]) - (g['towers_end']['enemy_left_hp'] + g['towers_end']['enemy_right_hp'] + g['towers_end']['enemy_king_hp']),
                              own_lost=g['princess_max'] * 2 + g['king_max'] - (g['towers_end']['own_left_hp'] + g['towers_end']['own_right_hp'] + g['towers_end']['own_king_hp']))
C = [np.concatenate([r[j] for r in rows]) for j in range(10)]
dk, od, sd_, z, card, y, t, x, oppg, nm = C
tr = (sd_ % 20) != 0
beta = None
for bt in (3, 2, 1.5, 1, .75, .5, .25):
    w = np.minimum(np.exp(bt * z), 20.0)
    e = w[tr].sum() ** 2 / (tr.sum() * (w[tr] ** 2).sum())
    if e >= 0.3:
        beta = bt; break
out = {'round': R, 'beta': beta, 'ess_all': round(float(e), 3), 'rows': int(len(z)), 'per_deck': {}, 'hog': {}}
for k in range(10):
    m = (dk == k) & tr
    ww = w[m]
    gw = collections.defaultdict(float)
    for q, n_, wv in zip(sd_[m], nm[m], ww): gw[(n_, int(q))] += wv
    gv = np.sort(np.array(list(gw.values())))[::-1]
    out['per_deck'][k] = dict(row_share=round(float(m.sum() / tr.sum()), 4), w_share=round(float(ww.sum() / w[tr].sum()), 4),
                              ess=round(float(ww.sum() ** 2 / (len(ww) * (ww ** 2).sum())), 3), games=len(gv),
                              top5pct_games_wshare=round(float(gv[:max(1, len(gv) // 20)].sum() / gv.sum()), 3),
                              games_for_half_w=int(np.searchsorted(np.cumsum(gv), gv.sum() / 2) + 1),
                              clip_frac=round(float((ww >= 20).mean()), 3))
# Hog deck: what the weights favour
m = (dk == 0) & tr
wm = w[m]
def wav(v): return round(float((v * wm).sum() / wm.sum()), 4)
def uav(v): return round(float(v.mean()), 4)
feats = {'card_hog': card[m] == HOG, 'hog_back_row': (card[m] == HOG) & (y[m] >= 18), 'hog_bridge_row': (card[m] == HOG) & (y[m] == 17)}
for c in ('cannon', 'ice-golem', 'musketeer', 'fireball', 'the-log', 'skeletons', 'ice-spirit'):
    feats['card_' + c] = card[m] == V.index(c)
out['hog']['row_feats_unweighted_vs_weighted'] = {k: [uav(v.astype(float)), wav(v.astype(float))] for k, v in feats.items()}
hg = [v for v in games.values() if v['deck'] == 0]
by = collections.defaultdict(list)
for v in hg: by[v['opp'] + ('|od' + str(v['odeck']) if v['opp'].startswith('self') else '')].append(v)
out['hog']['by_group'] = {k: dict(n=len(L), win=round(np.mean([q['win'] for q in L]), 3), G=round(np.mean([q['G'] for q in L]), 2),
                                  z=round(np.mean([q['z'] for q in L]), 2), wmean=round(np.mean([min(np.exp(beta * q['z']), 20) for q in L]), 2))
                          for k, L in sorted(by.items())}
zz = np.array([v['z'] for v in hg]); ww_ = np.minimum(np.exp(beta * zz), 20)
top = zz >= np.quantile(zz, 0.8); bot = zz <= np.quantile(zz, 0.5)
def gm(sel, f): return round(float(np.mean([f(v) for v, s_ in zip(hg, sel) if s_])), 3)
F = {'win': lambda v: v['win'], 'crowns_for': lambda v: v['cf'], 'crowns_against': lambda v: v['ca'], 'T': lambda v: v['T'],
     'enemy_dmg': lambda v: v['enemy_dmg'], 'own_lost': lambda v: v['own_lost'], 'leak': lambda v: v['leak'],
     'plays_pm': lambda v: v['n'] / v['T'] * 60, 'hog_pm': lambda v: v['hog'] / v['T'] * 60,
     'hog_back_frac': lambda v: v['hog_back'] / max(v['hog'], 1), 'opp_is_self': lambda v: float(v['opp'].startswith('self'))}
out['hog']['top20_vs_bottom50_games'] = {k: [gm(top, f), gm(bot, f)] for k, f in F.items()}
out['hog']['n_games'] = len(hg)
out['hog']['weight_share_top20pct_games'] = round(float(ww_[top].sum() / ww_.sum()), 3)
out['hog']['weight_share_won_games'] = round(float(ww_[np.array([v['win'] for v in hg]) > 0].sum() / ww_.sum()), 3)
out['hog']['weight_share_lost_games'] = round(float(ww_[np.array([v['win'] for v in hg]) == 0].sum() / ww_.sum()), 3)
Path(HERE / 'out' / 'dg').mkdir(exist_ok=True)
(HERE / 'out' / 'dg' / ('data_r%d.json' % R)).write_text(json.dumps(out))
print('DONE', R)
