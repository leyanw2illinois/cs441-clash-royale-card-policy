"""dg_ diagnostic: play style of learner vs opponent seat in bsd vs-mirror runs.  usage: dg_behav.py DIR [DIR ...]"""
import json, sys, collections
from pathlib import Path
import numpy as np

def side_stats(games):
    S = collections.defaultdict(list)
    cards = collections.Counter(); hogcells = collections.Counter(); ys = collections.Counter()
    for g, plays, seat, leak, hw, dec, bt, won, cd in games:
        T = max(g['t_end'], 1.0)
        S['win'].append(won); S['cd'].append(cd)
        S['ppm'].append(len(plays) / T * 60)
        S['t_end'].append(T)
        if leak is not None: S['leak'].append(leak)
        S['wait_frac'].append(hw / max(dec, 1)); S['below_tau_frac'].append(bt / max(dec, 1))
        S['first_play'].append(plays[0][0] if plays else T)
        ts = [p[0] for p in plays]
        gaps = np.diff([0.0] + ts + [T])
        S['max_gap'].append(float(gaps.max())); S['gap_gt10'].append(float(gaps[gaps > 10].sum() / T))
        n_h = 0
        for t, c, x, y, *_ in plays:
            cards[c] += 1
            yy = y if seat == 1 else 31 - y          # own frame: small yy = own back? printed for check
            ys[(c == 'hog-rider', yy)] += 1
            if c == 'hog-rider':
                hogcells[(x, yy)] += 1; n_h += 1
        S['hog_per_min'].append(n_h / T * 60)
        S['enemy_half'].append(np.mean([((y if seat == 1 else 31 - y) >= 17) for t, c, x, y, *_ in plays]) if plays else 0)
    tot = sum(cards.values())
    out = {k: round(float(np.mean(v)), 4) for k, v in S.items()}
    out['n'] = len(games)
    out['card_share'] = {c: round(n / tot, 3) for c, n in cards.most_common()}
    out['hog_cells_top'] = [(str(k), v) for k, v in hogcells.most_common(6)]
    return out

def load(dirs):
    L, O = [], []
    for d in dirs:
        d = Path(d)
        info = json.loads((d / 'bsd_run.json').read_text())
        sw = info.get('swap', False)
        for line in open(d / 'games.jsonl'):
            g = json.loads(line)
            w0 = 1.0 if g['winner'] == 0 else (0.5 if g['winner'] not in (0, 1) else 0.0)
            cd0 = g['crowns_for'] - g['crowns_against']
            s0 = (g, g['plays'], 0, g.get('leak'), g['hand_wait'], g['decisions'], g['below_tau'], w0, cd0)
            om = g.get('opp_model', {})
            s1 = (g, g['opp_plays'], 1, None, om.get('hand_wait', 0), om.get('decisions', 1), om.get('below_tau', 0), 1 - w0, -cd0)
            if sw: L.append(s1); O.append(s0)
            else: L.append(s0); O.append(s1)
    return L, O

if __name__ == '__main__':
    L, O = load(sys.argv[1:])
    res = {'learner': side_stats(L), 'opponent': side_stats(O)}
    print(json.dumps(res))
