import pickle, json, numpy as np
for nm in ('fl_general', 'fl_spec2'):
    d = pickle.load(open('../out/replay1/var_flshadow/flsh_%s.pkl' % nm, 'rb'))
    off = [(r['tick'] / 20, r['act']) for r in d['rows'] if r['act'] and r['act'][1] not in ('Fireball', 'Log') and r['act'][3] < 15]
    print(nm, 'off-half acts', len(off), off[:6], off[-3:])
    # hog grid at decision before 31.85 s (tick 637)
    r = [r for r in d['rows'] if r['tick'] <= 637][-1]
    k = r['hand'].index('HogRider') if 'HogRider' in r['hand'] else None
    if k is not None:
        g = r['grids'][k].astype(np.float32)
        top = np.argsort(-g.ravel())[:5]
        print(nm, 'tick', r['tick'], 'hog top5 cells (x,y,p)', [(int(c % 18), int(c // 18), round(float(g.ravel()[c]), 3)) for c in top], 'mass y>=16', round(float(g[16:].sum()), 3))
    acts = [r['act'] for r in d['rows'] if r['act']]
    xs = [a[2] for a in acts]; ys = [a[3] for a in acts]
    print(nm, 'act y hist', np.bincount(ys, minlength=32).tolist())
