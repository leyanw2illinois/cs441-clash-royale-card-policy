import json, sys, numpy as np
def load(prefix):
    S = {}
    for s in (0, 1):
        d = prefix + '.s%d__vs' % s
        sw = json.load(open(d + '/bsd_run.json'))['swap']
        for l in open(d + '/games.jsonl'):
            g = json.loads(l); w0 = 1.0 if g['winner'] == 0 else (0.0 if g['winner'] == 1 else 0.5)
            S[(s, g['seed'])] = (1 - w0) if sw else w0
    return S
A, B = load(sys.argv[1]), load(sys.argv[2])
k = sorted(set(A) & set(B)); d = np.array([A[q] - B[q] for q in k])
rng = np.random.default_rng(0); bs = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(4000)]
print(len(k), 'A', round(np.mean([A[q] for q in k]), 3), 'B', round(np.mean([B[q] for q in k]), 3), 'diff', round(d.mean(), 3), np.round(np.percentile(bs, [2.5, 97.5]), 3))
