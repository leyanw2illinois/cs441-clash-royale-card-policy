import json, sys, collections
for p in sys.argv[1:]:
    G=[json.loads(l) for l in open(p)]
    src=collections.Counter(pl[4] for g in G for pl in g['plays']); sh=collections.Counter()
    for g in G:
        for k,v in g['shield'].items(): sh[k]+=v
    n=len(G)
    print(p.split('/')[-2], n, 'plays by source/game', {k: round(v/n,1) for k,v in src.items()}, 'shield/game', {k: round(v/n,1) for k,v in sh.items()}, 'rej', round(sum(g['mask_reject'] for g in G)/n,2), 'shield rejects', sum(1 for g in G for r in g['rejects'] if r[1]!='model'), 'win', round(sum(g['winner']==0 for g in G)/n,2))
