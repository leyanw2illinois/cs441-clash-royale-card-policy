"""Where does crforge's mask move our chosen cells?  python diag_rejects.py out/arm_d/games.jsonl"""
import json, sys
from collections import Counter
G=[json.loads(l) for l in open(sys.argv[1])]
c=Counter(); mv=Counter(); allp=Counter(); sh=Counter(); shn=0
for g in G:
    for r in g['rejects']:
        c[(r[0], r[1], r[2], r[3], r[4], r[5])]+=1
        mv[(r[1], max(abs(r[2]-r[4]), abs(r[3]-r[5])))]+=1
    for p in g['plays']:
        allp[(p[1], p[2], p[3], p[4])]+=1
        if p[4]=='shield': sh[p[1]]+=1; shn+=1
print('TOP REJECTS card src x0 y0 -> x y: n')
for k,v in c.most_common(18): print(k, v)
print('move distance by source (cells, chebyshev)', sorted(mv.items()))
print('shield plays by card', dict(sh), 'games', len(G))
print('TOP PLAYS')
for k,v in allp.most_common(14): print(k, v)
