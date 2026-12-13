import json, sys, collections
for d in sys.argv[1:]:
    C = collections.Counter()
    for line in open(d + '/games.jsonl'):
        g = json.loads(line)
        for s, k in ((0, 'plays'), (1, 'opp_plays')):
            for p in g[k]:
                if p[1] == 'hog-rider': C[(s, p[3])] += 1
    print(d.split('/')[-1], sorted(C.items()))
