import json, numpy as np
from pathlib import Path
E = Path(__file__).resolve().parent
S = []
for k in range(10):
    s = []
    for flip in (0, 1):
        for line in open(E / f"va_d{k}.s{flip}__vs" / "games.jsonl"):
            g = json.loads(line)
            if g.get("fault"): continue
            w = g["winner"]; me = 1 if flip else 0
            s.append(1.0 if w == me else (0.0 if w in (0, 1) else 0.5))
    S.append(np.array(s))
rng = np.random.default_rng(20261208)
B = np.stack([[rng.choice(s, len(s)).mean() for s in S] for _ in range(10000)])
def rep(nm, idx):
    m = np.mean([S[i].mean() for i in idx]); b = B[:, idx].mean(1)
    print(nm, "n", sum(len(S[i]) for i in idx), "mean %.4f CI [%.4f, %.4f]" % (m, *np.percentile(b, [2.5, 97.5])))
rep("PRIMARY all 10 decks", list(range(10)))
rep("SECONDARY a: 9 decks without hog26", list(range(1, 10)))
rep("SECONDARY b: hog26", [0])
