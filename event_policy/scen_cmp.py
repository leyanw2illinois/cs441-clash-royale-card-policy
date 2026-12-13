import numpy as np, collections
from data import *
D = build_decisions(load_battles())
S = np.load("out/main_cv.npz", allow_pickle=True); Bg = np.load("out/pre_v3_zeroshot.npz", allow_pickle=True)
ps = {int(i): k for k, i in enumerate(S["idx"])}; pb = {int(i): k for k, i in enumerate(Bg["idx"])}
def trig(d):
    opp = [h for h in d["hist"] if h[1] == 1]; own = [h for h in d["hist"] if h[1] == 0]
    if not opp: return None
    o = opp[-1]
    return None if (own and own[-1][0] > o[0]) or d["t"] - o[0] > 8 else o
scen = [("hogBridge", lambda o: o[2] == "hog-rider" and 12 <= o[5] <= 16, "cannon"),
        ("barrel", lambda o: o[2] == "goblin-barrel", "the-log"),
        ("balloon", lambda o: o[2] == "balloon", "cannon"),
        ("backTank", lambda o: o[2] in {"giant", "golem", "lava-hound", "electro-giant", "goblin-giant", "royal-giant"} and o[5] <= 3, "musketeer"),
        ("bridgeTank", lambda o: o[2] in {"giant", "royal-giant", "goblin-giant", "electro-giant"} and 12 <= o[5] <= 16, "cannon"),
        ("miner", lambda o: o[2] == "miner" and o[5] >= 17, "skeletons"),
        ("swarm", lambda o: o[2] in {"skeleton-army", "goblin-gang"}, "the-log"),
        ("anyReact", lambda o: True, None)]
print("scenario n | card match small big | card+place small big | canonical card when in hand  expert small big")
for name, f, card in scen:
    I = [i for i, d in enumerate(D) if d["is_hog26"] and i in ps and i in pb and trig(d) is not None and f(trig(d))]
    if len(I) < 20: print(name, len(I)); continue
    ms = np.mean([S["m_card_top1"][ps[i]] for i in I]); mb = np.mean([Bg["m_card_top1"][pb[i]] for i in I])
    js = np.mean([S["m_card_and_within1"][ps[i]] for i in I]); jb = np.mean([Bg["m_card_and_within1"][pb[i]] for i in I])
    line = f"{name} {len(I)} | {ms:.3f} {mb:.3f} | {js:.3f} {jb:.3f}"
    if card:
        J = [i for i in I if card in D[i]["hand"]]
        e = np.mean([D[i]["card"] == card for i in J])
        s = np.mean([D[i]["hand"][int(S["p_card"][ps[i]].argmax())] == card for i in J]); b = np.mean([D[i]["hand"][int(Bg["p_card"][pb[i]].argmax())] == card for i in J])
        line += f" | {card} n {len(J)}  {e:.2f} {s:.2f} {b:.2f}"
    print(line)
I = [i for i, d in enumerate(D) if d["is_hog26"] and i in ps and i in pb and trig(d) is None]
print("free", len(I), round(float(np.mean([S["m_card_top1"][ps[i]] for i in I])), 3), round(float(np.mean([Bg["m_card_top1"][pb[i]] for i in I])), 3), round(float(np.mean([S["m_card_and_within1"][ps[i]] for i in I])), 3), round(float(np.mean([Bg["m_card_and_within1"][pb[i]] for i in I])), 3))
