"""2026-12-09: when does crforge close a hand slot whose cost is affordable (elixir - reserved)?  Both seats wait,
then seat 0 plays the cheapest open card every 40 ticks.  Prints the closed-but-affordable cases."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "katacr-reproduction" / "sim" / "tuning"))
import harness
import numpy as np
import simcore as sc
from crforge_env import LadderConfig, VectorBattle
v = VectorBattle(1, 1, install=str(harness.INSTALL), tables=str(harness.TABLES), config=LadderConfig(decision_ticks=1, max_ticks=8000))
s = v.schema
H = s.header
g = lambda o, k, i=0: int(o[np.ravel(H[k])[i]])
gs = lambda o, k: [int(o[i]) for i in np.ravel(H[k])]
v.reset([460000], list(sc.HOG26_CF), list(sc.HOG26_CF))
print("play_delay", s.play_delay_ticks)
bad = 0
for step in range(1600):
    o = v.observations[0, 0]; m = v.masks[0, 0]
    tick = g(o, "tick")
    el, res = g(o, "elixir") / 1e4, g(o, "elixir_reserved") / 1e4
    hand, cost, pend = gs(o, "hand_card"), gs(o, "hand_cost"), gs(o, "hand_pending")
    a = np.zeros((1, 2), np.int32)
    for sl in range(4):
        op = bool(m[1 + sl * 576: 1 + (sl + 1) * 576].any())
        if hand[sl] >= 0 and not pend[sl] and cost[sl] <= el - res + 1e-6 and not op:
            bad += 1
            if bad <= 12:
                print("closed", tick, sl, v.vocabulary[hand[sl]], cost[sl], round(el, 3), res, pend)
    if tick % 40 == 0 and tick > 0:
        opens = [sl for sl in range(4) if m[1 + sl * 576: 1 + (sl + 1) * 576].any()]
        if opens:
            sl = opens[0]; seg = m[1 + sl * 576: 1 + (sl + 1) * 576].reshape(32, 18)
            r, c = np.argwhere(seg)[0]
            a[0, 0] = s.play(sl, int(c), int(r))
    v.actions[:] = a
    v.step()
    if v.dones[0]:
        break
print("bad", bad, "ticks", tick)
