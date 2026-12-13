"""rs (2026-12-09): probe crforge forks: cost per fork, determinism, raw simulation speed. NEW file."""
import sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bs_harness as BH
import simcore as sc
from crforge_env import LadderConfig, VectorBattle, ScriptedBot

N = int(sys.argv[1]) if len(sys.argv) > 1 else 16
TH = int(sys.argv[2]) if len(sys.argv) > 2 else 1
cfg = LadderConfig(decision_ticks=2, max_ticks=8000)
v = VectorBattle(N, TH, install=str(BH.INSTALL), tables=str(BH.TABLES), config=cfg)
R = VectorBattle(N, TH, install=str(BH.INSTALL), tables=str(BH.TABLES), config=cfg)
D = sc.HOG26_CF
v.reset([290000 + i for i in range(N)], D, D); R.reset([290100 + i for i in range(N)], D, D)
bot = ScriptedBot().bind(v)
rng = np.random.default_rng(0)
s = v.schema
TK = int(np.ravel(s.header["tick"])[0])
def acts(V):
    a = np.zeros((N, 2), np.int32)
    for i in range(N):
        for k in (0, 1):
            if rng.random() < 0.2:
                x = int(bot(V.observations[i, k], V.masks[i, k], rng))
                if 0 < x < s.first_ability:
                    a[i, k] = x
    return a
t0 = time.time(); tb = 0.0
for st in range(1200):
    a = acts(v)
    t1 = time.time(); v.step(a); tb += time.time() - t1
print("main: %d envs x 1200 steps (2400 ticks = 120 game s each): wall %.2fs, of which step %.2fs" % (N, time.time() - t0, tb))
print("sim speed: %.0f game-s per wall-s (step only, %d threads)" % (N * 120 / tb, TH))
print("ticks", v.observations[:4, 0, TK], "dones", int(np.sum(v.dones)))
# fork cost
tg = list(range(N))
t0 = time.time()
for r in range(20):
    R.fork_from(v, 0, -1, tg)
tf = (time.time() - t0) / (20 * N)
print("fork seat -1 (no reseed): %.3f ms per copy (batches of %d)" % (tf * 1e3, N))
t0 = time.time()
for r in range(20):
    R.fork_from(v, 0, 0, tg, shuffles=list(range(N)), seeds=list(range(1000, 1000 + N)))
print("fork seat 0 (shuffle+reseed): %.3f ms per copy" % ((time.time() - t0) / (20 * N) * 1e3))
# determinism: fork env 3 into all R targets with seat -1 and no reseed, step R and v with the same actions
R.fork_from(v, 3, -1, tg)
same0 = all(np.array_equal(R.observations[j], v.observations[3]) for j in range(N))
mism = 0
for st in range(300):
    a = acts(v)
    ar = np.repeat(a[3:4], N, axis=0)
    v.step(a); R.step(ar)
    for j in range(N):
        if not np.array_equal(R.observations[j], v.observations[3]):
            mism += 1
print("determinism: identical at fork", same0, "| mismatching (target, step) over 300 steps:", mism)
# reseeded forks diverge?
R.fork_from(v, 3, -1, tg, seeds=list(range(N)))
for st in range(100):
    R.step(np.zeros((N, 2), np.int32)); v.step(np.zeros((N, 2), np.int32))
d = [int(np.sum(R.observations[j] != v.observations[3])) for j in range(N)]
print("reseeded forks vs source after 100 waiting steps: differing ints", d[:8])
print("RS_PROBE_DONE")
