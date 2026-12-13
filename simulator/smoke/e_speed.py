"""5e: VectorBattle throughput, n=64, Hog 2.6 vs beatdown, random legal actions on both seats."""
import sys, os, time; sys.path.insert(0, os.path.dirname(__file__))
from common import *
import numpy as np
from crforge_env import VectorBattle
N = 64; DUR = float(sys.argv[1]) if len(sys.argv) > 1 else 20
rng = np.random.default_rng(0)
for threads in (1, 8, 16):
    v = VectorBattle(N, threads, install=INSTALL, tables=TABLES)
    v.reset(list(range(1000, 1000 + N)), HOG26, BEATDOWN)
    def policy():
        r = rng.random(v.masks.shape, dtype=np.float32)
        r[v.masks == 0] = -1.0
        v.actions[:] = r.argmax(-1)
    for _ in range(100): policy(); v.step()
    done = 0; steps = 0; tp = ts = 0.0; ill = nm = 0; w = {0: 0, 1: 0, 2: 0}
    t_end = time.perf_counter() + DUR; t0 = time.perf_counter()
    while time.perf_counter() < t_end:
        a = time.perf_counter(); policy(); b = time.perf_counter(); v.step(); c = time.perf_counter()
        tp += b - a; ts += c - b; steps += 1
        d = np.flatnonzero(v.dones)
        done += len(d)
        for i in d:
            w[int(v.infos[i, v.schema.info["winner"][0] if hasattr(v.schema.info["winner"], "__len__") else v.schema.info["winner"]])] = w.get(int(v.infos[i, v.schema.info["winner"][0] if hasattr(v.schema.info["winner"], "__len__") else v.schema.info["winner"]]), 0) + 1 if False else w.get(int(v.infos[i, v.schema.info["winner"][0] if hasattr(v.schema.info["winner"], "__len__") else v.schema.info["winner"]]), 0) + 1
    el = time.perf_counter() - t0
    print(f'threads={threads} n={N} wall={el:.1f}s steps={steps} battles={done} battles/s={done/el:.1f} '
          f'step_ms={1000*ts/steps:.2f} policy_ms={1000*tp/steps:.2f} per-decision(all 64 envs, both seats)_ms={1000*(ts+tp)/steps:.2f} '
          f'env-decisions/s={N*steps/el:.0f} game_ticks/s~{N*steps*5/el:.0f} winners={w} faults={v.fault_counts()} kinds={v.fault_kind_counts()}', flush=True)
    v.close()
