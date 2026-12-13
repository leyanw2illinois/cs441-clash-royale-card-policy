"""5e extra: seat-bias check of random-vs-random results, and single-env decision cost."""
import sys, os, time; sys.path.insert(0, os.path.dirname(__file__))
from common import *
import numpy as np
from crforge_env import VectorBattle
rng = np.random.default_rng(1)
def run(d0, d1, label, n=64, threads=8, dur=12):
    v = VectorBattle(n, threads, install=INSTALL, tables=TABLES)
    v.reset(list(range(5000, 5000 + n)), d0, d1)
    wi = v.schema.info['winner']; wi = int(np.ravel(wi)[0])
    w = {}; steps = 0; t0 = time.perf_counter()
    while time.perf_counter() - t0 < dur:
        r = rng.random(v.masks.shape, dtype=np.float32); r[v.masks == 0] = -1.0
        v.actions[:] = r.argmax(-1); v.step(); steps += 1
        for i in np.flatnonzero(v.dones):
            k = int(v.infos[i, wi]); w[k] = w.get(k, 0) + 1
    el = time.perf_counter() - t0
    print(label, 'n', n, 'threads', threads, 'winners(side:count)', w, 'ms/decision', round(1000 * el / steps, 3), flush=True)
    v.close()
run(BEATDOWN, HOG26, 'BEATDOWN(seat0) vs HOG(seat1)')
run(HOG26, HOG26, 'HOG vs HOG')
run(BEATDOWN, BEATDOWN, 'BEATDOWN vs BEATDOWN')
run(HOG26, BEATDOWN, 'single env HOG vs BEATDOWN', n=1, threads=1, dur=8)
