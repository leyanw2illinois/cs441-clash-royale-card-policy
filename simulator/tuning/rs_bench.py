"""rs (2026-12-09): time RSPolicy.decide_batch vs batch size (row building vs forward). NEW file."""
import sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flt_run as FR
import torch
import numpy as np
import policy_batch as PB
import rs_search as RS
torch.set_num_threads(1)
pol = RS.RSPolicy(FR.resolve("pre_v3"), FR.TIMING, sys.argv[1] if len(sys.argv) > 1 else "cuda", mode="greedy")
h = PB.History()
rng = np.random.default_rng(0)
cards = ["hog-rider", "musketeer", "cannon", "ice-golem", "ice-spirit", "skeletons", "fireball", "the-log"]
for i in range(30):
    h.add(5 + 3 * i, i % 2, cards[i % 8], int(rng.integers(18)), int(rng.integers(17, 32)))
def req():
    return {"hist": h, "t": 95.0, "hand": cards[:4], "next": cards[4], "elixir": 7, "tau": 0.0, "legal": None}
for n in (1, 8, 32, 128, 512):
    R = [req() for _ in range(n)]
    pol.decide_batch(R)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time(); reps = max(2, 200 // n)
    for _ in range(reps):
        pol.decide_batch(R)
    dt = (time.time() - t0) / reps
    t1 = time.time()
    for _ in range(reps):
        for r in R:
            pol.pol.events = h.events
            pol.pol.sample(r["t"], r["hand"], r["next"], r["elixir"])
    ds = (time.time() - t1) / reps
    print("n %4d: decide_batch %.1f ms (%.2f ms/row), of which sample() %.1f ms" % (n, dt * 1e3, dt * 1e3 / n, ds * 1e3), flush=True)
print("RS_BENCH_DONE")
