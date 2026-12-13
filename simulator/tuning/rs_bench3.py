"""rs: break decide_batch time into parts. NEW file."""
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
dev = sys.argv[1]
pol = RS.RSPolicy(FR.resolve("pre_v3"), FR.TIMING, dev, mode="greedy")
h = PB.History()
rng = np.random.default_rng(0)
cards = ["hog-rider", "musketeer", "cannon", "ice-golem", "ice-spirit", "skeletons", "fireball", "the-log"]
for i in range(30):
    h.add(5 + 3 * i, i % 2, cards[i % 8], int(rng.integers(18)), int(rng.integers(17, 32)))
sync = (lambda: torch.cuda.synchronize()) if dev == "cuda" else (lambda: None)
print("params card %.2fM timing %.2fM" % (sum(p.numel() for p in pol.pol.card_model.parameters()) / 1e6, sum(p.numel() for p in pol.pol.timing_model.parameters()) / 1e6))
for n in (32, 128, 512):
    T = np.zeros(5)
    for rep in range(6):
        t = [time.time()]
        S = []
        for _ in range(n):
            pol.pol.events = h.events
            S.append(pol.pol.sample(95.0, cards[:4], cards[4], 7))
        t.append(time.time())
        A = PB.tensorize(S, pol.pol.vocab); t.append(time.time())
        b = {k: torch.as_tensor(v).to(pol.dev) for k, v in A.items()}
        b["nlab"] = torch.zeros(n, dtype=torch.long, device=pol.dev); b["tbin"] = b["nlab"]; sync(); t.append(time.time())
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=len(sys.argv) > 2):
            tm = pol.pol.timing_model
            pp = tm.probs(tm(b)[0])[:, 0].float().cpu().numpy(); t.append(time.time())
            logits, lp = pol.pol.card_model.all_placements(b)
            x = logits.softmax(-1).float().cpu().numpy(); y = lp.float().exp().cpu().numpy(); t.append(time.time())
        if rep:
            T += np.diff(t)
    T /= 5
    print("n %d ms: sample %.1f tensorize %.1f to_dev %.1f timing %.1f card %.1f" % ((n,) + tuple(T[:5] * 1e3)), flush=True)
print("RS_BENCH2_DONE")
