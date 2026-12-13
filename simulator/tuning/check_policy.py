"""decide_batch == EventPolicyLive.decide on random live-like states (evt python, GPU or CPU)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness                                                             # noqa: E402,F401  (paths)
import numpy as np                                                         # noqa: E402
import simcore as sc                                                       # noqa: E402
from policy_batch import History                                           # noqa: E402

OPP = ["giant", "balloon", "night-witch", "dark-prince", "firecracker", "electro-wizard", "bats", "arrows"]


def random_reqs(n, rng, tau):
  deck = list(sc.CARD_CF2K[c] for c in sc.HOG26_CF)
  reqs = []
  for _ in range(n):
    h = History()
    t = float(rng.uniform(5, 170))
    for _k in range(int(rng.integers(0, 30))):
      who = int(rng.integers(0, 2))
      card = deck[int(rng.integers(0, 8))] if who == 0 else OPP[int(rng.integers(0, 8))]
      h.add(float(rng.uniform(0, t)), who, card, int(rng.integers(0, 18)), int(rng.integers(0, 32)))
    perm = rng.permutation(8)
    reqs.append({"hist": h, "t": t, "hand": [deck[i] for i in perm[:4]], "next": deck[perm[4]],
                 "elixir": int(rng.integers(0, 11)), "tau": tau, "legal": sc.bot_legal})
  return reqs


def main():
  dev = sys.argv[1] if len(sys.argv) > 1 else "cuda"
  pol = harness.load_arm_policy(dev)
  rng = np.random.default_rng(0)
  worst = pol.check_equal(random_reqs(200, rng, 0.1256))
  print("decide_batch vs decide: max abs diff", worst)
  for n in (1, 8, 32, 64):
    reqs = random_reqs(n, rng, 0.1256)
    pol.decide_batch(reqs)
    t0 = time.time()
    for _ in range(10):
      pol.decide_batch(reqs)
    print(f"batch {n}: {1000 * (time.time() - t0) / 10:.1f} ms per call")


if __name__ == "__main__":
  main()
