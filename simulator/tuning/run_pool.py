"""Step 6c / 6d: ladder-deck pool runs, everything at level 11.

Sanity checks (6c):
  python run_pool.py --mode mirror         --games 200   # unconstrained Hog 2.6 model vs the same model (expect ~50 %)
  python run_pool.py --mode scripted_trainer --games 200 # unconstrained model vs crforge ScriptedBot with the trainer deck
  python run_pool.py --mode scripted_hog   --games 200   # ... vs ScriptedBot with Hog 2.6
Pool arms on the TUNE split only (6d), same seeds and deck draws for every arm:
  python run_pool.py --mode pool --arm a --games 1000 --seed0 20000
Opponent in mirror / pool: the same event model in its own seat, no live constraints (look every 0.5 s, exact
information, tau 0.1256, cells = its own half except spells / miner / drill, crforge's mask as the final authority)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np                                                         # noqa: E402
import simcore as sc                                                       # noqa: E402
from run_arm import ARMS, TAU0                                             # noqa: E402

POOL_ARMS = ("a", "d", "e", "h", "i")


def free_cfg():
  return {"tau": TAU0, "shield": False, "live": sc.LiveParams.unconstrained(), "legal": "mask", "strict": False}


def draw_decks(n_games, seed0, split="tune"):
  V = json.load(open(HERE / "decks" / "deck_validation.json"))["decks"]
  ok = [e for e in V if e["status"] == "usable" and not e["not_in_vocab"] and e["split"] == split]
  w = np.array([e["count"] for e in ok], float)
  rng = np.random.default_rng([int(seed0), 777])
  pick = rng.choice(len(ok), size=n_games, p=w / w.sum())
  return ([ok[j]["cf"] for j in pick], [ok[j]["flags"] for j in pick],
          [{"deck": ok[j]["i"], "archetype": ok[j]["archetype"], "key": ok[j]["key"]} for j in pick], len(ok))


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--mode", required=True, choices=["mirror", "scripted_trainer", "scripted_hog", "pool"])
  p.add_argument("--arm", default="h", choices=sorted(ARMS))
  p.add_argument("--games", type=int, default=200)
  p.add_argument("--seed0", type=int, default=20000)
  p.add_argument("--envs", type=int, default=128)
  p.add_argument("--threads", type=int, default=6)
  p.add_argument("--device", default="cuda")
  p.add_argument("--out", default=str(HERE / "out"))
  a = p.parse_args()
  import harness
  out = Path(a.out)
  if a.mode == "pool":
    assert a.arm in POOL_ARMS, f"pool arms are {POOL_ARMS}"
    arm = dict(ARMS[a.arm], name=a.arm, strict=False)
    decks, slots, tags, n_ok = draw_decks(a.games, a.seed0)
    print(f"pool: {n_ok} usable tune decks, {a.games} draws", flush=True)
    meta = harness.run(arm, a.games, a.seed0, out / f"pool_{a.arm}", n_envs=a.envs, threads=a.threads, device=a.device,
                       opp="model", opp_cfg=free_cfg(), levels="11", decks1=decks, slots1=slots, game_tags=tags)
  else:
    arm = dict(free_cfg(), name="free")                      # both seats: the same unconstrained configuration
    if a.mode == "mirror":
      meta = harness.run(arm, a.games, a.seed0, out / "sanity_mirror", n_envs=min(a.envs, 64), threads=a.threads,
                         device=a.device, opp="model", opp_cfg=free_cfg(), levels="11", decks1=sc.HOG26_CF)
    else:
      deck = sc.BEATDOWN_CF if a.mode == "scripted_trainer" else sc.HOG26_CF
      meta = harness.run(arm, a.games, a.seed0, out / f"sanity_{a.mode}", n_envs=min(a.envs, 64), threads=a.threads,
                         device=a.device, opp="scripted", levels="11", decks1=deck)
  print(json.dumps(meta))


if __name__ == "__main__":
  main()
