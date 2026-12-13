"""ab_ runs (2026-12-07) = bsd_run.py with ab_ checkpoints and the policy's own hero abilities behind --abl (default off).

  python ab_run.py --name N --opp trainer|pool|self|vs --card CK [--card1 CK1] --deck0 D|H|<id> [--deck1 D|H|<id>]
                   [--mode greedy|sample] [--swap] [--abl off|on] [--abl1 off|on] [--abl_mode hazard|thresh]
                   [--abl_bias B] --games G --seed0 S [--envs E --outdir DIR]

Deck set D = out/bsd/bsd_decks.json (10 decks, level 11); "H" = uniform over the D decks that have an ability card.
--abl on: the learner (CK, an ab_ checkpoint) taps its ability slots (ab_policy.ABBatchPolicy); --abl1 the same for
CK1 (self / vs).  Off (default) = no ability is ever tapped.  Games run through ab_harness with ab=True whenever a seat
uses an ab_ checkpoint (requests carry the human-visible extras); with two plain BS checkpoints ab=False, which is
bsh_harness / bs_harness unchanged.  Sample mode writes bs_decisions.npz (+ ab_looks.npz) like bsd_run.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import simcore as sc            # noqa: E402
import ab_harness as AH         # noqa: E402
import policy_batch as PB       # noqa: E402
from bs_policy import SeatRouter   # noqa: E402
from ab_policy import ABBatchPolicy   # noqa: E402
from ck_run_cfg import resolve, TIMING            # noqa: E402

DECKS = json.load(open(HERE / "out" / "bsd" / "bsd_decks.json"))["decks"]
HERO_IDS = [k for k, d in enumerate(DECKS) if any(int(f) & 2 for f in d["flags"]) or
            any(c in ("ArcherQueen", "GoldenKnight", "SkeletonKing", "MightyMiner", "Monk", "LittlePrince") for c in d["cf"])]


def pick(spec, seed, stream):
  if spec == "D":
    return int(np.random.default_rng([int(seed), stream]).integers(len(DECKS)))
  if spec == "H":
    return HERO_IDS[int(np.random.default_rng([int(seed), stream]).integers(len(HERO_IDS)))]
  return int(spec)


def is_ab(path):
  return "ab" in torch.load(path, map_location="cpu", weights_only=False)


def main():
  p = argparse.ArgumentParser(allow_abbrev=False)
  p.add_argument("--name", required=True)
  p.add_argument("--opp", required=True, choices=["trainer", "pool", "self", "vs"])
  p.add_argument("--card", required=True)
  p.add_argument("--card1", default="pre_v3")
  p.add_argument("--deck0", default="D")
  p.add_argument("--deck1", default="D")
  p.add_argument("--mode", default="greedy", choices=["greedy", "sample"])
  p.add_argument("--swap", action="store_true")
  p.add_argument("--abl", default="off", choices=["off", "on"])
  p.add_argument("--abl1", default="off", choices=["off", "on"])
  p.add_argument("--abl_mode", default="hazard", choices=["hazard", "thresh"])
  p.add_argument("--abl_tau", type=float, default=0.5)
  p.add_argument("--abl_bias", type=float, default=None, help="override the checkpoint's ability logit offset")
  p.add_argument("--tau", type=float, default=0.055)
  p.add_argument("--tau_lo", type=float, default=0.035)
  p.add_argument("--tau_hi", type=float, default=0.085)
  p.add_argument("--temp", type=float, default=1.0)
  p.add_argument("--lock", type=float, default=1.0)
  p.add_argument("--opp_info", default="perfect")
  p.add_argument("--r_troop", type=float, default=0.6)
  p.add_argument("--games", type=int, required=True)
  p.add_argument("--seed0", type=int, required=True)
  p.add_argument("--envs", type=int, default=128)
  p.add_argument("--threads", type=int, default=2)
  p.add_argument("--device", default="cuda")
  p.add_argument("--outdir", default=str(HERE / "out" / "ab"))
  a = p.parse_args()
  assert a.seed0 + a.games <= 500000, "seeds >= 500000 are reserved"
  assert not (a.swap and a.mode == "sample")
  out = Path(a.outdir) / (a.name + "__" + a.opp)
  if (out / "meta.json").is_file():
    print("skip (done):", out)
    return
  n = a.games
  seeds = [a.seed0 + g for g in range(n)]
  d0 = [pick(a.deck0, s, 5151) for s in seeds]
  d1 = [pick(a.deck1, s, 5252) for s in seeds]
  live = sc.LiveParams(lock_mean=a.lock, r_troop=a.r_troop, opp_info=a.opp_info)
  arm = {"name": a.name, "tau": a.tau, "shield": False, "shield_opts": None, "live": live, "legal": "mask",
         "trainer": "v3", "log_ticks": False, "strict": False, "shield_variant": "none"}
  ck0 = resolve(a.card)
  akw = dict(abl_mode=a.abl_mode, abl_tau=a.abl_tau, abl_bias=a.abl_bias, look_dt=live.look_dt)
  learner = ABBatchPolicy(ck0, TIMING, a.device, mode=a.mode, seed0=a.seed0, temp=a.temp, tau_lo=a.tau_lo,
                          tau_hi=a.tau_hi, log=a.mode == "sample", abilities=a.abl == "on", **akw)
  use_ab = learner.is_ab
  if a.swap:
    d0, d1 = d1, d0
  deck0 = [DECKS[k]["cf"] for k in d0]
  slots0 = [DECKS[k]["flags"] for k in d0]
  kw = dict(n_envs=a.envs, threads=a.threads, device=a.device, levels="11", deck0=deck0, slots0=slots0)
  if a.opp == "trainer":
    pol = SeatRouter({0: learner}, None)
    meta = AH.run(arm, n, a.seed0, out, opp="trainer", decks1=[list(sc.BEATDOWN_CF)] * n, slots1=[[0] * 8] * n,
                  policy=pol, ab=use_ab, **kw)
  elif a.opp == "pool":
    import run_pool
    decks, slots, tags, _ = run_pool.draw_decks(n, a.seed0, "tune")
    pol = SeatRouter({0: learner}, PB.BatchPolicy(resolve("pre_v3"), TIMING, device=a.device))
    meta = AH.run(arm, n, a.seed0, out, opp="model", opp_cfg=run_pool.free_cfg(), decks1=decks, slots1=slots,
                  game_tags=tags, policy=pol, ab=use_ab, **kw)
  else:
    ck1 = resolve(a.card1)
    other = ABBatchPolicy(ck1, TIMING, a.device, mode="greedy", seed0=a.seed0, abilities=a.abl1 == "on", **akw)
    use_ab = use_ab or other.is_ab
    pol = SeatRouter({0: other, 1: learner} if a.swap else {0: learner, 1: other}, None)
    cfg1 = {"tau": a.tau, "shield": False, "live": live, "legal": "mask", "strict": False}
    meta = AH.run(arm, n, a.seed0, out, opp="model", opp_cfg=cfg1, decks1=[DECKS[k]["cf"] for k in d1],
                  slots1=[DECKS[k]["flags"] for k in d1], policy=pol, ab=use_ab, **kw)
  used = {s: [d0[g], d1[g]] for g, s in enumerate(seeds)}
  if a.swap:
    used = {s: [d1[g], d0[g]] for g, s in enumerate(seeds)}   # always [learner deck, opponent deck]
  (out / "bsd_decks_used.json").write_text(json.dumps(used))
  info = {"card": str(ck0), "card1": str(resolve(a.card1)), "swap": a.swap, "mode": a.mode, "lock": a.lock, "tau": a.tau,
          "deck0": a.deck0, "deck1": a.deck1, "opp": a.opp, "abl": a.abl, "abl1": a.abl1, "abl_mode": a.abl_mode,
          "abl_tau": a.abl_tau, "abl_bias": a.abl_bias, "ab_harness": use_ab}
  (out / "ab_run.json").write_text(json.dumps(info))
  (out / "bsd_run.json").write_text(json.dumps(info))
  if a.mode == "sample":
    k = learner.save_log(out / "bs_decisions.npz")
    (out / "si_tau.json").write_text(json.dumps({"tau": learner.taus}))
    print("ab saved", k, "decisions", flush=True)


if __name__ == "__main__":
  main()
