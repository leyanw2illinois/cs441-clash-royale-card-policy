"""Multi-deck runs (agent E, 2026-12-07): deck set D = out/bsd/bsd_decks.json, everything level 11, no phone handicaps.

  python bsd_run.py --name N --opp trainer|pool|self|vs --card CK [--card1 CK1] --deck0 D|<id> [--deck1 D|<id>]
                    [--mode greedy|sample] [--swap] --games G --seed0 S [--envs E --outdir out/bsd/...]

Learner = CK.  deck0 "D" = uniform draw from D per game (rng [seed, 5151]); deck1 likewise ([seed, 5252]).
trainer: scripted trainer v3 with its deck.  pool: greedy pre_v3 (unconstrained) with a pool TUNE deck (run_pool.draw_decks).
self / vs: CK1 greedy with deck1 under the SAME settings as the learner (lock, opp_info perfect, tau, crforge mask).
--swap (vs / self, greedy only): the learner sits in seat 1 and CK1 in seat 0 (seat balancing); games.jsonl stays in
seat-0 terms, bsd_run.json records swap so analyses flip it.  Writes bsd_decks_used.json (seed -> [deck0, deck1]).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import simcore as sc            # noqa: E402
import bs_harness as BH         # noqa: E402
import policy_batch as PB       # noqa: E402
from bs_policy import BSBatchPolicy, SeatRouter   # noqa: E402
from ck_run_cfg import resolve, TIMING            # noqa: E402

DECKS = json.load(open(HERE / "out" / "bsd" / "bsd_decks.json"))["decks"]


def pick(spec, seed, stream):
  if spec == "D":
    return int(np.random.default_rng([int(seed), stream]).integers(len(DECKS)))
  return int(spec)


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
  p.add_argument("--outdir", default=str(HERE / "out" / "bsd"))
  p.add_argument("--abilities", default="off", choices=["off", "all", "seat0", "seat1"],
                 help="rule-based hero/champion abilities (bsh_rules.py) for these model seats; off = bs_harness unchanged")
  p.add_argument("--force_bsh", action="store_true", help="use bsh_harness even with abilities off (identity check)")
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
  learner = BSBatchPolicy(resolve(a.card), TIMING, a.device, mode=a.mode, seed0=a.seed0, temp=a.temp, tau_lo=a.tau_lo,
                          tau_hi=a.tau_hi, log=a.mode == "sample")
  if a.swap:                       # seat 0 = CK1 with deck1's role played by the learner's deck choice
    d0, d1 = d1, d0
  deck0 = [DECKS[k]["cf"] for k in d0]
  slots0 = [DECKS[k]["flags"] for k in d0]
  global BH
  if a.abilities != "off" or a.force_bsh:
    import bsh_harness as BH
    import bsh_rules
    bsh_rules.write_table()
    if a.abilities != "off":
      from crforge_env import VectorBattle
      v1 = VectorBattle(1, 1, install=str(BH.INSTALL), tables=str(BH.TABLES))
      seats = {"all": (0, 1), "seat0": (0,), "seat1": (1,)}[a.abilities]
      rule = bsh_rules.AbilityRule(v1.schema, list(v1.vocabulary), seats=seats)
  kw = dict(n_envs=a.envs, threads=a.threads, device=a.device, levels="11", deck0=deck0, slots0=slots0)
  if a.abilities != "off":
    kw["abilities"] = rule
  if a.opp == "trainer":
    pol = SeatRouter({0: learner}, None)
    meta = BH.run(arm, n, a.seed0, out, opp="trainer", decks1=[list(sc.BEATDOWN_CF)] * n, slots1=[[0] * 8] * n,
                  policy=pol, **kw)
  elif a.opp == "pool":
    import run_pool
    decks, slots, tags, _ = run_pool.draw_decks(n, a.seed0, "tune")
    pol = SeatRouter({0: learner}, PB.BatchPolicy(resolve("pre_v3"), TIMING, device=a.device))
    meta = BH.run(arm, n, a.seed0, out, opp="model", opp_cfg=run_pool.free_cfg(), decks1=decks, slots1=slots,
                  game_tags=tags, policy=pol, **kw)
  else:
    other = BSBatchPolicy(resolve(a.card1), TIMING, a.device, mode="greedy")
    pol = SeatRouter({0: other, 1: learner} if a.swap else {0: learner, 1: other}, None)
    cfg1 = {"tau": a.tau, "shield": False, "live": live, "legal": "mask", "strict": False}
    meta = BH.run(arm, n, a.seed0, out, opp="model", opp_cfg=cfg1, decks1=[DECKS[k]["cf"] for k in d1],
                  slots1=[DECKS[k]["flags"] for k in d1], policy=pol, **kw)
  used = {s: [d0[g], d1[g]] for g, s in enumerate(seeds)}
  if a.swap:
    used = {s: [d1[g], d0[g]] for g, s in enumerate(seeds)}   # always [learner deck, opponent deck]
  (out / "bsd_decks_used.json").write_text(json.dumps(used))
  (out / "bsd_run.json").write_text(json.dumps({"card": str(resolve(a.card)), "card1": str(resolve(a.card1)),
                                                "swap": a.swap, "mode": a.mode, "lock": a.lock, "tau": a.tau,
                                                "deck0": a.deck0, "deck1": a.deck1, "opp": a.opp, "abilities": a.abilities}))
  if a.mode == "sample":
    k = learner.save_log(out / "bs_decisions.npz")
    (out / "si_tau.json").write_text(json.dumps({"tau": learner.taus}))
    print("bs saved", k, "decisions", flush=True)


if __name__ == "__main__":
  main()
