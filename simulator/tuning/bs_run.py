"""Runs for the board-state work (agent E, 2026-12-07), no phone handicaps except the frozen timing head's tau:

  python bs_run.py --name N --opp trainer|pool|self --card CK [--card1 CK1] [--mode greedy|sample] [--tau 0.055]
                   [--lock 1.0] [--opp_info perfect] --games G --seed0 S [--envs E --threads 2 --outdir out/bs]

Seat 0: CK (plain EventPolicy or BS checkpoint; name in event_policy/out or a path), legal = crforge mask, opponent
plays known exactly (opp_info perfect), lock --lock.  Opponents: trainer v3 (levels as before), the pool TUNE split
(greedy pre_v3, unconstrained, level 11), or self = Hog 2.6 mirror played greedily by CK1 under the same settings as
seat 0 (tau --tau), level 11.  --mode sample: exploration + bs_decisions.npz (see bs_policy.py).  Uses bs_harness.py.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import simcore as sc            # noqa: E402
import bs_harness as BH         # noqa: E402
import policy_batch as PB       # noqa: E402
from bs_policy import BSBatchPolicy, SeatRouter   # noqa: E402
from ck_run_cfg import resolve, TIMING            # noqa: E402


def main():
  p = argparse.ArgumentParser(allow_abbrev=False)
  p.add_argument("--name", required=True)
  p.add_argument("--opp", required=True, choices=["trainer", "pool", "self"])
  p.add_argument("--card", required=True)
  p.add_argument("--card1", default="")
  p.add_argument("--mode", default="greedy", choices=["greedy", "sample"])
  p.add_argument("--tau", type=float, default=0.055)
  p.add_argument("--tau_lo", type=float, default=0.035)
  p.add_argument("--tau_hi", type=float, default=0.085)
  p.add_argument("--temp", type=float, default=1.0)
  p.add_argument("--lock", type=float, default=1.0)
  p.add_argument("--r_troop", type=float, default=0.6)
  p.add_argument("--opp_info", default="perfect", choices=["noisy", "perfect", "none"])
  p.add_argument("--games", type=int, required=True)
  p.add_argument("--seed0", type=int, required=True)
  p.add_argument("--envs", type=int, default=128)
  p.add_argument("--threads", type=int, default=2)
  p.add_argument("--device", default="cuda")
  p.add_argument("--plain_ref", action="store_true", help="seat 0 = policy_batch.BatchPolicy (decode check)")
  p.add_argument("--outdir", default=str(HERE / "out" / "bs"))
  a = p.parse_args()
  assert a.seed0 + a.games <= 500000, "seeds >= 500000 are reserved"
  out = Path(a.outdir) / (a.name + "__" + a.opp)
  if (out / "meta.json").is_file():
    print("skip (done):", out)
    return
  live = sc.LiveParams(lock_mean=a.lock, r_troop=a.r_troop, opp_info=a.opp_info)
  arm = {"name": a.name, "tau": a.tau, "shield": False, "shield_opts": None, "live": live, "legal": "mask",
         "trainer": "v3", "log_ticks": False, "strict": False, "shield_variant": "none"}
  card = resolve(a.card)
  ours = BSBatchPolicy(card, TIMING, a.device, mode=a.mode, seed0=a.seed0, temp=a.temp, tau_lo=a.tau_lo,
                       tau_hi=a.tau_hi, log=a.mode == "sample")
  if a.plain_ref:
    assert a.mode == "greedy"
    ours = PB.BatchPolicy(card, TIMING, device=a.device)
  info = {"card": str(card), "card1": "", "mode": a.mode, "lock": a.lock, "opp_info": a.opp_info, "legal": "mask",
          "tau": a.tau, "tau_range": [a.tau_lo, a.tau_hi] if a.mode == "sample" else None, "temp": a.temp}
  if a.opp == "trainer":
    pol = SeatRouter({0: ours}, None)
    meta = BH.run(arm, a.games, a.seed0, out, n_envs=a.envs, threads=a.threads, device=a.device, opp="trainer",
                  levels="phone", policy=pol)
  elif a.opp == "pool":
    import run_pool
    decks, slots, tags, n_ok = run_pool.draw_decks(a.games, a.seed0, "tune")
    pol = SeatRouter({0: ours}, PB.BatchPolicy(resolve("pre_v3"), TIMING, device=a.device))
    meta = BH.run(arm, a.games, a.seed0, out, n_envs=a.envs, threads=a.threads, device=a.device, opp="model",
                  opp_cfg=run_pool.free_cfg(), levels="11", decks1=decks, slots1=slots, game_tags=tags, policy=pol)
  else:
    card1 = resolve(a.card1)
    info["card1"] = str(card1)
    them = BSBatchPolicy(card1, TIMING, a.device, mode="greedy")
    pol = SeatRouter({0: ours, 1: them}, None)
    cfg1 = {"tau": a.tau, "shield": False, "live": live, "legal": "mask", "strict": False}
    meta = BH.run(arm, a.games, a.seed0, out, n_envs=a.envs, threads=a.threads, device=a.device, opp="model",
                  opp_cfg=cfg1, levels="11", decks1=list(sc.HOG26_CF), policy=pol)
  (out / "bs_run.json").write_text(json.dumps(info))
  if a.mode == "sample":
    n = ours.save_log(out / "bs_decisions.npz")
    (out / "si_tau.json").write_text(json.dumps({"card": str(card), "temp": a.temp, "tau": ours.taus}))
    print("bs saved", n, "decisions", flush=True)
  import torch
  if torch.cuda.is_available():
    print("cuda max reserved MiB", round(torch.cuda.max_memory_reserved() / 2**20), flush=True)


if __name__ == "__main__":
  main()
