"""One model against the ghost pool (gh_, 2026-12-07).  No phone handicaps by default (as bsd_run.py): lock 1.0 s,
opponent plays perfect, crforge mask, everything level 11.

  python gh_run.py --name pre_v3_t080 --card pre_v3 --tau 0.08 --deck hog26 --ghosts 200 --reps 2 --seed0 S
                   [--envs 64 --threads 2 --device cuda --cut replay_end --slack 40 --snap 1 --outdir out/gh]

--seed0 is required (no default): game g = ghost e x reps + r uses crforge seed seed0 + g; pair runs only when seed0,
reps and the pool are the same.  --ghosts N takes the first N entries of out/gh/pool_<deck>.jsonl (fixed order).
Output: <outdir>/<name>__ghost_<deck>/{games.jsonl, meta.json, gh_run.json}; a finished run (meta.json) is skipped."""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import simcore as sc            # noqa: E402


def our_deck(name):
  if name == "hog26":
    return list(sc.HOG26_CF), [0] * 8
  D = json.load(open(HERE / "out" / "bsd" / "bsd_decks.json"))["decks"]
  for d in D:
    if d["name"] == name:
      return list(d["cf"]), list(d["flags"])
  raise SystemExit(f"deck {name!r} not in out/bsd/bsd_decks.json")


def main():
  p = argparse.ArgumentParser(allow_abbrev=False)
  p.add_argument("--name", required=True)
  p.add_argument("--card", required=True, help="checkpoint name for ck_run_cfg.resolve (e.g. pre_v3, si_r20)")
  p.add_argument("--tau", type=float, required=True)
  p.add_argument("--deck", default="hog26")
  p.add_argument("--pool", default=None, help="default <outdir>/pool_<deck>.jsonl")
  p.add_argument("--ghosts", type=int, required=True)
  p.add_argument("--reps", type=int, default=2)
  p.add_argument("--seed0", type=int, required=True)
  p.add_argument("--lock", type=float, default=1.0)
  p.add_argument("--opp_info", default="perfect", choices=["perfect", "noisy", "none"])
  p.add_argument("--r_troop", type=float, default=0.6)
  p.add_argument("--cut", default="replay_end", choices=["replay_end", "last_play", "none"])
  p.add_argument("--cut_pad", type=float, default=3.0, help="s added to the last event when the replay end is unknown")
  p.add_argument("--slack", type=int, default=40, help="ticks a due ghost play may wait before it is dropped")
  p.add_argument("--snap", type=int, default=1, help="tiles a closed ghost cell may be moved (same lane); 0 = never")
  p.add_argument("--allow_unvalidated", action="store_true")
  p.add_argument("--envs", type=int, default=64)
  p.add_argument("--threads", type=int, default=2)
  p.add_argument("--device", default="cuda")
  p.add_argument("--outdir", default=str(HERE / "out" / "gh"))
  a = p.parse_args()
  out = Path(a.outdir) / f"{a.name}__ghost_{a.deck}"
  if (out / "meta.json").is_file():
    print("skip (done):", out)
    return
  pool = Path(a.pool) if a.pool else Path(a.outdir) / f"pool_{a.deck}.jsonl"
  entries = [json.loads(l) for l in open(pool)]
  if not a.allow_unvalidated and not all(e.get("validated") for e in entries):
    raise SystemExit("pool not validated: run gh_pool.py --deck %s --validate (or pass --allow_unvalidated)" % a.deck)
  if a.ghosts > len(entries):
    raise SystemExit(f"--ghosts {a.ghosts} > pool size {len(entries)}")
  entries = entries[: a.ghosts]
  import gh_harness as GH
  from bs_policy import BSBatchPolicy, SeatRouter
  from ck_run_cfg import resolve, TIMING
  deck0, slots0 = our_deck(a.deck)
  live = sc.LiveParams(lock_mean=a.lock, r_troop=a.r_troop, opp_info=a.opp_info)
  arm = {"name": a.name, "tau": a.tau, "shield": False, "shield_opts": None, "live": live, "legal": "mask",
         "log_ticks": False, "strict": False, "shield_variant": "none"}
  learner = BSBatchPolicy(resolve(a.card), TIMING, a.device, mode="greedy")
  pol = SeatRouter({0: learner}, None)
  out.mkdir(parents=True, exist_ok=True)
  (out / "gh_run.json").write_text(json.dumps({"card": str(resolve(a.card)), "timing": str(TIMING), "tau": a.tau,
                                               "deck": a.deck, "pool": str(pool), "ghosts": a.ghosts, "reps": a.reps,
                                               "seed0": a.seed0, "lock": a.lock, "opp_info": a.opp_info,
                                               "cut": a.cut, "slack": a.slack, "snap": a.snap}))
  meta = GH.run(arm, entries, a.reps, a.seed0, out, pol, deck0, slots0, n_envs=a.envs, threads=a.threads,
                cut_mode=a.cut, cut_pad_s=a.cut_pad, slack_ticks=a.slack, snap=a.snap)
  print(json.dumps(meta))


if __name__ == "__main__":
  main()
