"""Phase 3 C: the whole tuning sweep, unattended and resumable (finished runs are skipped).

  nohup python -u pipeline.py --r_troop 0.95 --workers 4 > out/p3/pipeline.log 2>&1 &

C1  no shield, tau in {0.04, 0.06, 0.08, 0.10, 0.1256}: 400 games vs trainer v3 (phone levels) + 600 pool-tune games
    (level 11), paired seeds.  tau* = 0.08 unless another tau is clearly better (see choose_tau).
C2  shield variants S0-S6 at tau* (run_cfg.SHIELDS), same seeds.
C3  the top 3 by rank sum (trainer win rate, pool crowns for - against) + baseline t1256 + plain t080 on FRESH seeds:
    1,000 trainer + 1,000 pool-tune games at lock 4.0; the best of them also at lock 3.3 and 2.0.
C4  once: the best non-baseline configuration and the baseline on the HELD-OUT pool split, 1,000 games each.
C3s sensitivity: baseline, plain tau 0.08 and the top 1 against the trainer with r_troop 0.95 (fresh seeds).
Everything under live constraints (simcore.LiveParams defaults).  State: out/p3/pipeline_state.json."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_p3 as AP                                                    # noqa: E402

PY = sys.executable
TAUS = {"t040": 0.04, "t060": 0.06, "t080": 0.08, "t100": 0.10, "t1256": 0.1256}
SEEDS = {"c12": (30000, 40000), "c3": (50000, 60000), "c4": 70000}


def cmd(name, opp, tau, shield, games, seed0, r_troop, lock=4.0, split="tune", envs=None, threads=2, out=None):
  envs = envs or (128 if opp == "trainer" else (200 if games <= 600 else 250))
  log = out / "logs" / (f"{name}__{opp}" + ("_heldout" if split == "heldout" else "") + ".log")
  return (f"{PY} -u {HERE / 'run_cfg.py'} --name {name} --opp {opp} --tau {tau} --shield {shield} --lock {lock} "
          f"--r_troop {r_troop} --games {games} --seed0 {seed0} --split {split} --trainer v3 --envs {envs} "
          f"--threads {threads} --outdir {out} > {log} 2>&1")


def run_jobs(jobs, workers, out, tag):
  f = out / f"jobs_{tag}.txt"
  f.write_text("\n".join(jobs) + "\n")
  t0 = time.time()
  subprocess.run([PY, str(HERE / "jobq.py"), str(f), str(workers), str(out / "jobq.log")], check=True)
  print(f"[{tag}] {len(jobs)} jobs in {time.time() - t0:.0f}s", flush=True)


def choose_tau(R):
  """0.08 unless another tau has the best rank sum AND beats 0.08 on trainer win rate with a paired 95 % interval
  above zero AND is not worse on the pool crown difference (interval not below zero)."""
  best = R["rank"]["combined_rank_sum"][0]
  if best == "t080":
    return "t080", "t080 has the best rank sum"
  d_tr = R["paired"]["trainer"]["t080"][best]["win"]
  d_po = R["paired"]["pool"]["t080"][best]["crown_diff"]
  if (d_tr["ci95"][0] or 0) > 0 and (d_po["ci95"][1] or 0) >= 0:
    return best, f"{best} beats t080 on trainer win {d_tr} and is not worse on the pool {d_po}"
  return "t080", f"{best} has the best rank sum but is not clearly better than t080 (trainer win {d_tr}, pool {d_po})"


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--r_troop", type=float, default=0.6)
  p.add_argument("--workers", type=int, default=4)
  p.add_argument("--outdir", default=str(HERE / "out" / "p3"))
  p.add_argument("--games_c12", default="400,600")
  p.add_argument("--games_c3", default="1000,1000")
  p.add_argument("--stop_after", default="")
  a = p.parse_args()
  out = Path(a.outdir)
  (out / "logs").mkdir(parents=True, exist_ok=True)
  sp = out / "pipeline_state.json"
  S = json.load(open(sp)) if sp.is_file() else {}
  S["r_troop"] = a.r_troop
  save = lambda: sp.write_text(json.dumps(S, indent=1))
  gt, gp = (int(x) for x in a.games_c12.split(","))
  st, spool = SEEDS["c12"]
  r = a.r_troop
  # ---- C1
  jobs = []
  for n, tau in TAUS.items():
    jobs += [cmd(n, "pool", tau, "none", gp, spool, r, out=out), cmd(n, "trainer", tau, "none", gt, st, r, out=out)]
  run_jobs(jobs, a.workers, out, "C1")
  R1 = AP.run(out, list(TAUS), ["t1256", "t080"], "C1")
  S["tau_star"], S["tau_star_why"] = choose_tau(R1)
  save()
  print("C1 done; tau* =", S["tau_star"], "|", S["tau_star_why"], flush=True)
  if a.stop_after == "C1":
    return
  # ---- C2
  tau_s = TAUS[S["tau_star"]]
  shields = [f"S{k}" for k in range(7)]
  jobs = []
  for sname in shields:
    jobs += [cmd(sname, "pool", tau_s, sname, gp, spool, r, out=out), cmd(sname, "trainer", tau_s, sname, gt, st, r, out=out)]
  run_jobs(jobs, a.workers, out, "C2")
  cfgs = list(TAUS) + shields
  R12 = AP.run(out, cfgs, ["t1256", S["tau_star"]] + (["t080"] if S["tau_star"] != "t080" else []), "C12")
  cand = [c for c in R12["rank"]["combined_rank_sum"] if c not in ("t1256", "t080")]
  S["top3"] = cand[:3]
  S["c12_rank"] = R12["rank"]
  save()
  print("C2 done; top3 =", S["top3"], flush=True)
  if a.stop_after == "C2":
    return
  # ---- C3: fresh seeds
  g3t, g3p = (int(x) for x in a.games_c3.split(","))
  ft, fp = SEEDS["c3"]
  spec = {c: (TAUS[c], "none") if c in TAUS else (tau_s, c) for c in S["top3"] + ["t1256", "t080"]}
  jobs = []
  for c, (tau, sh) in spec.items():
    jobs += [cmd(c + "_f", "pool", tau, sh, g3p, fp, r, out=out), cmd(c + "_f", "trainer", tau, sh, g3t, ft, r, out=out)]
  run_jobs(jobs, a.workers, out, "C3")
  c3 = [c + "_f" for c in spec]
  R3 = AP.run(out, c3, ["t1256_f", "t080_f"], "C3")
  S["c3_rank"] = R3["rank"]
  S["top1"] = R3["rank"]["combined_rank_sum"][0]
  S["best_non_baseline"] = [c for c in R3["rank"]["combined_rank_sum"] if c != "t1256_f"][0]
  save()
  print("C3 done; top1 =", S["top1"], "best non-baseline =", S["best_non_baseline"], flush=True)
  if a.stop_after == "C3":
    return
  # ---- C3b: the top 1 at lock 3.3 and 2.0 (same fresh seeds)
  b = S["top1"][:-2]
  tau, sh = spec[b]
  jobs = []
  for lk, tag in ((3.3, "L33"), (2.0, "L20")):
    jobs += [cmd(f"{b}_f_{tag}", "pool", tau, sh, g3p, fp, r, lock=lk, out=out),
             cmd(f"{b}_f_{tag}", "trainer", tau, sh, g3t, ft, r, lock=lk, out=out)]
  # ---- C4: held-out, once
  bn = S["best_non_baseline"][:-2]
  tau_b, sh_b = spec[bn]
  jobs += [cmd(bn + "_h", "pool", tau_b, sh_b, 1000, SEEDS["c4"], r, split="heldout", out=out),
           cmd("t1256_h", "pool", TAUS["t1256"], "none", 1000, SEEDS["c4"], r, split="heldout", out=out)]
  # ---- sensitivity: the same fresh trainer seeds with the richer opponent-play feed of the phone's "looks" arms
  sens = list(dict.fromkeys(["t1256", "t080", b]))
  for c in sens:
    tau_c, sh_c = spec[c]
    jobs.append(cmd(c + "_f_r95", "trainer", tau_c, sh_c, g3t, ft, 0.95, out=out))
  run_jobs(jobs, a.workers, out, "C3b_C4")
  AP.run(out, [c + "_f_r95" for c in sens], ["t1256_f_r95"], "C3s", opps=("trainer",))
  AP.run(out, list(dict.fromkeys([S["top1"], f"{b}_f_L33", f"{b}_f_L20", "t1256_f"])),
         list(dict.fromkeys([S["top1"], "t1256_f"])), "C3b")
  AP.run(out, ["t1256_h", bn + "_h"], ["t1256_h"], "C4", heldout=True, opps=("pool",))
  S["done"] = True
  save()
  print("PIPELINE DONE", flush=True)


if __name__ == "__main__":
  main()
