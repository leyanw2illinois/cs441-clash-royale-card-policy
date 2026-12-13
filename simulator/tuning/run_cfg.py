"""Phase 3: one configuration against the scripted trainer (phone levels) or the ladder-deck pool (level 11).

  python run_cfg.py --name t0080 --opp trainer --tau 0.08 --shield none --games 400 --seed0 30000
  python run_cfg.py --name S3 --opp pool --tau 0.08 --shield S3 --games 600 --seed0 40000 [--split tune|heldout]
Live constraints are the calibrated phase-3 defaults of simcore.LiveParams (lock 4.0 s unless --lock).
Output: <outdir>/<name>__<opp>[_heldout]/{games.jsonl, meta.json}; a finished run (meta.json present) is skipped."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import simcore as sc                                                       # noqa: E402

# ThreatShield constructor options of the shield variants (C2); "none" = no shield
SHIELDS = {
  "none": None,
  "S0": {},                                                            # the shield as built (after the placeable fix)
  "S1": {"min_value": 6.0, "tower_radius": 0.0},                       # acts only on a threat worth >= 6 elixir
  "S2": {"min_value": 9.0, "tower_radius": 0.0},                       # ... >= 9
  "S3": {"fill_in_only": True},                                        # acts only when the model says wait
  "S4": {"placement_only": True},                                      # model's card and timing, shield's cell
  "S5": {"min_value": 6.0, "tower_radius": 0.0, "fill_in_only": True},  # S1 + S3
  "S6": {"placement_only": True, "force_min_value": 9.0},              # S4 + forced play at value >= 9 when the model waits
}


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--name", required=True)
  p.add_argument("--opp", required=True, choices=["trainer", "pool"])
  p.add_argument("--tau", type=float, default=0.1256)
  p.add_argument("--shield", default="none", choices=sorted(SHIELDS))
  p.add_argument("--lock", type=float, default=4.0)
  p.add_argument("--r_troop", type=float, default=0.6)
  p.add_argument("--opp_info", default="noisy", choices=["noisy", "perfect", "none"])
  p.add_argument("--games", type=int, default=400)
  p.add_argument("--seed0", type=int, default=30000)
  p.add_argument("--split", default="tune", choices=["tune", "heldout"])
  p.add_argument("--trainer", default="v3", choices=["v2", "v3"])
  p.add_argument("--resp", default="", help="trainer v3 resp_range 'lo,hi'")
  p.add_argument("--log_ticks", action="store_true")
  p.add_argument("--envs", type=int, default=128)
  p.add_argument("--threads", type=int, default=3)
  p.add_argument("--device", default="cuda")
  p.add_argument("--outdir", default=str(HERE / "out" / "p3"))
  a = p.parse_args()
  out = Path(a.outdir) / (f"{a.name}__{a.opp}" + ("_heldout" if a.split == "heldout" else ""))
  if (out / "meta.json").is_file():
    print("skip (done):", out)
    return
  import harness
  live = sc.LiveParams(lock_mean=a.lock, r_troop=a.r_troop, opp_info=a.opp_info)
  arm = {"name": a.name, "tau": a.tau, "shield": a.shield != "none", "shield_opts": SHIELDS[a.shield], "live": live,
         "trainer": a.trainer, "log_ticks": a.log_ticks, "strict": a.opp == "trainer", "shield_variant": a.shield}
  if a.resp:
    arm["trainer_opts"] = {"resp_range": tuple(float(x) for x in a.resp.split(","))}
  if a.opp == "trainer":
    meta = harness.run(arm, a.games, a.seed0, out, n_envs=a.envs, threads=a.threads, device=a.device, opp="trainer",
                       levels="phone", example_games=())
  else:
    import run_pool
    decks, slots, tags, n_ok = run_pool.draw_decks(a.games, a.seed0, a.split)
    print(f"pool {a.split}: {n_ok} decks, {a.games} draws", flush=True)
    meta = harness.run(arm, a.games, a.seed0, out, n_envs=a.envs, threads=a.threads, device=a.device, opp="model",
                       opp_cfg=run_pool.free_cfg(), levels="11", decks1=decks, slots1=slots, game_tags=tags)
  print(json.dumps(meta))


if __name__ == "__main__":
  main()
