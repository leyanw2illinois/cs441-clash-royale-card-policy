"""One command per arm:  python run_arm.py --arm d --games 400 --seed0 1000 [--envs 64 --threads 8 --device cuda]

Run with the evt interpreter (torch) — harness.py appends sim/venv's site-packages (crforge_env, jpype) itself:
  ~/katacr-reproduction/envs/evt/bin/python -u run_arm.py --arm a --games 400 --seed0 1000"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
import sys                                                                 # noqa: E402
sys.path.insert(0, str(HERE))
import simcore as sc                                                       # noqa: E402

TAU0 = 0.1256


def L(**kw):
  """Phase-2 live parameters (latency 0.4 s, submit 0.3 s); the phase-3 runs use run_cfg.py with the calibrated ones."""
  return sc.LiveParams.phase2(**kw)


ARMS = {
  "a": dict(tau=TAU0, shield=False, live=L()),
  "b": dict(tau=0.08, shield=False, live=L()),
  "c": dict(tau=TAU0, shield=True, live=L()),
  "d": dict(tau=0.08, shield=True, live=L()),
  "e": dict(tau=0.08, shield=True, live=L(lock_mean=3.3)),
  "f": dict(tau=0.08, shield=True, live=L(lock_mean=2.0)),
  "g": dict(tau=0.08, shield=False, live=L(lock_mean=2.0)),
  "h": dict(tau=TAU0, shield=False, live=sc.LiveParams.unconstrained()),
  "i": dict(tau=TAU0, shield=True, live=sc.LiveParams.unconstrained()),
  "j": dict(tau=0.08, shield=True, live=L(opp_info="perfect")),
  "k": dict(tau=0.08, shield=True, live=L(opp_info="none")),
}
EXAMPLE_ARMS = {"a", "d", "h"}


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--arm", required=True, choices=sorted(ARMS))
  p.add_argument("--games", type=int, default=400)
  p.add_argument("--seed0", type=int, default=1000)
  p.add_argument("--envs", type=int, default=64)
  p.add_argument("--threads", type=int, default=8)
  p.add_argument("--device", default="cuda")
  p.add_argument("--out", default=str(HERE / "out"))
  p.add_argument("--tag", default="")
  a = p.parse_args()
  import harness
  arm = dict(ARMS[a.arm], name=a.arm)
  out = Path(a.out) / (f"arm_{a.arm}" + (f"_{a.tag}" if a.tag else ""))
  meta = harness.run(arm, a.games, a.seed0, out, n_envs=a.envs, threads=a.threads, device=a.device,
                     example_games=(0,) if a.arm in EXAMPLE_ARMS else ())
  print(json.dumps(meta))


if __name__ == "__main__":
  main()
