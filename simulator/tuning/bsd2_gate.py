"""bsd2 gate (2026-12-08): candidate vs pre_v3, same deck on both sides, both seat orders, greedy (bsd_run.py --opp vs,
exactly the "va" mirror of bsd_go.sh but with its own seeds and game counts).

  python bsd2_gate.py --cand CK --dir OUT [--decks 0,...,9 --games 100 --seed_base 380000 --seed_step 200 --par 6]
                      [--reference | --ref ACCEPTED/gate.json --base BSD_R1/gate.json]

Deck k: seat-0 run g_d<k>.s0 and seat-1 run g_d<k>.s1 (--swap), both on seeds seed_base + seed_step*k ... + games-1, so
every candidate of every round plays the same games (paired).  Score = learner win rate, draw = 1/2, faults dropped
(bsd_report.games).  --reference: only write the table (+ floors) for the starting checkpoint.  Otherwise:
  (a) every deck k: score_k >= floor_k, floor_k = 0.45, or (base score_k - 0.03) if the base (bsd_r1) scored < 0.45 there;
  (b) mean over decks >= mean of the accepted checkpoint (--ref) - 0.01.
Prints GATE lines and GATE_DECISION ACCEPT|REJECT <reason>; writes OUT/gate.json.  Exit 2 on a failed job / empty deck.
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bsd_report import DECKS, games, wilson   # noqa: E402  (read-only reuse of the va scoring)

EPS = 1e-9


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--cand", required=True)
  p.add_argument("--dir", required=True)
  p.add_argument("--decks", default=",".join(str(d["id"]) for d in DECKS))
  p.add_argument("--games", type=int, default=100)
  p.add_argument("--seed_base", type=int, default=380000)
  p.add_argument("--seed_step", type=int, default=200)
  p.add_argument("--envs", type=int, default=100)
  p.add_argument("--par", type=int, default=6)
  p.add_argument("--lock", default="1.0")
  p.add_argument("--reference", action="store_true")
  p.add_argument("--ref", default="")
  p.add_argument("--base", default="")
  p.add_argument("--floor", type=float, default=0.45)
  p.add_argument("--base_margin", type=float, default=0.03)
  p.add_argument("--mean_margin", type=float, default=0.01)
  a = p.parse_args()
  assert a.games <= a.seed_step and a.seed_base + a.seed_step * 10 <= 500000
  D = Path(a.dir)
  (D / "logs").mkdir(parents=True, exist_ok=True)
  decks = [int(x) for x in a.decks.split(",")]
  name = {d["id"]: d["name"] for d in DECKS}

  jobs = []
  for k in decks:
    for s in (0, 1):
      cmd = [sys.executable, "-u", str(HERE / "bsd_run.py"), "--name", "g_d%d.s%d" % (k, s), "--opp", "vs", "--card", a.cand,
             "--card1", "pre_v3", "--deck0", str(k), "--deck1", str(k), "--games", str(a.games),
             "--seed0", str(a.seed_base + a.seed_step * k), "--envs", str(min(a.envs, a.games)), "--outdir", str(D),
             "--lock", a.lock, "--opp_info", "perfect", "--threads", "2"] + (["--swap"] if s else [])
      jobs.append((cmd, D / "logs" / ("g_d%d.s%d.log" % (k, s))))

  def go(j):
    with open(j[1], "w") as f:
      return subprocess.run(j[0], stdout=f, stderr=subprocess.STDOUT, cwd=str(HERE)).returncode

  with ThreadPoolExecutor(a.par) as ex:
    rcs = list(ex.map(go, jobs))
  bad = [str(j[1].name) for j, rc in zip(jobs, rcs) if rc != 0]
  if bad:
    print("GATE_ERROR failed jobs", bad, flush=True)
    sys.exit(2)

  res = {}
  for k in decks:
    G = games(D / ("g_d%d.s0__vs" % k), False) + games(D / ("g_d%d.s1__vs" % k), True)
    if not G:
      print("GATE_ERROR no games for deck", k, flush=True)
      sys.exit(2)
    s = np.array([x[0] for x in G])
    c = np.array([x[1] for x in G], float)
    lo, hi = wilson(s.mean(), len(s))
    res[k] = {"name": name[k], "n": int(len(s)), "score": round(float(s.mean()), 4), "ci": [round(lo, 4), round(hi, 4)],
              "crown_diff": round(float(c.mean()), 3)}
  mean = float(np.mean([res[k]["score"] for k in decks]))
  out = {"cand": a.cand, "decks": decks, "games_per_seat": a.games, "seed_base": a.seed_base, "seed_step": a.seed_step,
         "scores": {str(k): v for k, v in res.items()}, "mean": round(mean, 4)}

  if a.reference:
    floors = {k: (a.floor if res[k]["score"] >= a.floor - EPS else round(res[k]["score"] - a.base_margin, 4)) for k in decks}
    out["floors"] = {str(k): v for k, v in floors.items()}
    print("GATE reference", a.cand, "| seeds", a.seed_base, "+", a.seed_step, "k, games per seat", a.games, flush=True)
    print("GATE deck | n | score [95% CI] | crown diff | floor for later candidates", flush=True)
    for k in decks:
      r = res[k]
      print("GATE %d %s | %d | %.3f [%.3f, %.3f] | %+.2f | %.3f%s" % (k, r["name"], r["n"], r["score"], r["ci"][0], r["ci"][1],
            r["crown_diff"], floors[k], "  (below %.2f: floor = score - %.2f)" % (a.floor, a.base_margin)
            if floors[k] != a.floor else ""), flush=True)
    print("GATE mean %.4f" % mean, flush=True)
    print("GATE_REFERENCE", a.cand, "mean %.4f" % mean, "decks below %.2f:" % a.floor,
          [res[k]["name"] for k in decks if floors[k] != a.floor], flush=True)
  else:
    R = json.load(open(a.ref))
    Bz = json.load(open(a.base))
    floors = {k: Bz["floors"][str(k)] for k in decks}
    ref_mean = float(R["mean"])
    fails = [k for k in decks if res[k]["score"] < floors[k] - EPS]
    ok_b = mean >= ref_mean - a.mean_margin - EPS
    print("GATE candidate", a.cand, "vs accepted", R["cand"], "(mean %.4f)" % ref_mean, "| floors from", Bz["cand"], flush=True)
    print("GATE deck | n | score [95% CI] | crown diff | accepted | bsd_r1 | floor | ok", flush=True)
    for k in decks:
      r = res[k]
      print("GATE %d %s | %d | %.3f [%.3f, %.3f] | %+.2f | %.3f | %.3f | %.3f | %s" % (
            k, r["name"], r["n"], r["score"], r["ci"][0], r["ci"][1], r["crown_diff"], R["scores"][str(k)]["score"],
            Bz["scores"][str(k)]["score"], floors[k], "ok" if k not in fails else "BELOW_FLOOR"), flush=True)
    print("GATE mean %.4f vs accepted %.4f - %.2f = %.4f -> %s" % (mean, ref_mean, a.mean_margin, ref_mean - a.mean_margin,
          "ok" if ok_b else "TOO_LOW"), flush=True)
    why = []
    if fails:
      why.append("(a) below floor: " + ", ".join("%s %.3f < %.3f" % (res[k]["name"], res[k]["score"], floors[k]) for k in fails))
    if not ok_b:
      why.append("(b) mean %.4f < %.4f" % (mean, ref_mean - a.mean_margin))
    dec = "REJECT" if why else "ACCEPT"
    reason = "; ".join(why) if why else "all decks >= floor, mean %.4f >= %.4f" % (mean, ref_mean - a.mean_margin)
    out.update({"floors": {str(k): v for k, v in floors.items()}, "ref": R["cand"], "ref_mean": ref_mean, "decision": dec,
                "reason": reason})
    print("GATE_DECISION", dec, reason, flush=True)
  (D / "gate.json").write_text(json.dumps(out))


if __name__ == "__main__":
  main()
