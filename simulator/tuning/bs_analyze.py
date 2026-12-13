"""Paired comparison (agent E): python bs_analyze.py --dir out/bs/eval --ref ARM --arms A1,A2 [--opps trainer,pool]
An arm's games = all run dirs ARM.pN__OPP (or ARM__OPP) under --dir, joined by seed.  Paired bootstrap (2000) over
common seeds without faults: win, crown diff, crowns for / against, own tower HP lost, enemy tower HP lost (dmg dealt)."""
import argparse
import glob
import json
from pathlib import Path

import numpy as np


def load(d, arm, opp):
  G = {}
  for f in sorted(glob.glob(str(Path(d) / (arm + "__" + opp) / "games.jsonl")) +
                  glob.glob(str(Path(d) / (arm + ".p*__" + opp) / "games.jsonl"))):
    for line in open(f):
      g = json.loads(line)
      if g.get("fault"):
        continue
      te = g["towers_end"]
      own = te["own_left_hp"] + te["own_right_hp"] + te["own_king_hp"]
      en = te["enemy_left_hp"] + te["enemy_right_hp"] + te["enemy_king_hp"]
      G[g["seed"]] = {"win": float(g["winner"] == 0), "crown_diff": g["crowns_for"] - g["crowns_against"],
                      "crowns_for": g["crowns_for"], "crowns_against": g["crowns_against"],
                      "own_hp_lost": 2 * g["princess_max"] + g["king_max"] - own,
                      "dmg_dealt": 2 * g["enemy_princess_max"] + g["enemy_king_max"] - en}
  return G


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--dir", required=True)
  p.add_argument("--ref", required=True)
  p.add_argument("--arms", required=True)
  p.add_argument("--opps", default="trainer,pool")
  p.add_argument("--boot", type=int, default=2000)
  a = p.parse_args()
  M = ("win", "crown_diff", "crowns_for", "crowns_against", "own_hp_lost", "dmg_dealt")
  rs = np.random.default_rng(0)
  out, lines = {}, []
  for opp in a.opps.split(","):
    R = load(a.dir, a.ref, opp)
    lines.append(f"-- vs {opp}: arm | n | " + " | ".join(M))
    lines.append(f"{a.ref} (ref) | {len(R)} | " + " | ".join(f"{np.mean([g[m] for g in R.values()]):.3f}" for m in M))
    for arm in a.arms.split(","):
      A = load(a.dir, arm, opp)
      common = sorted(set(A) & set(R))
      if not common:
        continue
      lines.append(f"{arm} | {len(A)} | " + " | ".join(f"{np.mean([g[m] for g in A.values()]):.3f}" for m in M))
      D = {m: np.array([A[s][m] - R[s][m] for s in common], float) for m in M}
      idx = rs.integers(len(common), size=(a.boot, len(common)))
      row = {}
      for m in M:
        bm = D[m][idx].mean(1)
        row[m] = [round(float(D[m].mean()), 4), round(float(np.percentile(bm, 2.5)), 4), round(float(np.percentile(bm, 97.5)), 4)]
      out.setdefault(opp, {})[arm] = {"n_common": len(common), **row}
      lines.append(f"   paired vs ref (n {len(common)}): " + " | ".join(f"{m} {row[m][0]:+.3f} [{row[m][1]:+.3f}, {row[m][2]:+.3f}]" for m in M))
  txt = "\n".join(lines)
  print(txt)
  tag = "_".join([a.ref] + a.arms.split(","))[:120]
  (Path(a.dir) / ("paired_" + tag + ".json")).write_text(json.dumps(out))
  (Path(a.dir) / ("paired_" + tag + ".txt")).write_text(txt + "\n")


if __name__ == "__main__":
  main()
