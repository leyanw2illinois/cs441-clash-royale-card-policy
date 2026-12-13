"""Multi-deck evaluation tables (agent E): python bsd_report.py --dir out/bsd/eval --learner NAME
(a) per deck: learner vs pre_v3, same deck both sides, runs va_d<k>.s0__vs (learner seat 0) + va_d<k>.s1__vs (swap):
    learner win rate (draw = 1/2), 95 % Wilson interval, crown difference (learner minus opponent).
(b) matrix: runs mx_<i>_<j>.s0__vs / .s1__vs (learner on both sides, deck i vs deck j, both seat orders):
    win rate of deck i; deck strength = mean win rate vs the other decks."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DECKS = json.load(open(HERE / "out" / "bsd" / "bsd_decks.json"))["decks"]


def games(d, flip):
  out = []
  f = Path(d) / "games.jsonl"
  if not f.is_file():
    return out
  for line in open(f):
    g = json.loads(line)
    if g.get("fault"):
      continue
    w = g["winner"]
    me = 1 if flip else 0
    s = 1.0 if w == me else (0.0 if w in (0, 1) else 0.5)
    cd = g["crowns_for"] - g["crowns_against"]
    out.append((s, -cd if flip else cd))
  return out


def wilson(p, n, z=1.96):
  if n == 0:
    return (float("nan"), float("nan"))
  c = (p + z * z / (2 * n)) / (1 + z * z / n)
  h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
  return (c - h, c + h)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--dir", default=str(HERE / "out" / "bsd" / "eval"))
  p.add_argument("--learner", default="")
  a = p.parse_args()
  D = Path(a.dir)
  L, res = [], {"a": {}, "b": {}}
  L.append(f"(a) learner {a.learner} vs pre_v3, same deck both sides, seats balanced")
  L.append("deck | n | learner win [95 % CI] | crown diff")
  for dk in DECKS:
    k = dk["id"]
    G = games(D / f"va_d{k}.s0__vs", False) + games(D / f"va_d{k}.s1__vs", True)
    if not G:
      continue
    s = np.array([x[0] for x in G]); c = np.array([x[1] for x in G], float)
    lo, hi = wilson(s.mean(), len(s))
    res["a"][dk["name"]] = {"n": len(s), "win": round(float(s.mean()), 4), "ci": [round(lo, 4), round(hi, 4)],
                            "crown_diff": round(float(c.mean()), 3)}
    L.append(f"{dk['name']} | {len(s)} | {s.mean():.3f} [{lo:.3f}, {hi:.3f}] | {c.mean():+.2f}")
  n = len(DECKS)
  M = np.full((n, n), np.nan); N = np.zeros((n, n), int)
  for i in range(n):
    for j in range(i + 1, n):
      G = games(D / f"mx_{i}_{j}.s0__vs", False) + games(D / f"mx_{i}_{j}.s1__vs", True)
      if G:
        s = np.array([x[0] for x in G])
        M[i, j], M[j, i] = s.mean(), 1 - s.mean()
        N[i, j] = N[j, i] = len(s)
  if N.sum():
    L.append("(b) deck-vs-deck, learner on both sides: row deck's win rate vs column deck (n per pair in meta)")
    L.append("deck | " + " | ".join(str(k) for k in range(n)) + " | mean")
    for i in range(n):
      row = M[i][~np.isnan(M[i])]
      if not len(row):
        continue
      L.append(f"{i} {DECKS[i]['name']} | " + " | ".join("-" if np.isnan(M[i, j]) else f"{M[i, j]:.2f}" for j in range(n)) +
               f" | {row.mean():.3f}")
      res["b"][DECKS[i]["name"]] = {"vs": [None if np.isnan(x) else round(float(x), 4) for x in M[i]],
                                    "mean": round(float(row.mean()), 4),
                                    "n_per_pair": [int(x) for x in N[i]]}
  txt = "\n".join(L)
  print(txt)
  (D / "bsd_report.txt").write_text(txt + "\n")
  (D / "bsd_report.json").write_text(json.dumps(res))


if __name__ == "__main__":
  main()
