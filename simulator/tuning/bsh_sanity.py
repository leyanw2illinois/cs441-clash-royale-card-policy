"""Ability sanity (agent E): bs_r0 vs bs_r0, deck 8 (user_gy_gobhut) both sides; runs san_seat0.h* (seat 0 fires
abilities) and san_seat1.h* (seat 1 fires), same seeds.  Win rate of the ability side, abilities fired per game."""
import glob, json, math
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parent / "out" / "bsh" / "sanity"
W, F, C, n = [], [], [], 0
for side in (0, 1):
  for f in glob.glob(str(D / f"san_seat{side}.h*__vs" / "games.jsonl")):
    for line in open(f):
      g = json.loads(line)
      if g["fault"]:
        continue
      w = g["winner"]
      W.append(1.0 if w == side else 0.0 if w in (0, 1) else 0.5)
      F.append(g["abilities"][side]); C.append((g["crowns_for"] - g["crowns_against"]) * (1 if side == 0 else -1))
W = np.array(W); p = W.mean(); k = len(W)
z = 1.96; c = (p + z * z / (2 * k)) / (1 + z * z / k); h = z * math.sqrt(p * (1 - p) / k + z * z / (4 * k * k)) / (1 + z * z / k)
txt = (f"games {k}; ability side win rate {p:.3f} [{c - h:.3f}, {c + h:.3f}] (Wilson 95%); crown diff (ability side) "
       f"{np.mean(C):+.2f}; abilities fired per game by the ability side: mean {np.mean(F):.1f}, median {np.median(F):.0f}")
print(txt)
(D.parent / "sanity_summary.txt").write_text(txt + "\n")
