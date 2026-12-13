"""Timing operating points from eval_heldout.py rows that carry p_delay.

Rule: execute when P(delay <= 8) >= tau (the live runtime executes delay <= 8).
false_wait(tau)   = expert plays now, model would hold
premature8(tau)   = expert waits >= 2 s, model would play
Usage: sweep_delay.py NAME=ROWS.json [...]
"""
import json
import sys

TAUS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def main():
  fh = lambda r: "OYASSU" in r["episode"] or "lan77" in r["episode"]
  for spec in sys.argv[1:]:
    name, path = spec.split("=", 1)
    rows = json.load(open(path))
    has_p = all("p_delay" in r for r in rows)
    for stride in sorted({r["stride"] for r in rows}):
      for group, sel in (("fast_hog", fh), ("golem_ai", lambda r: "golem" in r["episode"])):
        R = [r for r in rows if r["stride"] == stride and sel(r)]
        P = [r for r in R if r["kind"] == "play"]
        W = [r for r in R if r["kind"] == "wait"]
        if not P or not W:
          continue
        cells = []
        for k in (2, 4, 6, 8):   # live rule today: execute when argmax delay <= k (--max-predicted-delay)
          fw = sum(r["pred_delay"] > k for r in P) / len(P)
          pre = sum(r["pred_delay"] <= k for r in W) / len(W)
          cells.append(f"argmax<={k}: fw={100*fw:.1f} pre={100*pre:.1f}")
        print(f"{name} s{stride} {group}  " + " | ".join(cells))
        if not has_p:
          continue
        plays = [sum(r["p_delay"][:9]) for r in P]
        waits = [sum(r["p_delay"][:9]) for r in W]
        cells = []
        for t in TAUS:
          fw = sum(p < t for p in plays) / len(plays)
          pre = sum(p >= t for p in waits) / len(waits)
          cells.append(f"P8>={t}: fw={100*fw:.1f} pre={100*pre:.1f}")
        print(f"{name} s{stride} {group}  " + " | ".join(cells))


if __name__ == "__main__":
  main()
