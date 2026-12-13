"""Per-seed identity check between two runs (agent E): python ck_compare.py RUN_DIR_A RUN_DIR_B
A game counts as identical when winner, crowns, end time, all six tower HP values and the play list (time, card, cell) match."""
import json
import sys
from pathlib import Path


def load(d):
  out = {}
  for line in open(Path(d) / "games.jsonl"):
    g = json.loads(line)
    out[g["seed"]] = g
  return out


def key(g):
  return (g["winner"], g["crowns_for"], g["crowns_against"], g["t_end"], tuple(sorted(g["towers_end"].items())),
          json.dumps(g.get("plays"), sort_keys=True))


A, B = load(sys.argv[1]), load(sys.argv[2])
common = sorted(set(A) & set(B))
same = sum(key(A[s]) == key(B[s]) for s in common)
same_res = sum((A[s]["winner"], A[s]["crowns_for"], A[s]["crowns_against"]) ==
               (B[s]["winner"], B[s]["crowns_for"], B[s]["crowns_against"]) for s in common)
wa = sum(A[s]["winner"] == 0 for s in common)
wb = sum(B[s]["winner"] == 0 for s in common)
print("common seeds", len(common), "| identical games", same, "| same result+crowns", same_res,
      "| wins A", wa, "B", wb, "| faults A", sum(A[s]["fault"] for s in common), "B", sum(B[s]["fault"] for s in common))
