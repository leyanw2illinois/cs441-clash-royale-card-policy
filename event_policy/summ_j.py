"""Compact table of the combined-policy results (out/j_*.json).  Usage: summ_j.py NAME [NAME ...]"""
import json
import sys
from pathlib import Path

out = Path(__file__).resolve().parent / "out"
keys = ["on_time@0.5", "on_time@1.0", "on_time@2.0", "early@1.0", "late", "median_lead", "card@1.0", "full@0.5", "full@1.0", "full@2.0"]
print("name tau(source) plays | " + " ".join(keys))
for n in sys.argv[1:]:
  r = json.loads((out / f"{n}.json").read_text()); m = r["metrics"]
  print(n, r["tau"], r["tau_source"], r["plays"], "|", " ".join("%.3f" % m[k][0] for k in keys))
  print("   ci on_time@1.0", m["on_time@1.0"][1:], "full@1.0", m["full@1.0"][1:], "full@2.0", m["full@2.0"][1:])
