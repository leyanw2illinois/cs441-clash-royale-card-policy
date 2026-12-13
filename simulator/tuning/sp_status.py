"""Compact status of a self-play run: python sp_status.py RUN [N]"""
import json, sys
from pathlib import Path
run = Path(__file__).resolve().parent / "out" / "selfplay" / sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
P = [json.loads(l) for l in open(run / "progress.jsonl")] if (run / "progress.jsonl").exists() else []
print("iters", len(P))
for d in P[-n:]:
  b = d["by_opp"]
  f = b.get("frozen", {}); s = b.get("snap", {})
  print(d["iter"], "L" if d["live"] else "F", "rows", d["rows"], "pr", d["play_rate"], "vsFrozen", f.get("win"), "/", f.get("n"), "cd", f.get("crown_diff"),
        "vsSnap", s.get("win"), "/", s.get("n"), "kl", d["kl"], "clip", d["clipfrac"], "vexp", round(d["v_explained"], 3), "t", d["t_total"])
if (run / "eval.jsonl").exists():
  for l in open(run / "eval.jsonl"):
    e = json.loads(l)
    print("EVAL", e["iter"], "e1 win", e["e1"]["win"], "cd", e["e1"]["crown_diff"], "| e2_live win", e["e2_live"]["win"], "cd", e["e2_live"]["crown_diff"],
          "plays", e["e2_live"]["plays"], "| e2_sample win", e["e2_sample"]["win"], "plays", e["e2_sample"]["plays"], "wall", e["wall"])
