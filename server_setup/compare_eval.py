"""Side-by-side held-out comparison from eval_heldout.py row files.

Usage: compare_eval.py NAME=ROWS.json [NAME=ROWS.json ...] [--out FILE]
Groups are computed per stride on the fast_hog held-out games (the target
distribution) with defence / building-targeter / expert-card subsets, plus
golem_ai as a check for forgetting.
"""
import json
import sys
from collections import Counter


def stats(rows):
  plays = [r for r in rows if r["kind"] == "play"]
  waits = [r for r in rows if r["kind"] == "wait"]
  within = lambda r: max(abs(r["pred_x"] - r["expert_x"]), abs(r["pred_y"] - r["expert_y"])) <= 1
  f = lambda L, k: round(100 * sum(map(k, L)) / len(L), 1) if L else None
  rep = [r for r in plays if r["last_slot"]]
  share = Counter(r["pred_card"] for r in plays)
  return {"n": len(plays), "card": f(plays, lambda r: r["pred_card"] == r["expert_card"]),
          "within1": f(plays, within), "both": f(plays, lambda r: r["pred_card"] == r["expert_card"] and within(r)),
          "false_wait": f(plays, lambda r: r["pred_delay"] > 8), "premature": f(waits, lambda r: r["pred_delay"] <= 2),
          "premature_b8": f(waits, lambda r: r["pred_delay"] <= 8),
          "repeat_slot": f(rep, lambda r: r["pred_slot"] == r["last_slot"]),
          "fireball_share": round(100 * share.get("fireball", 0) / max(1, len(plays)), 1),
          "cannon_share": round(100 * share.get("cannon", 0) / max(1, len(plays)), 1)}


def main():
  specs = [a for a in sys.argv[1:] if "=" in a]
  out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
  only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
  fh = lambda r: "OYASSU" in r["episode"] or "lan77" in r["episode"]
  groups = {
    "fast_hog": lambda r: fh(r),
    "fast_hog_defence": lambda r: fh(r) and r["kind"] == "play" and r["expert_y"] >= 17 and r["enemy_on_our_half"],
    "fast_hog_vs_building_targeter": lambda r: fh(r) and r["kind"] == "play" and r["expert_y"] >= 17 and r["building_targeter_on_our_half"],
    "fast_hog_expert_cannon": lambda r: fh(r) and r["kind"] == "play" and r["expert_card"] == "cannon",
    "fast_hog_expert_fireball": lambda r: fh(r) and r["kind"] == "play" and r["expert_card"] == "fireball",
    "golem_ai": lambda r: "golem" in r["episode"],
    "user_games": lambda r: not fh(r) and "golem" not in r["episode"],
    "user_defence": lambda r: not fh(r) and "golem" not in r["episode"] and r["kind"] == "play" and r["expert_y"] >= 17 and r["enemy_on_our_half"],
  }
  table = {}
  for spec in specs:
    name, path = spec.split("=", 1)
    # NAME=ROWS[@a,b]: keep only episodes containing one of a,b (overrides --only)
    keep = path.split("@", 1)[1].split(",") if "@" in path else only
    path = path.split("@", 1)[0]
    rows = json.load(open(path))
    if keep:
      rows = [r for r in rows if any(k in r["episode"] for k in keep)]
    for stride in sorted({r["stride"] for r in rows}):
      for g, sel in groups.items():
        table.setdefault(f"s{stride} {g}", {})[name] = stats([r for r in rows if r["stride"] == stride and sel(r)])
  cols = ("n", "card", "within1", "both", "false_wait", "premature", "premature_b8", "repeat_slot", "fireball_share", "cannon_share")
  for key, models in table.items():
    print(key)
    for name, s in models.items():
      print(f"  {name:10s}", "  ".join(f"{c}={s[c]}" for c in cols))
  if out:
    open(out, "w").write(json.dumps(table, indent=1))


if __name__ == "__main__":
  main()
