"""Should the legal-cell restriction also apply to The Log?  (live gate: only Fireball may target y < 17)
Compares window1 decoding with the own-half restriction for every card but Fireball vs every card but
Fireball and The Log (a Log the model aims across the river then stays rejected instead of being moved
onto our own half).  Usage: decode_log_check.py NAME=ROWS.json[@ep,...] [...]   (stride 3)"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decode_compare as dc  # noqa: E402

fh = lambda r: "OYASSU" in r["episode"] or "lan77" in r["episode"]
for spec in sys.argv[1:]:
  name, path = spec.split("=", 1)
  keep = path.split("@", 1)[1].split(",") if "@" in path else None
  rows = [r for r in json.load(open(path.split("@")[0])) if r["kind"] == "play" and "p_y" in r and r["stride"] == 3]
  if keep:
    rows = [r for r in rows if any(k in r["episode"] for k in keep)]
  for g, sel in (("fast_hog", fh), ("user", lambda r: not fh(r) and "golem" not in r["episode"])):
    sub = [r for r in rows if sel(r)]
    if not sub:
      continue
    def ev(exempt):
      lb = rej = 0
      for r in sub:
        c = r["pred_card"]
        x, y = dc.win_argmax(r["p_x"], 1), dc.win_argmax(r["p_y"], 1, 0 if c in exempt else 17)
        rj = c != "fireball" and y < 17
        lb += c == r["expert_card"] and max(abs(x - r["expert_x"]), abs(y - r["expert_y"])) <= 1 and not rj
        rej += rj
      return round(100 * lb / len(sub), 1), round(100 * rej / len(sub), 1)
    logs = [r for r in sub if r["pred_card"] == "the-log"]
    far = [r for r in logs if r["pred_y"] < 17]
    exp_far = sum(r["expert_y"] < 17 for r in far)
    print(f"{name} {g}: n={len(sub)} model Logs={len(logs)} aimed y<17={len(far)} (expert also y<17: {exp_far})"
          f" | restrict all but Fireball: live_both,rej={ev({'fireball'})} | keep Log intent: {ev({'fireball', 'the-log'})}")
