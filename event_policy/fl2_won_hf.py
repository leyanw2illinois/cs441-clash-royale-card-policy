"""Per-decision outcome for cache/hf.npz (cochon), row-aligned by replaying prep_big.py's exact order.
Writes cache/fl2_hf_won.npy (1 winner side, 0 loser, -1 draw) only if label/x/y of every row match hf.npz."""
import gzip, json, re, sys
from multiprocessing import Pool
import numpy as np
from data import compact_to_battle, side_view, decisions_of, load_battles


def work(lines):
  out = []
  for line in lines:
    r = json.loads(line); b = compact_to_battle(r)
    tc, oc = r.get("team_crowns"), r.get("opponent_crowns")
    for side in ("team", "opponent"):
      v = side_view(b, side)
      if v is None:
        continue
      w = -1 if tc is None or oc is None or tc == oc else int((tc > oc) == (side == "team"))
      out += [(d["label"], d["cell"][0], d["cell"][1], w) for d in decisions_of(v)]
  return out


def main():
  own = load_battles()
  base = lambda c: re.sub(r"-(ev1|ev2|hero)$", "", c)
  lines = []
  with gzip.open("../data/hf_cochon/battles.jsonl.gz", "rt") as f:
    for line in f:
      r = json.loads(line)
      if r["battle_tag"] in own:
        continue
      r["team_cards"] = list(dict.fromkeys(base(c) for c in r["team_cards"]))
      r["opp_cards"] = list(dict.fromkeys(base(c) for c in r["opp_cards"]))
      for e in r["events"]:
        e[1] = base(e[1])
      lines.append(json.dumps(r))
  chunks = [lines[i:i + 300] for i in range(0, len(lines), 300)]
  rows = []
  with Pool(5) as pool:
    for r in pool.imap(work, chunks):
      rows += r
  X = np.array(rows, np.int64)
  h = np.load("cache/hf.npz")
  ok = len(X) == len(h["label"]) and all((X[:, i] == h[k].astype(np.int64)).all() for i, k in enumerate(("label", "x", "y")))
  print("rows", len(X), "hf", len(h["label"]), "aligned", ok, "won share", (X[:, 3] == 1).mean().round(4), "draw", (X[:, 3] == -1).mean().round(4), flush=True)
  if ok:
    np.save("cache/fl2_hf_won.npy", X[:, 3].astype(np.int8))
  else:
    sys.exit("MISMATCH: fl2_hf_won.npy not written")


if __name__ == "__main__":
  main()
