"""Own dev set (data/raw, Hog 2.6 decisions): agreement split by whether the deciding side WON the battle.
Usage: fl2_split.py A,B,C  [--pairs A:B,...]  -> prints + out/fl2_split.json"""
import json, sys
from pathlib import Path
import numpy as np
from data import load_battles, build_decisions

HERE = Path(__file__).resolve().parent
M = ("card_top1", "pos_within1_given_card", "card_and_within1")


def main():
  names = sys.argv[1].split(",")
  pairs = [p.split(":") for p in sys.argv[3].split(",")] if len(sys.argv) > 3 else []
  own = load_battles(); D = build_decisions(own)
  o = np.load(HERE / "cache/own.npz")
  assert len(D) == len(o["label"]) and all(d["label"] == int(l) and d["cell"] == (int(x), int(y)) for d, l, x, y in zip(D, o["label"], o["x"], o["y"])), "own.npz not aligned"
  def won(d):
    b = own[d["battle"]]; tc, oc = b["team_crowns"], b["opponent_crowns"]
    return -1 if tc == oc else int((tc > oc) == (d["side"] == "team"))
  W = np.array([won(d) for d in D])
  res = {}
  for n in names:
    r = np.load(HERE / "out" / (n + ".npz"), allow_pickle=True); w = W[r["idx"]]
    res[n] = {g: {"n": int((w == v).sum()), **{m: round(float(r["m_" + m][w == v].mean()), 4) for m in M}} for g, v in (("winner", 1), ("loser", 0))}
    print(n, json.dumps(res[n]), flush=True)
  rng = np.random.default_rng(0)
  for a, b in pairs:
    A = np.load(HERE / "out" / (a + ".npz"), allow_pickle=True); Bb = np.load(HERE / "out" / (b + ".npz"), allow_pickle=True)
    assert (A["idx"] == Bb["idx"]).all()
    w = W[A["idx"]]; ug, inv = np.unique(A["battle"], return_inverse=True)
    boot = rng.integers(0, len(ug), (4000, len(ug)))
    out = {}
    for m in M:
      dlt = A["m_" + m] - Bb["m_" + m]; st = {}
      for g, v in (("winner", 1), ("loser", 0)):
        mk = (w == v).astype(float)
        num = np.bincount(inv, dlt * mk, len(ug))[boot].sum(1); den = np.bincount(inv, mk, len(ug))[boot].sum(1)
        st[g] = num / np.maximum(den, 1)
        out[m + ":" + g] = [round(float((dlt * mk).sum() / mk.sum()), 4), round(float(np.percentile(st[g], 2.5)), 4), round(float(np.percentile(st[g], 97.5)), 4)]
      dd = st["winner"] - st["loser"]
      out[m + ":winner-loser"] = [round(float(out[m + ":winner"][0] - out[m + ":loser"][0]), 4), round(float(np.percentile(dd, 2.5)), 4), round(float(np.percentile(dd, 97.5)), 4)]
    res[a + " - " + b] = out
    print(a, "-", b, json.dumps(out), flush=True)
  (HERE / "out" / "fl2_split.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
  main()
