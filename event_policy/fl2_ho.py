"""Corpus held-out (battle_hash % 50 == 0, Hog 2.6) for saved checkpoints, split by winner / loser side.
Usage: fl2_ho.py pre_v3,fl_b16,...  -> prints + out/fl2_ho.json"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
import train_big as B

HERE = Path(__file__).resolve().parent
dev = torch.device("cuda")
SETS = {}
for nm, wf in (("hf.npz", "fl2_hf_won.npy"), ("fl2_hf.npz", None)):
  d = np.load(HERE / "cache" / nm); bh = d["battle_hash"]
  won = np.load(HERE / "cache" / wf) if wf else d["won"]
  vi = np.where((bh % 50 == 0) & d["hog"])[0]
  A = {k: torch.as_tensor(d[k][vi]).to(dev) for k in d.files if k in B.T_KEYS}
  SETS[nm] = (A, {k: d[k][vi].astype(np.int64) for k in ("label", "x", "y")}, won[vi])
res = {}
for n in sys.argv[1].split(","):
  ck = torch.load(HERE / "out" / (n + ".pt"), map_location="cpu"); cards = ck["vocab"]
  a = argparse.Namespace(**ck["args"]); zv = not ck["args"].get("keep_var", False)
  m = B.make_model(len(cards), cards, a, dev); m.load_state_dict(ck["state"])
  res[n] = {}
  for nm, (A, lab, won) in SETS.items():
    i = np.arange(len(won)); R = B.evaluate(m, A, i, dev, zv)
    res[n][nm] = {"all": B.quick(R, lab, i)}
    for g, v in (("winner", 1), ("loser", 0)):
      mk = won == v
      res[n][nm][g] = B.quick({k: x[mk] for k, x in R.items()}, lab, i[mk])
  print(n, json.dumps(res[n]), flush=True)
(HERE / "out" / "fl2_ho.json").write_text(json.dumps(res, indent=1))
