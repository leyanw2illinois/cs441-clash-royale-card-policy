"""Do the public-corpus models only look good because they have seen our test PLAYERS before?
Splits our own evaluation samples by whether the player also appears in the public corpus as a Hog 2.6 player and
reports the metrics on both parts.  Server only (needs ../data/hf_cochon/battles.jsonl.gz and the caches).
Usage: check_overlap.py RESULT [RESULT ...]   (timing results t_*.npz or card results *.npz)"""
import gzip
import json
import re
import sys

import numpy as np

from data import HOG26, player_group
from train_t import auc, avg_precision, logloss

base = lambda c: re.sub(r"-(ev1|ev2|hero)$", "", c)
hf_hog, hf_any, n = set(), set(), 0
with gzip.open("../data/hf_cochon/battles.jsonl.gz", "rt") as f:
  for line in f:
    r = json.loads(line); n += 1
    for ck, tk in (("team_cards", "team_tag"), ("opp_cards", "opponent_tag")):
      tag = r.get(tk) or ""
      if not tag:
        continue
      g = player_group(tag); hf_any.add(g)
      if {base(c) for c in r[ck]} == set(HOG26):
        hf_hog.add(g)
print("hf battles", n, "players any", len(hf_any), "hog players", len(hf_hog), flush=True)
T = np.load("cache/own_t.npz"); O = np.load("cache/own.npz")
for name in sys.argv[1:]:
  R = np.load("out/" + name + ".npz"); idx = R["idx"]
  timing = "p" in R.files and "y" in R.files
  pl = (T if timing else O)["player"][idx]
  seen = np.isin(pl, list(hf_hog)); seen_any = np.isin(pl, list(hf_any))
  print(name, "n", len(idx), "players", len(set(pl)), "players also Hog in corpus", len(set(pl[seen])),
        "share of samples", round(float(seen.mean()), 3), "in corpus with any deck", round(float(seen_any.mean()), 3))
  for lab, m in (("seen", seen), ("unseen", ~seen)):
    if m.sum() < 100:
      continue
    if timing:
      print("  ", lab, int(m.sum()), "auc", round(auc(R["y"][m], R["p"][m]), 4), "ap", round(avg_precision(R["y"][m], R["p"][m]), 4),
            "logloss", round(logloss(R["y"][m], R["p"][m]), 4))
    else:
      print("  ", lab, int(m.sum()), "card", round(float(R["m_card_top1"][m].mean()), 4),
            "pos", round(float(R["m_pos_within1_given_card"][m].mean()), 4), "joint", round(float(R["m_card_and_within1"][m].mean()), 4))
