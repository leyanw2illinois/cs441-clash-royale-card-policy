"""Which crforge entity rows do the pool decks put on the board, and which have no KataCR class mapping?
Random legal play of every distinct pool deck for 75 s; writes out/probe_units.json.
  ~/katacr-reproduction/envs/evt/bin/python -u probe_units.py"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness                                                             # noqa: E402
import numpy as np                                                         # noqa: E402
import simcore as sc                                                       # noqa: E402


def main():
  from crforge_env import LadderConfig, VectorBattle
  V = json.load(open(HERE / "decks" / "deck_validation.json"))["decks"]
  ok = [e for e in V if e["status"] == "usable"]
  n = 64
  v = VectorBattle(n, 3, install=str(harness.INSTALL), tables=str(harness.TABLES), config=LadderConfig(decision_ticks=5))
  s = v.schema
  voc = list(v.vocabulary)
  EC = int(np.ravel(s.header["entity_count"])[0])
  HAND = np.ravel(s.header["hand_card"]).astype(int)
  rng = np.random.default_rng(0)
  seen, hand_names = Counter(), Counter()
  for b0 in range(0, len(ok), n):
    batch = ok[b0: b0 + n]
    pad = batch + [batch[-1]] * (n - len(batch))
    v.reset(list(range(n)), sc.HOG26_CF, [e["cf"] for e in pad], slots1=[e["flags"] for e in pad])
    for d in range(300):
      r = rng.random(v.masks.shape, dtype=np.float32)
      r[v.masks == 0] = -1.0
      r[:, :, 0] += 0.9
      r[:, :, 2305:] = -1.0
      v.actions[:] = r.argmax(-1)
      v.step()
      if d % 4 == 0:
        for i in range(n):
          o = v.observations[i, 0]
          k = int(o[EC])
          if k:
            c = s.columns(o)
            m = (np.asarray(c["side"][:k]) == 1) & (np.asarray(c["kind"][:k]) <= 2)
            for row, kind in zip(np.asarray(c["row"][:k])[m], np.asarray(c["kind"][:k])[m]):
              seen[(voc[int(row)], int(kind))] += 1
          for cid in v.observations[i, 1][HAND]:
            if cid >= 0:
              hand_names[voc[int(cid)]] += 1
    print(b0, len(seen), flush=True)
  v.close()
  out = {"mapped": {}, "unmapped": {}, "hand_names_unmapped": {}}
  for (name, kind), k in sorted(seen.items()):
    try:
      out["mapped"][name] = [sc.unit_class(name), kind, k]
    except sc.UnmappedName:
      out["unmapped"][name] = [kind, k]
  for name, k in hand_names.items():
    try:
      sc.card_k(name)
    except sc.UnmappedName:
      out["hand_names_unmapped"][name] = k
  sys.path.insert(0, str(HERE / "vendor" / "ios" / "server_training"))
  from unit_attributes import U
  out["mapped_class_not_in_shield_table"] = sorted({v_[0] for v_ in out["mapped"].values() if v_[0] and v_[0] not in U})
  json.dump(out, open(HERE / "out" / "probe_units.json", "w"), indent=1)
  print("unmapped", json.dumps(out["unmapped"]), "hand", json.dumps(out["hand_names_unmapped"]),
        "not in U", out["mapped_class_not_in_shield_table"])


if __name__ == "__main__":
  main()
