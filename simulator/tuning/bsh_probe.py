"""Probe crforge ability actions (agent E): which decks open ability actions, header fields, entity ability_ticks."""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness, simcore as sc
from crforge_env import LadderConfig, VectorBattle

DECKS = json.load(open(HERE / "out" / "bsd" / "bsd_decks.json"))["decks"]
ids = [int(x) for x in sys.argv[1].split(",")]
n = len(ids)
v = VectorBattle(n, 2, install=str(harness.INSTALL), tables=str(harness.TABLES), config=LadderConfig(decision_ticks=5))
s = v.schema
voc = list(v.vocabulary)
print("first_ability", s.first_ability, "ability_slots", s.ability_slots, "ability_ints", s.ability_ints, "actions", s.actions)
print("header abil keys", [k for k in s.header.keys() if "abil" in k or "champ" in k or "hero" in k])
HAND = np.ravel(s.header["hand_card"]).astype(int)
v.reset(list(range(7, 7 + n)), [DECKS[k]["cf"] for k in ids], [sc.HOG26_CF] * n, slots0=[DECKS[k]["flags"] for k in ids])
rng = np.random.default_rng(0)
opened, fired, hdr = Counter(), Counter(), {}
AK = [k for k in s.header.keys() if "abil" in k]
for step in range(int(180 * 4)):
  acts = np.zeros((n, 2), np.int32)
  for i in range(n):
    m = v.masks[i, 0]
    ab = np.flatnonzero(m[s.first_ability:s.actions])
    if len(ab):
      opened[(ids[i], int(ab[0]))] += 1
      if rng.random() < 0.5:
        acts[i, 0] = s.first_ability + int(ab[0]); fired[ids[i]] += 1
        o = v.observations[i, 0]
        hdr.setdefault(ids[i], {k: np.ravel(o[np.ravel(s.header[k]).astype(int)]).tolist() for k in AK})
        continue
    idx = np.flatnonzero(m[1:s.first_ability])
    if len(idx) and rng.random() < 0.3:
      acts[i, 0] = 1 + int(rng.choice(idx))
  v.actions[:] = acts
  v.step()
for i in range(n):
  si = v.seat_info(i, 0)
  print(ids[i], DECKS[ids[i]]["name"], "opened", {k: c for k, c in opened.items() if k[0] == ids[i]}, "fired", fired[ids[i]],
        "hdr", hdr.get(ids[i]), "refusal", si["last_refusal"], "fault", si["fault"])
print("entity fields with ability:", [f for f in s.entity_fields if "abil" in f])
