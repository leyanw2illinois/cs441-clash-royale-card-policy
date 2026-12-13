"""hyb (2026-12-11): print crforge schema codes needed for the mode rule (kinds, flags, entity fields)."""
import sys
import numpy as np
import bs_harness as BH
import simcore as sc
from crforge_env import LadderConfig, VectorBattle
v = VectorBattle(1, 1, install=str(BH.INSTALL), tables=str(BH.TABLES), config=LadderConfig(decision_ticks=1, max_ticks=400))
s = v.schema
print("kinds", s.kinds)
print("flags", s.flags)
print("entity fields", list(s.entity.keys()))
print("scales", {k: s.scales[k] for k in s.scales})
print("cols rows tile_units", s.cols, s.rows, s.tile_units)
print("header keys", [k for k in s.header.keys()][:80])
for a in ("row_names", "rows_names", "entity_rows", "row_name"):
    if hasattr(s, a):
        print(a, type(getattr(s, a)))
print([a for a in dir(s) if not a.startswith("_")])
v.reset([299500], sc.HOG26_CF, sc.HOG26_CF)
for k in range(400):
    v.step()
o = v.observations[0, 0]
n = int(o[int(np.ravel(s.header["entity_count"])[0])])
c = s.columns(o)
print("n", n, {k: np.asarray(c[k][:n]).tolist() for k in list(c.keys())[:12]})
v.close()
