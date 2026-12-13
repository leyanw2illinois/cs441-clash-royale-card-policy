"""ab_ probe (CPU): ability slots, champion rows, elixir cost of an ability (over 1.5 s, no card play), header fields."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bs_harness as BH, simcore as sc
from crforge_env import LadderConfig, VectorBattle
DECKS = json.load(open(HERE / "out" / "bsd" / "bsd_decks.json"))["decks"]
ids = [int(x) for x in sys.argv[1].split(",")]
n = len(ids)
v = VectorBattle(n, 1, install=str(BH.INSTALL), tables=str(BH.TABLES), config=LadderConfig(decision_ticks=2))
s = v.schema; voc = list(v.vocabulary)
hk = lambda k: np.ravel(s.header[k]).astype(int)
F = {k: hk(k) for k in ("ability_champion", "ability_unit", "ability_state", "ability_cooldown_ms", "ability_charges",
                        "ability_command_ticks", "elixir", "full_bar_ms", "time_ms")}
v.reset(list(range(11, 11 + n)), [DECKS[k]["cf"] for k in ids], [DECKS[k]["cf"] for k in ids],
        slots0=[DECKS[k]["flags"] for k in ids], slots1=[DECKS[k]["flags"] for k in ids])
rng = np.random.default_rng(0)
res = {k: {"cost": [], "cd": set(), "ch": set(), "cmd": set()} for k in ids}
pend = {}
for step in range(int(200 * 10)):
  acts = np.zeros((n, 2), np.int32)
  for i in range(n):
    o = v.observations[i, 0]
    R = res[ids[i]]
    for j in range(2):
      if int(o[F["ability_champion"]][j]) >= 0:
        R["cd"].add(int(o[F["ability_cooldown_ms"]][j]) // 1000); R["ch"].add(int(o[F["ability_charges"]][j])); R["cmd"].add(int(o[F["ability_command_ticks"]][j]))
    if i in pend:
      e0, s0, fbm = pend[i]
      if step - s0 >= 15:
        pend.pop(i)
        e1 = o[F["elixir"]][0]
        if e1 < 99000:
          R["cost"].append(round((e0 + 1.5 * 100000 * 1000 / fbm / 10 * 1.0 - e1) / 10000.0, 1))
        continue
      continue
    m = v.masks[i, 0]
    ab = np.flatnonzero(m[s.first_ability:s.actions])
    if len(ab) and rng.random() < 0.3 and o[F["elixir"]][0] < 50000:
      acts[i, 0] = s.first_ability + int(ab[0])
      pend[i] = (o[F["elixir"]][0], step, int(o[F["full_bar_ms"]][0]))
      continue
    idx = np.flatnonzero(m[1:s.first_ability])
    if len(idx) and rng.random() < 0.2:
      acts[i, 0] = 1 + int(rng.choice(idx))
  v.actions[:] = acts
  v.step()
for k in ids:
  R = res[k]
  print(k, DECKS[k]["name"][:10], "cost", R["cost"][:8], "cd_s", sorted(R["cd"])[:8], "charges", sorted(R["ch"]), "cmd", sorted(R["cmd"])[:5])
