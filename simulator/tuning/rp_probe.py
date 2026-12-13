import sys, json
sys.path.insert(0, '.')
import numpy as np
import bs_harness as BH
import cardnames as cn
from crforge_env import LadderConfig, VectorBattle, SideSetup
d0 = [cn.KEBAB2CF[c] for c in ["hog-rider","fireball","the-log","ice-golem","skeletons","musketeer","cannon","ice-spirit"]]
d1 = [cn.KEBAB2CF[c] for c in ["tesla","archer-queen","royal-ghost","vines","rune-giant","ram-rider","bandit","zap"]]
v = VectorBattle(1, 1, install=str(BH.INSTALL), tables=str(BH.TABLES), config=LadderConfig(decision_ticks=1, level=11, tower_level=11, max_ticks=8000, arena="Arena_T"))
s = v.schema
print("wait", s.wait, "units", s.width_units, s.height_units, "EVO", s.slot_evolution)
print("refusals", s.refusals)
voc = list(v.vocabulary)
for name, sl in (("evo_both", [s.slot_evolution, 0, s.slot_evolution, 0,0,0,0,0]), ("evo_tesla", [s.slot_evolution]+[0]*7), ("evo_ghost", [0,0,s.slot_evolution]+[0]*5), ("plain", [0]*8)):
    try:
        v.reset([466500], [d0], [d1], slots1=[sl], slots0=[[0]*8])
        print(name, "OK")
    except Exception as e:
        print(name, "ERR", str(e)[:300])
v.reset([466500], [d0], [d1], slots1=[[0]*8], slots0=[[0]*8])
o0 = v.observations[0, 0]; o1 = v.observations[0, 1]
h = lambda o, k: [int(o[i]) for i in np.ravel(s.header[k])]
for k in ("tick","elixir","own_left_hp","own_left_max_hp","own_king_max_hp","hand_card","deck","seat","time_ms"):
    print(k, h(o0,k), h(o1,k))
c = s.columns(o0)
n = int(o0[np.ravel(s.header["entity_count"])[0]])
for j in range(n):
    print("ent", {k: int(c[k][j]) for k in ("id","kind","side","row","x","y","hp","max_hp","level")}, voc[int(c["row"][j])])
print("info", dict(zip(s.info.keys(), [int(x) for x in v.infos[0]])))
