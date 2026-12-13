# Minimal: 2-deck battle with per-card levels, stepped with random legal actions.
import os
os.environ.setdefault('JAVA_HOME', os.path.expanduser('~/katacr-reproduction/sim/jdk21'))
import numpy as np
from crforge_env import VectorBattle, SideSetup
SIM = os.path.expanduser('~/katacr-reproduction/sim')
v = VectorBattle(1, 1, install=f'{SIM}/crforge/env/build/install/env',
                 tables=f'{SIM}/crforge-cache/tables/16.635.8')
hog = ['HogRider', 'Musketeer', 'Cannon', 'IceGolemite', 'IceSpirits', 'Skeletons', 'Fireball', 'Log']
bd = ['Giant', 'Balloon', 'DarkWitch', 'DarkPrince', 'Firecracker', 'ElectroWizard', 'Bats', 'Arrows']
me = SideSetup(king_level=15, tower_level=15, card_levels=[15, 16, 14, 13, 13, 13, 14, 14])  # deck order
opp = SideSetup(king_level=15, tower_level=15, card_levels=[15] * 8)
v.set_autoreset(False)
v.reset([42], hog, bd, setup0=me, setup1=opp)   # slots0=[v.schema.slot_evolution,0,...] for an evo slot
s, rng = v.schema, np.random.default_rng(0)
while not v.dones[0]:
    r = rng.random(v.masks[0].shape); r[v.masks[0] == 0] = -1
    v.actions[0] = r.argmax(-1)          # 0 = wait, 1 + slot*576 + row*18 + col = play (seat frame)
    v.step()                             # one decision = 5 ticks (0.25 s)
o = v.observations[0, 0]                 # seat 0 view
print(v.info(0), s.field(o, 'enemy_left_hp'), {k: c[:3] for k, c in s.columns(o).items() if k in ('row', 'x', 'y', 'hp')})
v.close()
