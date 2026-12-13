import sys; sys.path.insert(0, '.')
import numpy as np, bs_harness as BH
from crforge_env import LadderConfig, VectorBattle
v = VectorBattle(1, 1, install=str(BH.INSTALL), tables=str(BH.TABLES), config=LadderConfig(decision_ticks=1, level=11, tower_level=11, max_ticks=8000, mask_version=1, arena='Arena_T'))
s = v.schema
print('HEADER', [k for k in s.header.keys()])
o = v.observations[0, 0]
print('COLS', list(s.columns(o).keys()))
print('ability_slots', s.ability_slots, 'first_ability', s.first_ability, 'actions', s.actions)
print('VMETH', [m for m in dir(v) if not m.startswith('__')])
print('SMETH', [m for m in dir(s) if not m.startswith('__')])
