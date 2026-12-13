import sys; sys.path.insert(0, '.')
import bs_harness as BH
from crforge_env import LadderConfig, VectorBattle
v = VectorBattle(1, 1, install=str(BH.INSTALL), tables=str(BH.TABLES), config=LadderConfig(decision_ticks=1, level=11, tower_level=11, max_ticks=8000, mask_version=1, arena='Arena_T'))
B = list(v.buff_names() if callable(v.buff_names) else v.buff_names)
print(len(B), 214, B[214], 226, B[226])
import json
R = json.load(open(BH.TABLES / 'character_buffs.json'))['rows'] if hasattr(BH.TABLES, '__truediv__') else None
for n in (B[214], B[226]):
    c = R.get(n, {}).get('columns', {}) if R else {}
    print(n, {k: v_ for k, v_ in c.items() if any(s in k.lower() for s in ('speed', 'stun', 'freeze', 'attack', 'target', 'time', 'immob', 'invis'))})
