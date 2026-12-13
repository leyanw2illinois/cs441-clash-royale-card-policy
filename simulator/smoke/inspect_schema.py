import sys; sys.path.insert(0, __import__('os').path.dirname(__file__))
from common import *
from crforge_env import VectorBattle
v = VectorBattle(1, 1, install=INSTALL, tables=TABLES)
print('PUBLIC', [a for a in dir(v) if not a.startswith('_')])
s = v.schema
print('SCHEMA', [a for a in dir(s) if not a.startswith('_')])
print('HEADER', list(s.header.keys()))
print('ENTITY', list(s.entity.keys()))
print('INFO', list(s.info.keys()))
print('FLAGS', dict(s.flags) if hasattr(s,'flags') else None)
print('REFUSALS', dict(s.refusals) if hasattr(s,'refusals') else None)
print('STATES', list(s.state_names))
print('SIZES actions', s.actions, 'obs', v.observations.shape, 'mask', v.masks.shape)
v.reset([1], HOG26, BEATDOWN)
print('SEATINFO', v.seat_info(0, 0))
print('INFOREC', v.info(0))
v.close()
