"""5a: one battle Hog 2.6 (seat 0) vs beatdown (seat 1), both sides random legal actions."""
import sys, os, time; sys.path.insert(0, os.path.dirname(__file__))
from common import *
import numpy as np
from crforge_env import VectorBattle

def random_legal(masks, rng):
    r = rng.random(masks.shape, dtype=np.float32)
    r[masks == 0] = -1.0
    return r.argmax(-1).astype(np.int32)

def towers(s, obs):
    f = lambda n: int(s.field(obs, n)[0]) if np.ndim(s.field(obs, n)) else int(s.field(obs, n))
    return {k: f(k) for k in ['own_king_hp','own_left_hp','own_right_hp','enemy_king_hp','enemy_left_hp','enemy_right_hp']}

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
rng = np.random.default_rng(seed)
v = VectorBattle(1, 1, install=INSTALL, tables=TABLES)
s = v.schema
print('data_version', v.data_version, 'content_sha', v.content_sha)
v.set_autoreset(False)
v.reset([seed], HOG26, BEATDOWN)
plays = [0, 0]; nm_max = 0; t0 = time.time(); steps = 0
while True:
    a = random_legal(v.masks[0], rng)
    for seat in (0, 1):
        if a[seat] != 0: plays[seat] += 1
    v.actions[0] = a
    v.step()
    steps += 1
    if v.dones[0]: break
    if steps > 20000: print('no end?'); break
info = v.info(0)
o0 = v.observations[0, 0]
print('steps', steps, 'wall_s', round(time.time() - t0, 2))
print('info', info)
print('seat0 towers', towers(s, o0))
print('result field seat0', s.field(o0, 'result'), 'crowns', s.field(o0, 'crowns'), s.field(o0, 'crowns_enemy'))
print('plays attempted', plays)
for seat in (0, 1):
    si = v.seat_info(0, seat); si.pop('action_mask', None); print('seat', seat, si)
print('fault', v.fault(0), 'fault_counts', v.fault_counts())
v.close()
