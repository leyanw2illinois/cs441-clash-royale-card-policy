"""5d: decode one observation mid-battle for both seats; frame convention; play->unit delay."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from common import *
import numpy as np
from crforge_env import VectorBattle
v = VectorBattle(1, 1, install=INSTALL, tables=TABLES)
s = v.schema; voc = v.vocabulary
nm = lambda i: voc[int(i)] if 0 <= int(i) < len(voc) else str(int(i))
H = lambda o, k: np.asarray(s.field(o, k)).ravel()
print('scales', {k: s.scales[k] for k in list(s.scales)[:40]} if hasattr(s.scales, 'keys') else s.scales)
print('kinds', s.kinds, 'decision_ticks/play_delay', s.play_delay_ticks)
print('tile_units', s.tile_units, 'width/height units', s.width_units, s.height_units)

def show(o, seat):
    print(f'--- seat {seat}: tick', H(o,'tick')[0], 'time_ms', H(o,'time_ms')[0], 'elixir', H(o,'elixir')[0], 'enemy_elixir', H(o,'enemy_elixir')[0])
    print(' hand', [nm(c) for c in H(o,'hand_card')], 'cost', H(o,'hand_cost').tolist(), 'next', nm(H(o,'next_card')[0]))
    print(' towers own K/L/R', H(o,'own_king_hp')[0], H(o,'own_left_hp')[0], H(o,'own_right_hp')[0], ' enemy K/L/R', H(o,'enemy_king_hp')[0], H(o,'enemy_left_hp')[0], H(o,'enemy_right_hp')[0])
    n = int(H(o,'entity_count')[0]); c = s.columns(o)
    for j in range(n):
        print(f'  {nm(c["row"][j]):18s} kind={int(c["kind"][j])} side={int(c["side"][j])} x={int(c["x"][j])} y={int(c["y"][j])} hp={int(c["hp"][j])}/{int(c["max_hp"][j])} state={s.state_names[int(c["state"][j])] if 0 <= int(c["state"][j]) < len(s.state_names) else int(c["state"][j])} lvl={int(c["level"][j])}')

v.set_autoreset(False)
v.reset([11], HOG26, BEATDOWN)
rng = np.random.default_rng(5)
# phase 1: seat 0 plays HogRider at tile (col 3,row 14) as soon as possible; measure appearance delay
hog = v.card_id('HogRider'); played_tick = None; appear_tick = None
for d in range(400):
    o0 = v.observations[0, 0]; m0 = v.masks[0, 0]
    a0 = 0
    hand = H(o0, 'hand_card')
    if played_tick is None and hog in hand:
        k = int(np.flatnonzero(hand == hog)[0]); act = s.play(k, 3, 14)
        if m0[act]: a0 = act; played_tick = int(H(o0,'tick')[0]); print('PLAY hog action', act, 'decode', s.decode(act), 'at tick', played_tick)
    v.actions[0] = (a0, 0); v.step()
    if played_tick is not None and appear_tick is None:
        o = v.observations[0, 0]; n = int(H(o,'entity_count')[0]); c = s.columns(o)
        hs = [j for j in range(n) if nm(c['row'][j]) == 'HogRider']
        if hs:
            appear_tick = int(H(o,'tick')[0]); j = hs[0]
            print('HOG appears at tick', appear_tick, 'delay', appear_tick - played_tick, 'seat0 x,y', int(c['x'][j]), int(c['y'][j]), 'state', s.state_names[int(c['state'][j])])
            o1 = v.observations[0, 1]; n1 = int(H(o1,'entity_count')[0]); c1 = s.columns(o1)
            for j1 in range(n1):
                if nm(c1['row'][j1]) == 'HogRider': print('   same hog in seat1 frame x,y', int(c1['x'][j1]), int(c1['y'][j1]), 'side field', int(c1['side'][j1]))
    if appear_tick is not None and d > 120: break
# phase 2: random legal both sides to mid battle
for d in range(300):
    r = rng.random(v.masks[0].shape); r[v.masks[0] == 0] = -1; r[:, 0] += 0.97
    v.actions[0] = r.argmax(-1); v.step()
    if v.dones[0]: break
show(v.observations[0, 0], 0)
show(v.observations[0, 1], 1)
print('header first_side / decision_ticks', H(v.observations[0,0],'decision_ticks')[0], H(v.observations[0,0],'play_delay_ticks')[0])
v.close()
