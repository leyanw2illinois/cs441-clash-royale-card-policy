"""5f: (i) lone Giant vs undefended princess tower; (ii) same Giant with a Cannon pull."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from common import *
import numpy as np
from crforge_env import VectorBattle
v = VectorBattle(1, 1, install=INSTALL, tables=TABLES)
s = v.schema; voc = v.vocabulary
nm = lambda i: voc[int(i)] if 0 <= int(i) < len(voc) else str(int(i))
H = lambda o, k: np.asarray(s.field(o, k)).ravel()
SLOT = 576
D0 = ['Giant', 'Knight', 'Archer', 'Musketeer', 'Skeletons', 'IceSpirits', 'Fireball', 'Log']
D1 = ['Cannon', 'Knight', 'Archer', 'Musketeer', 'Skeletons', 'IceSpirits', 'Fireball', 'Log']

def slot_of(o, card):
    h = H(o, 'hand_card'); k = np.flatnonzero(h == v.card_id(card)); return int(k[0]) if len(k) else None

def nearest_open(m, k, col, row):
    seg = m[1 + k * SLOT: 1 + (k + 1) * SLOT]; idx = np.flatnonzero(seg)
    if not len(idx): return None
    r, c = idx // 18, idx % 18; j = np.argmin((r - row) ** 2 + (c - col) ** 2)
    return 1 + k * SLOT + int(idx[j])

def scenario(pull, cannon_trigger_y=None, label=''):
    v.set_autoreset(False)
    for seed in range(1, 500):  # a seed whose opening hands hold Giant (seat 0) and Cannon (seat 1)
        v.reset([seed], D0, D1)
        if slot_of(v.observations[0, 0], 'Giant') is not None and slot_of(v.observations[0, 1], 'Cannon') is not None: break
    giant_given = False; cannon_given = False; cannon_tile = None
    print('=====', label)
    for d in range(400):
        o0, o1 = v.observations[0, 0], v.observations[0, 1]; a0 = a1 = 0
        if not giant_given:
            k = slot_of(o0, 'Giant'); a0 = nearest_open(v.masks[0, 0], k, 3, 14) or 0
            if a0: giant_given = True; print('giant action decode', s.decode(a0), 'tick', H(o0, 'tick')[0])
        n = int(H(o0, 'entity_count')[0]); c = s.columns(o0)
        g = [j for j in range(n) if nm(c['row'][j]) == 'Giant']
        if pull and not cannon_given and g and c['y'][g[0]] >= cannon_trigger_y:
            k = slot_of(o1, 'Cannon')
            if d == 0 or k is None: pass
            else:
                m = v.masks[0, 1]; seg = m[1 + k * SLOT: 1 + (k + 1) * SLOT]; rows = np.flatnonzero(seg) // 18
                river_row = int(rows.max())  # last own row a building may go (seat-1 frame)
                a1 = nearest_open(m, k, 10, river_row - 3) or 0
                if a1: cannon_given = True; print('cannon action decode (seat1 frame slot,col,row)', s.decode(a1), 'max own building row', river_row, 'tick', H(o0, 'tick')[0], 'giant y (seat0 frame)', int(c['y'][g[0]]))
        v.actions[0] = (a0, a1); v.step()
        o0 = v.observations[0, 0]; n = int(H(o0, 'entity_count')[0]); c = s.columns(o0)
        ids = {int(c['id'][j]): nm(c['row'][j]) for j in range(n)}
        tick = int(H(o0, 'tick')[0])
        if tick % 50 == 0 or v.dones[0]:
            g = [j for j in range(n) if nm(c['row'][j]) == 'Giant']
            gs = (f"giant x={int(c['x'][g[0]])} y={int(c['y'][g[0]])} hp={int(c['hp'][g[0]])} state={s.state_names[int(c['state'][g[0]])] if int(c['state'][g[0]]) >= 0 else -1} target={ids.get(int(c['target'][g[0]]), int(c['target'][g[0]]))}" if g else 'giant gone')
            cn = [j for j in range(n) if nm(c['row'][j]) == 'Cannon']
            cs = f" cannon x={int(c['x'][cn[0]])} y={int(c['y'][cn[0]])} hp={int(c['hp'][cn[0]])}" if cn else ''
            print(f"t={tick/20:5.1f}s enemyL={H(o0,'enemy_left_hp')[0]} enemyK={H(o0,'enemy_king_hp')[0]} {gs}{cs}")
        if v.dones[0] or (d > 60 and not [j for j in range(n) if nm(c['row'][j]) == 'Giant']): break

scenario(False, label='(i) lone Giant, no defence')
scenario(True, cannon_trigger_y=13000, label='(ii) Cannon placed when Giant y>=13000 (just before river)')
scenario(True, cannon_trigger_y=17500, label='(ii-b) Cannon placed late, Giant already across river y>=17500')
v.close()
