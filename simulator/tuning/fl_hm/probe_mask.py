"""fl_hm (NEW): probe the placement-mask frames: crforge seat-0 mask rows, the adapter's FL placement mask and FL's
model-frame placement for each hand card, on a fresh battle with the replay's decks (both seats wait)."""
import os, sys
sys.path.insert(0, '.')
sys.path.insert(1, 'fl_hm')
import numpy as np
import bs_harness as BH
from crforge_env import LadderConfig, VectorBattle
import flsh_lib
cfg = LadderConfig(decision_ticks=1, level=11, tower_level=11, max_ticks=8000, mask_version=int(os.environ.get('FLSH_MASKV', '1')), arena='Arena_T')
v = VectorBattle(1, 1, install=str(BH.INSTALL), tables=str(BH.TABLES), config=cfg)
v.set_autoreset(False)
s = v.schema
voc = list(v.vocabulary)
d0 = ['Cannon', 'IceSpirits', 'Log', 'Skeletons', 'HogRider', 'Fireball', 'IceGolemite', 'Musketeer']
d1 = ['GiantBuffer', 'ArcherQueen', 'Assassin', 'Zap', 'RamRider', 'Vines', 'Tesla', 'Ghost']
v.reset([466500], [d0], [d1], slots1=[[0, 0, 0, 0, 0, 0, 1, 1]], slots0=[[0] * 8])
S = flsh_lib.Shadow('fl_general', s, voc, d0, d1, [0] * 8, 466500, 'cuda')
HAND = np.ravel(s.header['hand_card']).astype(int)
HP = np.ravel(s.header['hand_pending']).astype(int)
for t in range(0, 401):
    o = v.observations[0, 0]
    hand = [voc[int(c)] for c in o[HAND]]
    if t % 5 == 0:
        S.step(o, v.masks[0, 0], t, hand, [int(o[j]) for j in HP], {})
    if t == 400:
        m = np.asarray(v.masks[0, 0])
        x = S.x
        ob = S.G.last_ob
        for sl in range(4):
            seg = m[1 + sl * 576: 1 + (sl + 1) * 576].reshape(32, 18)
            rows = sorted(set(np.nonzero(seg)[0].tolist()))
            pm = ob.action_mask.placement_masks.get(str(sl))
            nat_rows = sorted(set(np.nonzero(np.array(pm['row_major']))[0].tolist())) if pm else None
            cs = [c for c in range(len(x['slot'])) if x['slot'][c] == sl and x['present'][c] and x['variant'][c] == 0]
            mrows = sorted(set(np.nonzero(x['placement'][cs[0]])[0].tolist())) if cs else None
            print('slot', sl, hand[sl], 'screen y rows open (31-row):', sorted(set((31 - np.nonzero(seg)[0]).tolist())), 'cells', int(seg.sum()))
            print('slot', sl, hand[sl], 'crforge seat-0 mask rows', rows[:3], '..', rows[-3:], len(rows),
                  '| adapter native rows', (nat_rows[:3], nat_rows[-3:]) if nat_rows else None,
                  '| FL model rows', (mrows[:3], mrows[-3:]) if mrows else None)
        print('last act', S.rows[-1]['act'] if S.rows else None, 'p_act', S.rows[-1]['p_act'] if S.rows else None)
        # legality probe: try the Hog (if in hand) at seat tile (1, 14) i.e. screen (1, 17)
        break
    v.step(np.full((1, 2), s.wait, np.int32))
# where does crforge put a seat-0 play at seat tile (col, row) = (1, 14)?  play it and look at the spawn
k = next((i for i, c in enumerate(hand) if c in ('HogRider', 'Musketeer', 'IceGolemite', 'Skeletons', 'IceSpirits', 'Cannon')), None)
a = np.full((1, 2), s.wait, np.int32)
a[0, 0] = s.play(k, 1, 14)
before = set()
c = s.columns(v.observations[0, 0]); n = int(v.observations[0, 0][np.ravel(s.header['entity_count'])[0]])
before = {int(c['id'][j]) for j in range(n)}
v.step(a)
for t in range(40):
    v.step(np.full((1, 2), s.wait, np.int32))
o = v.observations[0, 0]
c = s.columns(o); n = int(o[np.ravel(s.header['entity_count'])[0]])
print('played', hand[k], 'at seat tile (1,14); new units (name, side, x, y) in seat-0 obs:',
      [(voc[int(c['row'][j])], int(c['side'][j]), int(c['x'][j]), int(c['y'][j])) for j in range(n) if int(c['id'][j]) not in before])
o1 = v.observations[0, 1]
c = s.columns(o1); n = int(o1[np.ravel(s.header['entity_count'])[0]])
print('same units in seat-1 obs:', [(voc[int(c['row'][j])], int(c['side'][j]), int(c['x'][j]), int(c['y'][j])) for j in range(n) if int(c['id'][j]) not in before])
