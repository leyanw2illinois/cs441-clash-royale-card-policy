"""5c: per-card levels via SideSetup; verify towers' and units' max HP against the default (level 11)."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from common import *
import numpy as np
from crforge_env import VectorBattle, SideSetup

v = VectorBattle(1, 1, install=INSTALL, tables=TABLES)
s = v.schema
voc = v.vocabulary
print('vocabulary type', type(voc).__name__, (list(voc.items())[:3] if hasattr(voc, 'items') else list(voc)[:3]))
def name_of(i):
    try:
        if hasattr(voc, 'items'):
            inv = {vv: kk for kk, vv in voc.items()} if not isinstance(next(iter(voc.values())), str) else voc
            return inv.get(int(i), str(i))
        return voc[int(i)]
    except Exception as e:
        return str(i)

OURS = SideSetup(king_level=15, tower_level=15, card_levels=[15, 16, 14, 13, 13, 13, 14, 14])  # HOG26 order
THEIRS = SideSetup(king_level=15, tower_level=15, card_levels=[15] * 8)
SLOT = 576

def play_all(setup0, setup1, label):
    v.set_autoreset(False)
    v.reset([3], HOG26, BEATDOWN, setup0=setup0, setup1=setup1)
    o = v.observations[0, 0]
    tw = {k: int(np.asarray(s.field(o, k)).ravel()[0]) for k in ['own_king_max_hp', 'own_left_max_hp', 'enemy_king_max_hp', 'enemy_left_max_hp']}
    print(label, 'towers', tw, 'deck_level', np.asarray(s.field(o, 'deck_level')).ravel().tolist())
    seen = {}
    todo = set(v.card_id(c) for c in HOG26 if c not in ('Fireball', 'Log'))
    rng = np.random.default_rng(0)
    for d in range(700):
        o = v.observations[0, 0]; m = v.masks[0, 0]
        a0 = 0
        hand = np.asarray(s.field(o, 'hand_card')).ravel()
        want = [k for k in range(4) if hand[k] in todo]
        order = want if want else ([] if any(e >= 0 for e in []) else list(range(4)))
        if want and not any(m[1 + k * SLOT: 1 + (k + 1) * SLOT].any() for k in want):
            order = []  # wait for elixir for a card not yet played
        for k in order:
            seg = m[1 + k * SLOT: 1 + (k + 1) * SLOT]
            if seg.any():
                # own half, middle rows, to keep units alive a while
                idx = np.flatnonzero(seg); rows = idx // 18
                pick = idx[(rows >= 5) & (rows <= 12)] if ((rows >= 5) & (rows <= 12)).any() else idx
                a0 = 1 + k * SLOT + int(rng.choice(pick)); todo.discard(hand[k]); break
        v.actions[0] = (a0, 0); v.step()
        o = v.observations[0, 0]
        n = int(np.asarray(s.field(o, 'entity_count')).ravel()[0]); c = s.columns(o)
        for j in range(n):
            if c['side'][j] == 0 and c['max_hp'][j] > 0:
                nm = name_of(c['row'][j])
                if nm not in seen: seen[nm] = (int(c['level'][j]), int(c['max_hp'][j]))
        if v.dones[0]: break
    print(label, 'own entities (row: level, max_hp)', seen)
    return seen

a = play_all(OURS, THEIRS, 'LEVELS')
b = play_all(None, None, 'DEFAULT')
for k in sorted(set(a) | set(b)):
    print(f'{k:22s} levelled={a.get(k)} default={b.get(k)}')
v.close()
