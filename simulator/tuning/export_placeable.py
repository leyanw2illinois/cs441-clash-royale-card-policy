"""Phase 3 A: placeable cells of OUR half with all towers alive, per card of our deck, in our cell convention
(18 x 32, enemy king y = 0, our king y = 31).  Source: crforge's legality mask (mask_version 2 = tiles a card lands on
without being moved), read at ~20 s of an untouched battle (10 elixir, nothing on the field).
  ~/katacr-reproduction/envs/evt/bin/python export_placeable.py   -> out/placeable_cells.json"""
import hashlib, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness
import numpy as np
import simcore as sc
from crforge_env import VectorBattle

v = VectorBattle(1, 1, install=str(harness.INSTALL), tables=str(harness.TABLES))
s = v.schema; voc = list(v.vocabulary)
HAND = np.ravel(s.header['hand_card']).astype(int)
v.set_autoreset(False)
masks = {}
for seed in range(1, 200):
    v.reset([seed], sc.HOG26_CF, sc.BEATDOWN_CF)
    for _ in range(84):
        v.actions[0] = (0, 0); v.step()
    o = v.observations[0, 0]
    for k, cid in enumerate(o[HAND]):
        card = sc.card_k(voc[int(cid)])
        m = sc.seg_to_cell_mask(v.masks[0, 0, 1 + k * 576: 1 + (k + 1) * 576])
        if card in masks:
            assert (masks[card] == m).all(), card
        masks[card] = m.copy()
    if len(masks) == 8:
        break
tick = int(np.ravel(s.field(o, 'tick'))[0])
out = {'tables': '16.635.8', 'crforge_commit': 'a8faf6fec9aa', 'mask_version': int(v.mask_version), 'tick': tick,
       'convention': 'rows[y][x], y 0 = enemy king side, y 31 = our back row, x 0 = left of our screen; 1 = placeable',
       'cards': {c: [''.join('1' if b else '0' for b in row) for row in m] for c, m in sorted(masks.items())}}
json.dump(out, open(HERE / 'out' / 'placeable_cells_raw.json', 'w'), indent=0)
for c, m in sorted(masks.items()):
    own = m[17:]; closed = [(int(x), int(y) + 17) for y, x in zip(*np.nonzero(~own))]
    rows = {}
    for x, y in closed: rows.setdefault(y, []).append(x)
    h = hashlib.sha256(''.join(out['cards'][c]).encode()).hexdigest()[:12]
    print(c, 'open_own', int(own.sum()), 'open_enemy_side', int(m[:17].sum()), 'first_open_row', int(np.nonzero(m.any(1))[0].min()), 'sha', h)
    print('   closed in y>=17 by row:', {y: (min(xs), max(xs), len(xs)) for y, xs in sorted(rows.items())})
v.close()
