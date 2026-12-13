import io, json, lzma, pickletools, sys, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.home() / 'katacr-reproduction/KataCR'))
from katacr.constants.label_list import idx2unit
DECK = {0, 2, 3, 4, 5, 7, 8, 10}
OK_GLOBALS = {'numpy dtype', 'numpy ndarray', 'numpy.core.multiarray _reconstruct'}
def globs(raw):
  hl = int.from_bytes(raw[8:10], 'little'); start = 10 + hl; g = set(); s = []
  for op, arg, _ in pickletools.genops(io.BytesIO(raw[start:])):
    if 'UNICODE' in op.name or 'STRING' in op.name: s = (s + [arg])[-2:]
    if op.name == 'GLOBAL': g.add(arg)
    if op.name == 'STACK_GLOBAL': g.add(' '.join(map(str, s)))
  return g
rows = []
for path in sorted(Path(sys.argv[1]).rglob('*.npy.xz')):
  raw = lzma.open(path).read(); g = globs(raw)
  if not g <= OK_GLOBALS:
    rows.append({'file': str(path), 'skipped_unsafe_globals': sorted(g)}); continue
  d = np.load(io.BytesIO(raw), allow_pickle=True).item(); S, A = d['state'], d['action']
  t = [s['time'] for s in S if s.get('time') is not None]
  cards = {int(c) for s in S for c in s['cards'][1:]}
  plays = [i for i, a in enumerate(A) if a['card_id']]
  opp = collections.Counter()
  for s in S[::10]: opp.update({idx2unit[int(u['cls'])] for u in s['unit_infos'] if u.get('bel') == 1 and u.get('cls') is not None})
  rows.append({'file': str(path.relative_to(sys.argv[1])), 'frames': len(S), 'time_min': min(t) if t else None, 'time_max': max(t) if t else None,
    'elixir_none': sum(s.get('elixir') is None for s in S) / len(S), 'deck_cards_seen': len(cards & DECK), 'plays': len(plays),
    'empty_plays': sum(int(S[i]['cards'][A[i]['card_id']]) == 1 for i in plays), 'opp_units': [k for k, _ in opp.most_common(8) if 'tower' not in k]})
  print(json.dumps(rows[-1])[:200], flush=True)
Path(sys.argv[2]).write_text(json.dumps(rows, indent=1))
