"""dg_: card costs per deck (hand_cost as crforge shows it, KataCR names) and the elixir clock with no plays."""
import sys, json, site, os
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
SIM = Path.home() / 'katacr-reproduction' / 'sim'
site.addsitedir(str(SIM / 'venv' / 'lib' / 'python3.11' / 'site-packages'))
os.environ.setdefault('JAVA_HOME', str(SIM / 'jdk21'))
sys.path.insert(0, str(HERE))
import simcore as sc
from crforge_env import VectorBattle, LadderConfig
DECKS = json.load(open(HERE / 'out' / 'bsd' / 'bsd_decks.json'))['decks']
v = VectorBattle(16, 2, install=str(SIM / 'crforge' / 'env' / 'build' / 'install' / 'env'),
                 tables=str(SIM / 'crforge-cache' / 'tables' / '16.635.8'), config=LadderConfig(decision_ticks=2, max_ticks=400 * 20))
s = v.schema; voc = list(v.vocabulary)
out = {'costs': {}, 'clock': []}
for k, d in enumerate(DECKS):
    C = {}
    for rep in range(4):
        v.reset([478000 + 100 * k + 16 * rep + i for i in range(16)], d['cf'], DECKS[0]['cf'], slots0=d['flags'], slots1=[0] * 8)
        for i in range(16):
            o = v.observations[i, 0]
            for c, q in zip(np.ravel(s.field(o, 'hand_card')), np.ravel(s.field(o, 'hand_cost'))):
                C[sc.card_k(voc[int(c)])] = int(q)
    out['costs'][d['name']] = C
v.reset([478999] * 16, DECKS[0]['cf'], DECKS[0]['cf'])
for st in range(0, 2 * 60 * 10 * 4):
    if st % 10 == 0:
        o = v.observations[0, 0]
        out['clock'].append([int(s.field(o, 'tick')) / 20.0, int(s.field(o, 'elixir')) / 10000.0])
    v.step(np.zeros((16, 2), np.int32))
    if v.dones[0]: break
(HERE / 'out' / 'dg' / 'costs.json').write_text(json.dumps(out))
print(json.dumps(out['costs'])[:3000])
print([c for c in out['clock'] if c[0] in (0.0, 1.0, 2.0, 2.8, 5.0, 10.0, 119.0, 121.0, 125.0, 180.0, 185.0, 190.0)])
