"""Compact table of the timing results (out/t_*.json).  Usage: summ_t.py [NAME ...]"""
import json
import sys
from pathlib import Path

out = Path(__file__).resolve().parent / "out"
names = sys.argv[1:] or sorted(p.stem for p in out.glob("t_*.json") if not p.stem.startswith(("t_calib", "t_probe")))
print("name | all: auc ap logloss | resp(<=4s): auc ap logloss | idle: auc logloss")
for n in names:
  r = json.loads((out / f"{n}.json").read_text())
  f = lambda s, m: f"{r[s][m][0]:.4f}[{r[s][m][1]:.4f},{r[s][m][2]:.4f}]"
  print(f"{n} | {f('all', 'auc')} {r['all']['ap'][0]:.4f} {f('all', 'logloss')} | {f('resp', 'auc')} {r['resp']['ap'][0]:.4f} {f('resp', 'logloss')} | {r['idle']['auc'][0]:.4f} {r['idle']['logloss'][0]:.4f}")
