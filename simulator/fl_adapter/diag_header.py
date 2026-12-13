"""2026-12-08 diag: raw crforge clock / elixir header values over an idle game (no plays)."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tuning")); sys.path.insert(0, str(HERE))
import harness
import numpy as np
import simcore as sc
from crforge_env import LadderConfig, VectorBattle
v = VectorBattle(1, 1, install=str(harness.INSTALL), tables=str(harness.TABLES), config=LadderConfig(decision_ticks=20, max_ticks=400 * 20))
s = v.schema
v.reset([460000], list(sc.HOG26_CF), list(sc.HOG26_CF))
K = ["tick", "time_ms", "section", "section_type", "section_left_ms", "full_bar_ms", "overtime", "elixir", "elixir_reserved", "play_open_in_ticks", "play_delay_ticks", "decision_ticks"]
for step in range(400):
    o = v.observations[0, 0]
    tk = int(o[s.header["tick"][0]])
    if tk % 400 == 0 or tk in (20, 40, 60, 80, 100):
        print(" ".join(k + ":" + str(int(o[s.header[k][0]])) for k in K), flush=True)
    v.actions[:] = 0
    v.step()
    if v.dones[0]:
        o = v.observations[0, 0]
        print("END", " ".join(k + ":" + str(int(o[s.header[k][0]])) for k in K)); break
