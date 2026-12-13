"""Frame sanity: trainer plays alone for 40 s; print FL-frame towers and units of seat 0's adapted observation."""
import os, site, sys
from pathlib import Path
SIM = Path.home() / "katacr-reproduction" / "sim"
site.addsitedir(str(SIM / "venv" / "lib" / "python3.11" / "site-packages"))
os.environ.setdefault("JAVA_HOME", str(SIM / "jdk21"))
sys.path.insert(0, str(SIM / "tuning")); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from crforge_env import LadderConfig, VectorBattle
from trainer_bot import TrainerBotV3
import simcore as sc
from fl_seat import FLSeat
v = VectorBattle(1, 1, install=str(SIM / "crforge/env/build/install/env"), tables=str(SIM / "crforge-cache/tables/16.635.8"),
                 config=LadderConfig(decision_ticks=5, max_ticks=8000))
s, voc = v.schema, list(v.vocabulary); H = s.header
v.reset([7], list(sc.HOG26_CF), list(sc.BEATDOWN_CF))
seat = FLSeat(s, voc, 0, sc.HOG26_CF, sc.BEATDOWN_CF, [0] * 8, "probe", 7)
tr = TrainerBotV3(np.random.default_rng([7, 4]))
for step in range(200):
    o0, o1, m1 = v.observations[0, 0], v.observations[0, 1], v.masks[0, 1]
    t = int(o0[H["tick"][0]]) / 20
    ob = seat.observation(o0, v.masks[0, 0])
    if step % 2 == 0:
        n = int(o1[H["entity_count"][0]]); c = s.columns(o1)
        units = [{"name": voc[int(c["row"][j])] if c["row"][j] >= 0 else "?", "side": int(c["side"][j]), "kind": int(c["kind"][j]),
                  "x": float(c["x"][j]), "y": float(c["y"][j]), "hp": int(c["hp"][j])} for j in range(n)]
        a1 = int(tr.act(t, o1[H["elixir"][0]] / 1e4, [voc[int(x)] for x in o1[list(H["hand_card"])]], m1, units) or 0)
    else:
        a1 = 0
    v.actions[:] = np.array([[0, a1]], np.int32); v.step()
    if step in (2, 199):
        print("t", t, "towers", [(tw.owner, tw.tower_kind, tw.position, int(tw.hitpoints)) for tw in ob.towers])
        print("units", [(e.owner, e.entity_kind, e.native_data_global_id, tuple(int(p) for p in e.position),
                         tuple(round(q) for q in e.velocity)) for e in ob.entities][:6])
        m = ob.action_mask.placement_masks
        for k, e in m.items():
            rows = np.array(e["row_major"]); print("slot", k, e["card_id"], "open y range", rows.any(1).nonzero()[0].min(), rows.any(1).nonzero()[0].max())
            break
