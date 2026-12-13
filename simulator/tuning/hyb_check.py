"""hyb: compare per-seed G of a hyb run of X vs FL General with the xi_r1 gate (out/xi/full/gate/xi_r1/gate.json)."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ref = json.load(open(HERE / "out/xi/full/gate/xi_r1/gate.json"))["per_seed_G"]
d = Path(sys.argv[1])
n = same = 0
diffs = []
for line in open(d / "games.jsonl"):
    g = json.loads(line)
    te = g["towers_end"]
    own = sum(max(0, te[k]) for k in ("own_left_hp", "own_right_hp", "own_king_hp"))
    en = sum(max(0, te[k]) for k in ("enemy_left_hp", "enemy_right_hp", "enemy_king_hp"))
    G = (own - en) / 1000.0 + 2.0 * (g["crowns_for"] - g["crowns_against"])
    r = ref.get(str(g["seed"]))
    n += 1
    same += int(r is not None and abs(r - G) < 0.0015)
    if len(diffs) < 6:
        diffs.append((g["seed"], round(G, 3), r, len(g["plays"]), g["mode"]["def_ticks"], g["mode"]["att_ticks"], len(g["hogs"]), g.get("n_fl_err")))
print("n", n, "same G as gate", same)
for x in diffs:
    print(x)
