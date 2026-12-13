"""Synthetic trace in exactly the hyb_trace.py format (version 1), for testing render_hyb.py without the server.
python3 make_synth_trace.py out.trace.json.gz [seconds]"""
import gzip
import json
import math
import sys

import numpy as np

T = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
rng = np.random.default_rng(7)
names = ["KingTower", "PrincessTower", "HogRider", "Musketeer", "Skeleton", "IceGolemite", "Cannon", "FireballSpell",
         "IceGolemiteDeathArea", "LogProjectileRolling", "MusketeerProjectile", "IceSpirits"]
NI = {n: i for i, n in enumerate(names)}
ALIVE, BUILDING, AIR, DEPLOYING = 1, 32, 2, 4
TW_POS = [(3500, 6500), (14500, 6500), (9000, 3000), (3500, 25500), (14500, 25500), (9000, 29000)]
TW_MAX = [3052, 3052, 4824, 3052, 3052, 4824]


def gauss(cx, cy, s, scale=1.0):
    y, x = np.mgrid[0:32, 0:18]
    g = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s))
    g = g / g.sum() * scale
    return [[int(i), round(float(g.flat[i]), 4)] for i in np.flatnonzero(g >= 0.002)]


def lin(t, t0, t1, a, b):
    u = min(max((t - t0) / (t1 - t0), 0.0), 1.0)
    return a + (b - a) * u


frames, ours, fl, plays, events = [], [], [], [], []
hand = ["hog-rider", "musketeer", "ice-golem", "fireball"]
cycle = ["skeletons", "ice-spirit", "cannon", "the-log"]
el = [5.0, 5.0]
mode_prev = "A"
for k in range(int(T * 10) + 1):
    t = round(k * 0.1, 2)
    E = []
    tw = list(TW_MAX)
    tw[3] = int(max(0, lin(t, 9.0, 12.0, 3052, 0)))      # enemy left princess falls at 12 s
    tw[1] = int(lin(t, 8.0, 10.5, 3052, 2400))           # our right princess takes damage
    for j, (x, y) in enumerate(TW_POS):
        if tw[j] > 0:
            E.append([100 + j, 0 if j < 3 else 1, 2, NI["KingTower" if j % 3 == 2 else "PrincessTower"], x, y, tw[j],
                      TW_MAX[j], ALIVE | (64 if j % 3 == 2 else 0), 0, 0])
    if 3.0 <= t < 12.0:      # our hog runs the left lane
        y = lin(t, 3.0, 9.0, 14500, 24000)
        E.append([1, 0, 1, NI["HogRider"], 3600, int(y), int(lin(t, 8, 12, 1696, 200)), 1696, ALIVE,
                  max(0, int(1000 - (t - 3.0) * 1000)), 0])
    if t >= 1.5:             # our musketeer walks up slowly
        E.append([2, 0, 1, NI["Musketeer"], 8500, int(lin(t, 1.5, 20, 4000, 12000)), 720, 720,
                  ALIVE | (DEPLOYING if t < 2.5 else 0), max(0, int((2.5 - t) * 1000)), 0])
    if 5.0 <= t < 11.0:      # enemy hog comes down the right lane -> defence
        y = lin(t, 5.0, 10.0, 19000, 8000)
        E.append([3, 1, 1, NI["HogRider"], 14500, int(y), int(lin(t, 8, 11, 1696, 0)), 1696, ALIVE, 0, 1])
    if 13.0 <= t < 17.0:     # enemy skeletons
        for q in range(3):
            E.append([10 + q, 1, 1, NI["Skeleton"], 8500 + 400 * q, int(lin(t, 13, 17, 17000, 13000)), 81, 81, ALIVE,
                      0, 1])
    if 7.0 <= t < 15.0:      # FL's skeletons (ours) answering
        for q in range(3):
            E.append([20 + q, 0, 1, NI["Skeleton"], 14000 + 400 * q, int(lin(t, 8, 10, 10500, 9000)), 81, 81, ALIVE,
                      0, 0])
    if 10.0 <= t < 20.0:     # our cannon (building)
        E.append([30, 0, 1, NI["Cannon"], 9500, 12500, int(lin(t, 10, 20, 742, 300)), 742, ALIVE | BUILDING, 0, 0])
    if 8.0 <= t < 9.0:       # fireball in flight
        E.append([40, 0, 3, NI["FireballSpell"], 3500, int(lin(t, 8, 9, 6000, 25500)), -1, -1, ALIVE, 0, -1])
    if 9.0 <= t < 9.6:       # an area effect
        E.append([41, 0, 4, NI["IceGolemiteDeathArea"], 3500, 25500, -1, -1, ALIVE, 0, -1])
    if 16.0 <= t < 17.5:     # the log rolling
        E.append([42, 0, 3, NI["LogProjectileRolling"], 9000, int(lin(t, 16, 17.5, 11000, 16000)), -1, -1, ALIVE, 0,
                  -1])
    dfn = any(e[1] == 1 and e[2] == 1 and e[5] < 16000 for e in E)
    mode = "D" if dfn else "A"
    for j in range(2):
        el[j] = min(10.0, el[j] + 0.1 / 2.8)
    frames.append({"t": t, "tick": 2 * k, "mode": mode, "el": [round(el[0], 3), round(el[1], 3)], "hand": list(hand),
                   "hpend": [0, 0, 0, 0], "next": cycle[0], "tw": tw[:3] + tw[3:], "twmax": TW_MAX, "e": E})
    if mode == "D" and mode_prev == "A":
        pass
    mode_prev = mode
    # our model's free looks every 0.1 s from 0.7 s
    if t >= 0.7:
        p = 0.03 + 0.06 * (0.5 + 0.5 * math.sin(t * 1.3))
        pc = np.array([0.5 + 0.3 * math.sin(t), 0.2, 0.15, 0.15]); pc = np.clip(pc, 0.01, None); pc /= pc.sum()
        pick = int(np.argmax(pc))
        cx, cy = (3, 17) if t < 10 else (14, 18)
        ours.append({"t": t, "t_p": round(max(0, t - 0.2), 2), "p": round(p, 5), "tau": 0.055, "hand": list(hand),
                     "pc": [round(float(q), 4) for q in pc], "pick": pick, "card": hand[pick], "cell": [cx, cy],
                     "legal_mass": 0.93, "heat": gauss(cx + 0.3 * math.sin(t * 3), cy, 1.2 + 0.4 * math.sin(t)),
                     "play": p >= 0.055, "reason": "play" if p >= 0.055 else "timing_below_threshold", "mode": mode,
                     "el": el[0], "sup": p >= 0.055 and mode == "D"})
    if t >= 4.5 and abs(t * 4 - round(t * 4)) < 1e-6:
        g = 0.3 + 0.5 * (0.5 + 0.5 * math.sin(t * 0.9 + 1))
        cx, cy = (14, 22) if t < 12 else (8, 20)
        fl.append({"t": t, "gate": round(g, 5), "act": g > 0.5, "cards": {"skeletons": 0.55, "the-log": 0.25,
                                                                          "cannon": 0.2},
                   "top": "skeletons", "cell": [cx, cy], "heat": gauss(cx, cy, 1.5), "mode": mode,
                   "exec": g > 0.5 and mode == "D", "ret": ["skeletons", cx, cy] if g > 0.5 else None, "ok": True,
                   "row_src": "synthetic"})


def play(t, seat, who, mode, card, x, y):
    xx, yy = (x, y) if seat == 0 else (17 - x, 31 - y)
    plays.append({"t": t, "seat": seat, "who": who, "mode": mode, "card": card, "x": xx, "y": yy, "x_raw": x,
                  "y_raw": y})


play(1.0, 0, "model", "A", "musketeer", 8, 29)
play(2.0, 0, "model", "A", "hog-rider", 3, 17)
play(4.0, 1, "fl", None, "hog-rider", 3, 14)
play(7.0, 0, "fl", "D", "skeletons", 14, 22)
play(8.0, 0, "model", "A", "fireball", 3, 6)
play(9.0, 0, "fl", "D", "cannon", 9, 19)
play(12.6, 1, "fl", None, "skeletons", 9, 15)
play(14.0, 0, "fl", "D", "ice-golem", 8, 18)
play(16.0, 0, "fl", "D", "the-log", 9, 20)
play(18.0, 0, "model", "A", "ice-spirit", 3, 17)
events += [{"t": 5.9, "type": "commit", "card": "fireball", "x": 4, "y": 7, "t_look": 5.9, "submit_t": 6.5},
           {"t": 6.5, "type": "dropped", "card": "fireball", "x": 4, "y": 7, "t_look": 5.9},
           {"t": 7.1, "type": "our_sup", "n": 1}, {"t": 2.2, "type": "fl_sup", "n": 1}]
res = {"seed": 8102269, "t_end": T, "winner": 0, "result": 1.0, "crowns_for": 1, "crowns_against": 0}
trace = {"version": 1,
         "meta": {"run": "SYNTHETIC", "seed": 8102269, "agent": "A", "opp": "general", "seat": 0, "rule_y": 16000,
                  "lo": 8102250, "hi": 8102299, "specs": [{"kind": "hyb", "fl": "spec2", "fl_mode": "D"},
                                                          {"kind": "fl", "fl": "general"}],
                  "replay_mode": "synthetic", "replay_seeds": [0, 0], "n_envs": 1, "every_ticks": 2,
                  "heat_min": 0.002, "tau_ours": 0.055, "fl_gate": 0.5, "fl_mode": "D", "fl_net": "spec2",
                  "flag_bits": {"alive": 1, "air": 2, "deploying": 4, "building": 32, "king": 64},
                  "kinds": {"character": 1, "tower": 2, "projectile": 3, "area": 4},
                  "cell_frame": "x col 0..17, y 0..31 (0 = enemy back line), agent seat frame",
                  "entity_frame": "milli-tiles, agent seat frame, own king Y=3000"},
         "names": names, "frames": frames, "ours": ours, "fl": fl, "plays": plays, "events": events, "result": res,
         "recorded": res, "check": {"reproduced": True, "diffs": [], "mode": "synthetic", "diag": {}}}
with gzip.open(sys.argv[1], "wt") as f:
    json.dump(trace, f, separators=(",", ":"))
print("wrote", sys.argv[1], len(frames), "frames")
