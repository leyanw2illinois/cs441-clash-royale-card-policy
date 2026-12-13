"""anat (2026-12-09): hog-push anatomy from an anat_trace.py run.  python anat_tr2.py RUN_DIR
For every Hog Rider play (both seats): the Hog unit is matched (first new HogRider entity of that side seen 0.5-2.5 s
after the play), followed until it disappears; 'connect' = it came within 2.6 tiles of an enemy tower centre;
hog tower damage = tower HP drops >= 150 at ticks where the hog is within 2.6 tiles of that tower (one hit ~ 260 HP).
Defence = the defender's plays from 1 s before to 6 s after the hog play; 'building' = a Cannon entity of the
defender alive within 7 tiles of the hog's lane when the hog crosses the river.  Writes out/anat/tr2_<run>.json.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "anat"
COST = {"hog-rider": 4, "musketeer": 4, "cannon": 3, "ice-golem": 2, "ice-spirit": 1, "skeletons": 1, "fireball": 4,
        "the-log": 2}


def phase(t):
    return "single" if t < 120 else ("double" if t < 180 else "ot")


def main():
    d = Path(sys.argv[1])
    gs = {}
    for line in open(d / "games.jsonl"):
        g = json.loads(line)
        if not g.get("fault"):
            gs[g["seed"]] = g
    z = np.load(d / "trace.npz"); meta = json.load(open(d / "trace_meta.json"))
    T, E = z["ticks"], z["ents"]; voc = meta["vocabulary"]
    ci = {k: i for i, k in enumerate(meta["ents_cols"])}
    rows = defaultdict(list)
    musk_dmg = {"us": Counter(), "fl": Counter()}
    musk_origin = {"us": Counter(), "fl": Counter()}
    for seed, g in gs.items():
        Tm = T[T[:, 0] == seed]; Tm = Tm[np.argsort(Tm[:, 1])]
        tk = Tm[:, 1]
        Eg = E[E[:, ci["seed"]] == seed]
        Eg = Eg[np.argsort(Eg[:, ci["tick"]], kind="stable")]
        ut, st = np.unique(Eg[:, ci["tick"]], return_index=True)
        snaps = {int(tt): Eg[st[j]: (st[j + 1] if j + 1 < len(st) else len(Eg))] for j, tt in enumerate(ut)}
        stk = np.array(sorted(snaps))
        S0 = snaps[int(stk[0])]
        towers = {}
        for r in S0:
            if r[ci["kind"]] == 2:
                cx, cy = r[ci["x"]] / 1000.0, 32 - r[ci["y"]] / 1000.0
                mine = r[ci["side"]] == 0
                col = (4 if mine else 7) if abs(cx - 9) < 2 else ((2 if cx < 9 else 3) if mine else (5 if cx < 9 else 6))
                towers[col] = (cx, cy, "us" if mine else "fl", int(r[ci["id"]]))
        tower_ids = set(v[3] for v in towers.values())
        # unit tracks: id -> list of (tick, name, side, cx, cy)
        track = defaultdict(list)
        for tt in stk:
            for r in snaps[int(tt)]:
                if r[ci["kind"]] in (1, 2) and int(r[ci["id"]]) not in tower_ids:
                    track[int(r[ci["id"]])].append((int(tt), voc[int(r[ci["row"]])], "us" if r[ci["side"]] == 0 else "fl",
                                                    r[ci["x"]] / 1000.0, 32 - r[ci["y"]] / 1000.0))
        first_seen = sorted((v[0][0], uid) for uid, v in track.items())
        drops = {col: -np.diff(Tm[:, col], prepend=Tm[0, col]) for col in towers}
        # musketeer tower damage by phase and by deployment origin (own back rows vs elsewhere)
        for uid, v in track.items():
            if v[0][1] != "Musketeer":
                continue
            sd = v[0][2]
            y0 = v[0][4] if sd == "us" else 32 - v[0][4]          # own-frame row of appearance
            org = "back(y>=28)" if y0 >= 28 else ("bridge(16-19)" if y0 < 19.5 else "mid")
            dmg = 0.0
            pos = {p[0]: (p[3], p[4]) for p in v}
            for col, (tx, ty, own, _) in towers.items():
                if own == sd:
                    continue
                for i in np.flatnonzero(drops[col] > 0):
                    t_ = int(tk[i]); k = t_ - t_ % 5
                    if k in pos and (pos[k][0] - tx) ** 2 + (pos[k][1] - ty) ** 2 <= 8.2 ** 2 and 120 <= drops[col][i] <= 260:
                        dmg += float(drops[col][i])
                        musk_dmg[sd][phase(t_ / 20.0)] += float(drops[col][i])
            musk_origin[sd][org] += 1
            musk_origin[sd][org + "_dmg"] += dmg
        for sd, key, okey in (("us", "plays", "opp_plays"), ("fl", "opp_plays", "plays")):
            for p in g[key]:
                if p[1] != "hog-rider":
                    continue
                tp = p[0]
                cand = [uid for t0, uid in first_seen if tp * 20 + 10 <= t0 <= tp * 20 + 50 and track[uid][0][1] == "HogRider" and track[uid][0][2] == sd]
                if not cand:
                    rows[sd].append({"t": tp, "matched": 0}); continue
                v = track[cand[0]]
                life = (v[-1][0] - v[0][0]) / 20.0
                conn, hdmg = 0, 0.0
                pos = {q[0]: (q[3], q[4]) for q in v}
                for col, (tx, ty, own, _) in towers.items():
                    if own == sd:
                        continue
                    if any((q[3] - tx) ** 2 + (q[4] - ty) ** 2 <= 2.6 ** 2 for q in v):
                        conn = 1
                    for i in np.flatnonzero(drops[col] >= 150):
                        t_ = int(tk[i]); k = t_ - t_ % 5
                        if k in pos and (pos[k][0] - tx) ** 2 + (pos[k][1] - ty) ** 2 <= 2.6 ** 2:
                            hdmg += float(drops[col][i])
                # river crossing tick: first sample on the defender's half
                cross = next((q for q in v if (q[4] < 15.5 if sd == "us" else q[4] > 16.5)), None)
                bld = 0; bld_y = None
                if cross is not None:
                    k = cross[0]
                    for uid, w in track.items():
                        if w[0][1] == "Cannon" and w[0][2] != sd and w[0][0] <= k <= w[-1][0]:
                            bld = 1; bld_y = (w[0][4] if w[0][2] == "us" else 32 - w[0][4])
                D = [q for q in g[okey] if tp - 1.0 <= q[0] <= tp + 6.0]
                Dc = [q[1] for q in D]
                fd = [q for q in D if q[0] >= tp - 0.2]
                # supporting own units within 6 tiles of the hog at crossing
                sup = Counter()
                if cross is not None:
                    k = cross[0]
                    for uid, w in track.items():
                        if uid == cand[0] or w[0][2] != sd:
                            continue
                        for q in w:
                            if q[0] == k and (q[3] - cross[3]) ** 2 + (q[4] - cross[4]) ** 2 <= 36:
                                sup[q[1]] += 1
                rows[sd].append({"t": tp, "matched": 1, "life": life, "connect": conn, "hog_dmg": hdmg, "crossed": int(cross is not None),
                                 "bld_at_cross": bld, "bld_y": bld_y, "def_cards": Dc, "def_elixir": sum(COST[c] for c in Dc),
                                 "def_first_delay": (fd[0][0] - tp) if fd else None,
                                 "def_cannon": int("cannon" in Dc), "sup": dict(sup), "cell": [p[2], p[3]]})
    R = {}
    for sd, L in rows.items():
        M = [r for r in L if r["matched"]]
        A = lambda f, rr=None: round(float(np.mean([f(r) for r in (rr if rr is not None else M)])), 3) if (rr if rr is not None else M) else None
        res = {"n": len(L), "matched": len(M), "connect": A(lambda r: r["connect"]), "hog_dmg": A(lambda r: r["hog_dmg"]),
               "life_s": A(lambda r: r["life"]), "bld_at_cross": A(lambda r: r["bld_at_cross"]),
               "def_cannon_in_window": A(lambda r: r["def_cannon"]), "def_elixir": A(lambda r: r["def_elixir"])}
        for nm, f in (("with_bld", lambda r: r["bld_at_cross"] == 1), ("no_bld", lambda r: r["bld_at_cross"] == 0)):
            sub = [r for r in M if f(r)]
            res[nm] = {"n": len(sub), "connect": A(lambda r: r["connect"], sub), "hog_dmg": A(lambda r: r["hog_dmg"], sub)}
        for ph in ("single", "double", "ot"):
            sub = [r for r in M if phase(r["t"]) == ph]
            res[ph] = {"n": len(sub), "connect": A(lambda r: r["connect"], sub), "hog_dmg": A(lambda r: r["hog_dmg"], sub),
                       "bld": A(lambda r: r["bld_at_cross"], sub)}
        sup = Counter()
        for r in M:
            for k, v in r["sup"].items():
                sup[k] += v
        res["support_units_at_cross_per_hog"] = {k: round(v / max(1, len(M)), 2) for k, v in sup.most_common(6)}
        bys = Counter(r["bld_y"] for r in M if r["bld_y"] is not None)
        res["defender_cannon_row_own_frame"] = {str(round(k, 1)): v for k, v in sorted(bys.items(), key=lambda kv: -kv[1])[:6]}
        R[sd] = res
    R["musketeer_tower_dmg_by_phase"] = {k: {a: round(b / len(gs), 1) for a, b in v.items()} for k, v in musk_dmg.items()}
    R["musketeer_origin"] = {k: {a: (round(b / len(gs), 2)) for a, b in v.items()} for k, v in musk_origin.items()}
    json.dump(R, open(OUT / ("tr2_%s.json" % d.name.replace("__fl", "")), "w"))
    for k, v in R.items():
        print(k, json.dumps(v)[:700], flush=True)
    print("ANAT_TR2_DONE", flush=True)


if __name__ == "__main__":
    main()
