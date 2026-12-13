"""anat (2026-12-09): analysis of anat_trace.py runs (games.jsonl + trace.npz).  python anat_tr.py RUN_DIR [RUN_DIR ...]
Writes out/anat/tr_<name>.json and prints compact lines.  Seat 0 = learner ("us"), seat 1 = FirstLight ("fl").
Coordinates: plays in seat-0 cell frame (x 0..17, y 0..31, y 31 = our back row); entities converted to the same frame
(cx = X / 1000, cy = 32 - Y / 1000).  Approximations are labelled in the output keys (attribution by proximity).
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
VAL = {"HogRider": 4.0, "Musketeer": 4.0, "IceGolemite": 2.0, "IceSpirits": 1.0, "IceSpirit": 1.0, "Skeleton": 1 / 3,
       "Skeletons": 1 / 3, "Cannon": 3.0}
RANGE = {"HogRider": 0.8, "Musketeer": 6.0, "IceGolemite": 0.75, "IceSpirits": 2.5, "IceSpirit": 2.5, "Skeleton": 0.5,
         "Skeletons": 0.5, "Cannon": 5.5}
SPELL_AREA = {"fireball": 3.0}


def load_run(d):
    d = Path(d)
    gs = {}
    for line in open(d / "games.jsonl"):
        g = json.loads(line)
        if not g.get("fault"):
            gs[g["seed"]] = g
    tr = None
    if (d / "trace.npz").is_file():
        z = np.load(d / "trace.npz")
        meta = json.load(open(d / "trace_meta.json"))
        tr = (z["ticks"], z["ents"], meta)
    return gs, tr


def phase(t):
    return "single" if t < 120 else ("double" if t < 180 else "ot")


def zones(P, frame_us):
    """share of non-spell plays by zone, in the player's own frame."""
    Z = Counter()
    for p in P:
        if p[1] in ("fireball", "the-log"):
            continue
        x, y = (p[2], p[3]) if frame_us else (17 - p[2], 31 - p[3])
        Z["bridge(16-18)" if 16 <= y <= 18 else ("back(29-31)" if y >= 29 else ("enemy_half" if y < 16 else "mid(19-28)"))] += 1
    n = sum(Z.values())
    return {k: round(v / n, 3) for k, v in sorted(Z.items())}


def analyse(gs, tr):
    R = {"n": len(gs)}
    Gv = []
    for g in gs.values():
        t = g["towers_end"]
        Gv.append((t["own_left_hp"] + t["own_right_hp"] + t["own_king_hp"] - t["enemy_left_hp"] - t["enemy_right_hp"]
                   - t["enemy_king_hp"]) / 1000.0 + 2.0 * (g["crowns_for"] - g["crowns_against"]))
    R["mean_G"] = float(np.mean(Gv)); R["score"] = float(np.mean([1.0 if g["winner"] == 0 else (0.0 if g["winner"] == 1 else 0.5) for g in gs.values()]))
    R["per_seed_G"] = {str(s): round(v, 4) for s, v in zip(gs, Gv)}
    R["zones_us"] = zones([p for g in gs.values() for p in g["plays"]], True)
    R["zones_fl"] = zones([p for g in gs.values() for p in g["opp_plays"]], False)
    if tr is None:
        return R
    T, E, meta = tr
    voc = meta["vocabulary"]
    cols = meta["ents_cols"]
    ci = {k: i for i, k in enumerate(cols)}
    has_row = "row" in ci
    name_of = (lambda r: voc[r] if 0 <= r < len(voc) else "row%d" % r) if has_row else (lambda r: "?")
    # sanity: which side are our towers on
    dmg_b = {"to_us": np.zeros(12), "to_fl": np.zeros(12)}
    ph_dmg = {"to_us": Counter(), "to_fl": Counter()}
    el_stats = defaultdict(list)
    rates = defaultdict(list)
    attrib = {"to_fl": Counter(), "to_us": Counter()}
    spell = {"us": defaultdict(list), "fl": defaultdict(list)}
    hogp = {"us": [], "fl": []}
    trade = {"us_lost_value": [], "fl_lost_value": [], "us_troop_deaths": Counter(), "fl_troop_deaths": Counter()}
    names_seen = Counter()
    musk = {"us": [], "fl": []}
    side_check = []
    n_tr = 0
    for seed, g in gs.items():
        Tm = T[T[:, 0] == seed]
        if not len(Tm):
            continue
        n_tr += 1
        Tm = Tm[np.argsort(Tm[:, 1])]
        tk = Tm[:, 1]; t = tk / 20.0
        ownP = Tm[:, 2] + Tm[:, 3]; ownK = Tm[:, 4]; enP = Tm[:, 5] + Tm[:, 6]; enK = Tm[:, 7]
        e0 = Tm[:, 8] / 1e4; e1 = Tm[:, 9] / 1e4
        tot_us = ownP + ownK; tot_fl = enP + enK
        for b in range(12):
            m = (t >= 30 * b) & (t < 30 * (b + 1))
            if m.any():
                i0, i1 = np.flatnonzero(m)[[0, -1]]
                prev = tot_us[i0 - 1] if i0 > 0 else tot_us[i0]
                prevf = tot_fl[i0 - 1] if i0 > 0 else tot_fl[i0]
                dmg_b["to_us"][b] += prev - tot_us[i1]; dmg_b["to_fl"][b] += prevf - tot_fl[i1]
        du = -np.diff(tot_us, prepend=tot_us[0]); df = -np.diff(tot_fl, prepend=tot_fl[0])
        for k, v in (("to_us", du), ("to_fl", df)):
            for ph in ("single", "double", "ot"):
                ph_dmg[k][ph] += float(v[[phase(x) == ph for x in t]].sum())
        # elixir: measured regen rate, time at cap, mean, difference
        for e, sd in ((e0, "us"), (e1, "fl")):
            de = np.diff(e)
            ok = (de > 0) & (e[:-1] < 9.9) & (e[1:] < 9.999)
            for ph in ("single", "double", "ot"):
                mm = ok & np.array([phase(x) == ph for x in t[1:]])
                if mm.any():
                    rates[sd + "_" + ph].append(float(np.median(de[mm])) * 20)
            cap = e >= 9.999
            el_stats[sd + "_cap_s"].append(cap.sum() / 20.0)
            el_stats[sd + "_mean"].append(float(e.mean()))
            for ph in ("single", "double", "ot"):
                pm = np.array([phase(x) == ph for x in t])
                el_stats[sd + "_cap_s_" + ph].append(float((cap & pm).sum() / 20.0))
        el_stats["diff_us_minus_fl"].append(float((e0 - e1).mean()))
        P = {"us": sorted(g["plays"]), "fl": sorted(g["opp_plays"])}
        eidx = lambda tp: max(0, min(len(tk) - 1, int(np.searchsorted(tk, int(round(tp * 20))) - 1)))
        for sd, e in (("us", e0), ("fl", e1)):
            for p in P[sd]:
                el_stats[sd + "_at_play"].append(float(e[eidx(p[0])]))
        # entities by snapshot
        Eg = E[E[:, ci["seed"]] == seed]
        snaps = {}
        if len(Eg):
            order = np.argsort(Eg[:, ci["tick"]], kind="stable")
            Eg = Eg[order]
            ut, st = np.unique(Eg[:, ci["tick"]], return_index=True)
            for j, tt in enumerate(ut):
                snaps[int(tt)] = Eg[st[j]: (st[j + 1] if j + 1 < len(st) else len(Eg))]
        stk = np.array(sorted(snaps))
        if not len(stk):
            continue

        def ent_df(S):
            return {"id": S[:, ci["id"]], "kind": S[:, ci["kind"]], "side": S[:, ci["side"]],
                    "row": S[:, ci["row"]] if has_row else np.full(len(S), -1),
                    "cx": S[:, ci["x"]] / 1000.0, "cy": 32 - S[:, ci["y"]] / 1000.0, "hp": S[:, ci["hp"]]}
        first = ent_df(snaps[int(stk[0])])
        # towers: kind 2 entities present in the first snapshot (no troop buildings yet at t 0.25 s)
        tw = [(first["side"][j], first["cx"][j], first["cy"][j], first["id"][j]) for j in range(len(first["id"])) if first["kind"][j] == 2]
        side_check += [(int(s_), float(cy)) for s_, cx, cy, _ in tw]
        # side of our towers: the one with cy > 16
        us_side = Counter(int(s_) for s_, cx, cy, _ in tw if cy > 16).most_common(1)
        us_side = us_side[0][0] if us_side else 0
        tower_ids = set(int(x[3]) for x in tw)
        TW = {}   # header column index -> (cx, cy, attacker side)
        for s_, cx, cy, _ in tw:
            mine = int(s_) == us_side
            if abs(cx - 9) < 2:
                col = 4 if mine else 7
            else:
                col = (2 if cx < 9 else 3) if mine else (5 if cx < 9 else 6)
            TW[col] = (cx, cy, "fl" if mine else "us")
        # lifetimes / deaths / names
        alive = {}
        prev = None
        for tt in stk:
            D = ent_df(snaps[int(tt)])
            cur = {}
            for j in range(len(D["id"])):
                if D["kind"][j] not in (1, 2) or int(D["id"][j]) in tower_ids:
                    continue
                cur[int(D["id"][j])] = (name_of(int(D["row"][j])), "us" if int(D["side"][j]) == us_side else "fl",
                                        float(D["cx"][j]), float(D["cy"][j]), int(D["hp"][j]), int(D["kind"][j]))
                if int(D["id"][j]) not in alive:
                    alive[int(D["id"][j])] = [tt, tt, cur[int(D["id"][j])], cur[int(D["id"][j])][3]]
                alive[int(D["id"][j])][1] = tt
                alive[int(D["id"][j])][3] = min(alive[int(D["id"][j])][3], float(D["cy"][j])) if cur[int(D["id"][j])][1] == "us" else max(alive[int(D["id"][j])][3], float(D["cy"][j]))
            if prev is not None:
                for uid, v in prev.items():
                    if uid not in cur and v[5] == 1 and tt < stk[-1]:
                        names_seen[v[0]] += 1
                        trade[v[1] + "_troop_deaths"][v[0]] += 1
            prev = cur
        lost = {"us": 0.0, "fl": 0.0}
        for uid, (t0_, t1_, v, ext) in alive.items():
            if v[5] == 1 and t1_ < stk[-1]:
                lost[v[1]] += VAL.get(v[0], 0.0)
            if v[0] == "Musketeer":
                musk[v[1]].append(((t1_ - t0_) / 20.0, (ext < 16) if v[1] == "us" else (ext > 16)))
        trade["us_lost_value"].append(lost["us"]); trade["fl_lost_value"].append(lost["fl"])
        # tower damage attribution by proximity (per tick drop -> attackers present in the latest snapshot)
        spells = [(p[0], p[1], p[2] + 0.5, p[3] + 0.5, sd) for sd in ("us", "fl") for p in P[sd] if p[1] in ("fireball", "the-log")]
        for col, (tx, ty, att) in TW.items():
            hp = Tm[:, col]
            drop = -np.diff(hp, prepend=hp[0])
            for i in np.flatnonzero(drop > 0):
                ti = tk[i]
                k = int(np.searchsorted(stk, ti, side="right") - 1)
                if k < 0:
                    continue
                tgt = "to_fl" if att == "us" else "to_us"
                sp = [s_ for s_ in spells if s_[4] == att and ti / 20.0 - s_[0] >= 0.8 and ti / 20.0 - s_[0] <= 3.5 and
                      ((s_[1] == "fireball" and (s_[2] - tx) ** 2 + (s_[3] - ty) ** 2 <= 3.5 ** 2) or
                       (s_[1] == "the-log" and abs(s_[2] - tx) <= 3.0))]
                if sp and drop[i] >= 40:
                    attrib[tgt]["spell:" + sp[0][1]] += float(drop[i]); continue
                D = ent_df(snaps[int(stk[k])])
                cand = []
                for j in range(len(D["id"])):
                    if D["kind"][j] not in (1, 2) or int(D["id"][j]) in tower_ids:
                        continue
                    if ("us" if int(D["side"][j]) == us_side else "fl") != att:
                        continue
                    nm = name_of(int(D["row"][j]))
                    if (D["cx"][j] - tx) ** 2 + (D["cy"][j] - ty) ** 2 <= (RANGE.get(nm, 1.0) + 2.2) ** 2:
                        cand.append(nm)
                if not cand:
                    attrib[tgt]["unattributed"] += float(drop[i])
                else:
                    for nm in cand:
                        attrib[tgt][nm] += float(drop[i]) / len(cand)
        # spells: what was hit (entities of the other side within the area), 0.75 - 3.25 s after the play
        for tp, card, sx, sy, sd in spells:
            a0, a1 = tp * 20 + 15, tp * 20 + 65
            ks = [x for x in stk if a0 <= x <= a1]
            if len(ks) < 2:
                continue
            A = ent_df(snaps[int(ks[0])]); B = ent_df(snaps[int(ks[-1])])
            fwd = -1 if sd == "us" else 1
            inside = []
            for j in range(len(A["id"])):
                if A["kind"][j] not in (1, 2) or int(A["id"][j]) in tower_ids:
                    continue
                if ("us" if int(A["side"][j]) == us_side else "fl") == sd:
                    continue
                dx, dy = A["cx"][j] - sx, A["cy"][j] - sy
                if card == "fireball":
                    ok = dx * dx + dy * dy <= SPELL_AREA["fireball"] ** 2
                else:
                    ok = abs(dx) <= 2.6 and -1.0 <= dy * fwd <= 11.0
                if ok:
                    inside.append((int(A["id"][j]), name_of(int(A["row"][j])), int(A["hp"][j])))
            bid = {int(B["id"][j]): int(B["hp"][j]) for j in range(len(B["id"]))}
            hp_lost = sum(h - bid.get(u, 0) for u, _, h in inside)
            killed = [(nm) for u, nm, h in inside if u not in bid]
            kv = sum(VAL.get(nm, 0.0) for nm in killed)
            twd = 0.0
            for col, (tx, ty, att) in TW.items():
                if att != sd:
                    continue
                near = (card == "fireball" and (sx - tx) ** 2 + (sy - ty) ** 2 <= 3.5 ** 2) or (card == "the-log" and abs(sx - tx) <= 3.0 and ((ty - sy) * fwd >= -1) and ((ty - sy) * fwd <= 12))
                if near:
                    m = (tk >= a0) & (tk <= a1)
                    if m.any():
                        twd += float(max(0, (-np.diff(Tm[m, col])).max() if m.sum() > 1 else 0))
            spell[sd][card].append((len(inside), hp_lost, len(killed), kv, twd, sy))
        # hog pushes: tower damage to the defender within 15 s; hog-attributed tower damage needs the attribution above,
        # so use: defender tower HP lost in [tp+1, tp+15]
        for sd in ("us", "fl"):
            oth = "fl" if sd == "us" else "us"
            tot = tot_fl if sd == "us" else tot_us
            eA = e0 if sd == "us" else e1; eB = e1 if sd == "us" else e0
            for p in P[sd]:
                if p[1] != "hog-rider":
                    continue
                m = (t >= p[0] + 1.0) & (t <= p[0] + 15.0)
                if not m.any():
                    continue
                i0, i1 = np.flatnonzero(m)[[0, -1]]
                dmg = float(tot[i0] - tot[i1])
                R_ = [q for q in P[oth] if p[0] <= q[0] <= p[0] + 8.0]
                sup = [q for q in P[sd] if q is not p and abs(q[0] - p[0]) <= 3.0]
                hogp[sd].append((p[0], dmg, (R_[0][0] - p[0]) if R_ else 99.0, sum(COST[q[1]] for q in R_),
                                 sum(COST[q[1]] for q in sup), float(eA[eidx(p[0])]), float(eB[eidx(p[0])]), p[3]))
    R["n_traced"] = n_tr
    R["tower_side_check"] = Counter((s_, cy > 16) for s_, cy in side_check).most_common()
    R["damage_per_30s_bucket_mean"] = {k: [round(float(x) / max(1, n_tr), 1) for x in v] for k, v in dmg_b.items()}
    R["damage_by_phase_mean"] = {k: {ph: round(v[ph] / max(1, n_tr), 1) for ph in v} for k, v in ph_dmg.items()}
    R["regen_rate_per_s_median"] = {k: round(float(np.median(v)), 4) for k, v in rates.items()}
    R["elixir"] = {k: (round(float(np.mean(v)), 3) if not k.endswith("_at_play") else
                       [round(float(np.mean(v)), 3)] + [round(float(q), 2) for q in np.percentile(v, [10, 50, 90])] +
                       [round(float(np.mean(np.array(v) >= 9.0)), 3)]) for k, v in el_stats.items()}
    R["tower_damage_attrib_mean"] = {k: {a: round(b / max(1, n_tr), 1) for a, b in v.most_common()} for k, v in attrib.items()}
    S = {}
    for sd in ("us", "fl"):
        for card, L in spell[sd].items():
            A = np.array(L, float)
            S[sd + "_" + card] = {"n_per_game": round(len(L) / max(1, n_tr), 2), "units_in_area": round(A[:, 0].mean(), 2),
                                  "share_no_unit": round(float((A[:, 0] == 0).mean()), 3), "unit_hp_lost": round(A[:, 1].mean(), 1),
                                  "kills": round(A[:, 2].mean(), 2), "kill_value_elixir": round(A[:, 3].mean(), 2),
                                  "tower_hit_dmg": round(A[:, 4].mean(), 1), "share_tower_hit": round(float((A[:, 4] > 0).mean()), 3),
                                  "share_tower_only": round(float(((A[:, 4] > 0) & (A[:, 0] == 0)).mean()), 3),
                                  "mean_target_y": round(A[:, 5].mean(), 2)}
    R["spells"] = S
    H = {}
    for sd in ("us", "fl"):
        A = np.array(hogp[sd], float)
        if not len(A):
            continue
        H[sd] = {"n_per_game": round(len(A) / max(1, n_tr), 2), "tower_dmg_15s_mean": round(A[:, 1].mean(), 1),
                 "share_dmg_gt0": round(float((A[:, 1] > 0).mean()), 3), "share_dmg_ge500": round(float((A[:, 1] >= 500).mean()), 3),
                 "def_resp_delay_med": round(float(np.median(A[:, 2])), 2), "def_elixir_8s": round(A[:, 3].mean(), 2),
                 "support_elixir_3s": round(A[:, 4].mean(), 2), "att_elixir_at_hog": round(A[:, 5].mean(), 2),
                 "def_elixir_at_hog": round(A[:, 6].mean(), 2),
                 "dmg_by_def_elixir_lt4": round(float(A[A[:, 6] < 4, 1].mean()) if (A[:, 6] < 4).any() else -1, 1),
                 "dmg_by_def_elixir_ge4": round(float(A[A[:, 6] >= 4, 1].mean()) if (A[:, 6] >= 4).any() else -1, 1),
                 "share_def_lt4": round(float((A[:, 6] < 4).mean()), 3),
                 "dmg_with_support": round(float(A[A[:, 4] > 0, 1].mean()) if (A[:, 4] > 0).any() else -1, 1),
                 "dmg_without_support": round(float(A[A[:, 4] == 0, 1].mean()) if (A[:, 4] == 0).any() else -1, 1),
                 "tower_dmg_per_game_from_hog_windows": round(A[:, 1].sum() / max(1, n_tr), 1)}
    R["hog_push"] = H
    R["trade"] = {"us_troop_value_lost_per_game": round(float(np.mean(trade["us_lost_value"])), 2),
                  "fl_troop_value_lost_per_game": round(float(np.mean(trade["fl_lost_value"])), 2),
                  "us_deaths_per_game": {k: round(v / max(1, n_tr), 2) for k, v in trade["us_troop_deaths"].most_common(8)},
                  "fl_deaths_per_game": {k: round(v / max(1, n_tr), 2) for k, v in trade["fl_troop_deaths"].most_common(8)}}
    R["musketeer"] = {sd: {"n_per_game": round(len(v) / max(1, n_tr), 2),
                           "life_s_med": round(float(np.median([a for a, b in v])), 1) if v else None,
                           "crossed_river_share": round(float(np.mean([b for a, b in v])), 3) if v else None} for sd, v in musk.items()}
    return R


def main():
    for d in sys.argv[1:]:
        gs, tr = load_run(d)
        R = analyse(gs, tr)
        nm = Path(d).name.replace("__fl", "")
        json.dump(R, open(OUT / ("tr_%s.json" % nm), "w"), default=str)
        print("TR", nm, R["n"], "G %.3f score %.3f" % (R["mean_G"], R["score"]), flush=True)
    print("ANAT_TR_DONE", flush=True)


if __name__ == "__main__":
    main()
