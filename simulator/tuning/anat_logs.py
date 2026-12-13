"""anat (2026-12-09): behavioural anatomy of pre_v3 / flt_r1 vs FirstLight (FL General) from existing flt play logs.
Read-only on out/flt/.  Writes out/anat/logs_<group>.json and prints summary lines.
  python anat_logs.py [group ...]
Frames: our plays are logged in seat-0 cell frame (x 0..17, y 0..31, y 31 = own back row); FL plays are logged in the
same seat-0 frame and are mirrored here to FL's own frame (17-x, 31-y), so both sides are compared in their own frame.
Elixir is reconstructed from the play list (start 6, double rate from 120 s as measured in crforge, cap 10, cost deducted at the logged play time);
validated against the logged leak / elixir_end of seat 0.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FLT = HERE / "out" / "flt" / "full"
OUT = HERE / "out" / "anat"
OUT.mkdir(parents=True, exist_ok=True)
W, H = 18, 32
COST = {"hog-rider": 4, "musketeer": 4, "cannon": 3, "ice-golem": 2, "ice-spirit": 1, "skeletons": 1, "fireball": 4,
        "the-log": 2}
CARDS = list(COST)
E0 = 6.0    # crforge start elixir (trace: 6.0 at tick 1)
SPELLS = ("fireball", "the-log")
GROUPS = {"gate_pre_v3": FLT / "gate" / "bs_p0" / "fl", "gen_r1_pre_v3": FLT / "gen" / "r1",
          "gate_flt_r1": FLT / "gate" / "flt_r1" / "fl", "gate_flt_r2": FLT / "gate" / "flt_r2" / "fl",
          "gen_r2_flt_r1": FLT / "gen" / "r2", "gen_r3_flt_r1": FLT / "gen" / "r3"}


def rate(t):
    return (1.0 if t < 120 else 2.0) / 2.8    # crforge measured (anat_tr): double from 120 s through overtime


def load(d):
    gs = []
    for sub in sorted(d.glob("*fl*__fl")):
        if not (sub / "flt_done.json").is_file():
            continue
        for line in open(sub / "games.jsonl"):
            g = json.loads(line)
            if not g.get("fault"):
                gs.append(g)
    return gs


def elixir_trace(plays, t_end, dt=0.05):
    """plays: [(t, card)] sorted.  Returns dict with per-play elixir before the play, leak, time at 10, by phase."""
    e, t, k = E0, 0.0, 0
    pre = []
    leak = {"single": 0.0, "double": 0.0, "ot": 0.0}
    cap = {"single": 0.0, "double": 0.0, "ot": 0.0}
    spent = {"single": 0.0, "double": 0.0, "ot": 0.0}
    neg = 0
    n = int(round(t_end / dt))
    for i in range(n + 1):
        t = i * dt
        while k < len(plays) and plays[k][0] <= t + 1e-6:
            c = COST.get(plays[k][1], 0)
            pre.append(e)
            if e < c - 0.05:
                neg += 1
            e = max(0.0, e - c)
            spent[ph(plays[k][0])] += c
            k += 1
        r = rate(t) * dt
        if e >= 10.0 - 1e-9:
            leak[ph(t)] += r
            cap[ph(t)] += dt
        e = min(10.0, e + r)
    while k < len(plays):
        pre.append(e); k += 1
    return {"pre": pre, "leak": leak, "cap": cap, "spent": spent, "e_end": e, "neg": neg}


def ph(t):
    return "single" if t < 120 else ("double" if t < 180 else "ot")


def side_plays(g, side):
    if side == "us":
        return [(p[0], p[1], p[2], p[3]) for p in g["plays"]]
    return [(p[0], p[1], W - 1 - p[2], H - 1 - p[3]) for p in g["opp_plays"]]


def summarize(gs):
    R = {"n_games": len(gs)}
    wins = [g["winner"] for g in gs]
    R["result"] = {"us_win": float(np.mean([w == 0 for w in wins])), "fl_win": float(np.mean([w == 1 for w in wins])),
                   "draw": float(np.mean([w not in (0, 1) for w in wins])),
                   "crowns_us": float(np.mean([g["crowns_for"] for g in gs])),
                   "crowns_fl": float(np.mean([g["crowns_against"] for g in gs])),
                   "t_end_mean": float(np.mean([g["t_end"] for g in gs])),
                   "t_end_q": [float(q) for q in np.percentile([g["t_end"] for g in gs], [10, 50, 90])],
                   "ended_before_180": float(np.mean([g["t_end"] < 179.9 for g in gs])),
                   "ended_by_3crown_fl": float(np.mean([g["crowns_against"] == 3 for g in gs])),
                   "ended_by_3crown_us": float(np.mean([g["crowns_for"] == 3 for g in gs]))}
    fo = [g["first_own_tower_t"] for g in gs]
    fe = [g["first_enemy_tower_t"] for g in gs]
    R["first_tower"] = {"us_lost_share": float(np.mean([x is not None for x in fo])),
                        "us_lost_t_q": [float(q) for q in np.percentile([x for x in fo if x is not None] or [0], [10, 25, 50, 75, 90])],
                        "fl_lost_share": float(np.mean([x is not None for x in fe])),
                        "fl_lost_t_q": [float(q) for q in np.percentile([x for x in fe if x is not None] or [0], [10, 25, 50, 75, 90])],
                        "us_lost_by_30s": [float(np.mean([x is not None and x < b for x in fo])) for b in (30, 60, 90, 120, 150, 180, 1e9)]}
    te = [g["towers_end"] for g in gs]
    pm = gs[0]["princess_max"]; km = gs[0]["king_max"]
    R["towers_end"] = {"us_princess_lost_hp": float(np.mean([2 * pm - t["own_left_hp"] - t["own_right_hp"] for t in te])),
                       "fl_princess_lost_hp": float(np.mean([2 * pm - t["enemy_left_hp"] - t["enemy_right_hp"] for t in te])),
                       "us_king_lost_hp": float(np.mean([km - t["own_king_hp"] for t in te])),
                       "fl_king_lost_hp": float(np.mean([km - t["enemy_king_hp"] for t in te])),
                       "us_any_damage_dealt_share": float(np.mean([(t["enemy_left_hp"] + t["enemy_right_hp"] < 2 * pm) for t in te])),
                       "fl_any_damage_dealt_share": float(np.mean([(t["own_left_hp"] + t["own_right_hp"] < 2 * pm) for t in te])),
                       "princess_max": pm, "king_max": km}
    Gv = []
    for g in gs:
        t = g["towers_end"]
        own = t["own_left_hp"] + t["own_right_hp"] + t["own_king_hp"]
        en = t["enemy_left_hp"] + t["enemy_right_hp"] + t["enemy_king_hp"]
        Gv.append((own - en) / 1000.0 + 2.0 * (g["crowns_for"] - g["crowns_against"]))
    R["mean_G"] = float(np.mean(Gv))
    # validation of the elixir reconstruction on seat 0
    val = []
    for g in gs:
        tr = elixir_trace(sorted([(p[0], p[1]) for p in g["plays"]]), g["t_end"])
        val.append((sum(tr["leak"].values()), g["leak"], tr["e_end"], g["elixir_end"], tr["neg"]))
    V = np.array(val)
    R["elixir_validation_us"] = {"recon_leak": float(V[:, 0].mean()), "logged_leak": float(V[:, 1].mean()),
                                 "recon_e_end": float(V[:, 2].mean()), "logged_e_end": float(V[:, 3].mean()),
                                 "mae_e_end": float(np.abs(V[:, 2] - V[:, 3]).mean()), "unaffordable_plays_per_game": float(V[:, 4].mean())}
    R["fl_logged_leak"] = float(np.mean([g["fl"]["leak"] for g in gs]))
    for side in ("us", "fl"):
        S = {}
        cards = Counter(); cells = defaultdict(Counter); pre_e = []; pre_e_card = defaultdict(list)
        spent = Counter(); leak = Counter(); cap = Counter(); dur = Counter()
        ppm = []; hogs_pg = []; hog_int = []; first_play = []; first_card = Counter(); hog_first_t = []
        cycle = []
        for g in gs:
            P = sorted(side_plays(g, side))
            T = g["t_end"]
            tr = elixir_trace([(p[0], p[1]) for p in P], T)
            for k in ("single", "double", "ot"):
                spent[k] += tr["spent"][k]; leak[k] += tr["leak"][k]; cap[k] += tr["cap"][k]
            dur["single"] += min(T, 120); dur["double"] += max(0, min(T, 180) - 120); dur["ot"] += max(0, T - 180)
            ppm.append(len(P) / (T / 60.0))
            for p, e in zip(P, tr["pre"]):
                cards[p[1]] += 1; cells[p[1]][(p[2], p[3])] += 1
                pre_e.append(e); pre_e_card[p[1]].append(e)
            ht = [p[0] for p in P if p[1] == "hog-rider"]
            hogs_pg.append(len(ht)); hog_int += list(np.diff(ht))
            if ht:
                hog_first_t.append(ht[0])
            if P:
                first_play.append(P[0][0]); first_card[P[0][1]] += 1
            # cycle: time between successive plays of the same card
            last = {}
            for p in P:
                if p[1] in last:
                    cycle.append(p[0] - last[p[1]])
                last[p[1]] = p[0]
        n = sum(cards.values())
        S["plays_per_game"] = n / len(gs)
        S["plays_per_min"] = float(np.mean(ppm))
        S["card_share"] = {c: round(cards[c] / n, 4) for c in CARDS}
        S["card_per_game"] = {c: round(cards[c] / len(gs), 3) for c in CARDS}
        S["elixir_spent_per_game"] = {k: round(spent[k] / len(gs), 2) for k in spent}
        S["elixir_spent_per_min"] = {k: round(spent[k] / max(dur[k], 1e-9) * 60, 3) for k in dur}
        S["leak_per_game"] = {k: round(leak[k] / len(gs), 3) for k in leak}
        S["cap_s_per_game"] = {k: round(cap[k] / len(gs), 2) for k in cap}
        S["mean_elixir_at_play"] = float(np.mean(pre_e))
        S["elixir_at_play_q"] = [float(q) for q in np.percentile(pre_e, [10, 25, 50, 75, 90])]
        S["share_plays_at_ge9"] = float(np.mean(np.array(pre_e) >= 9.0))
        S["elixir_at_play_by_card"] = {c: round(float(np.mean(pre_e_card[c])), 2) for c in CARDS if pre_e_card[c]}
        S["hog_per_game"] = float(np.mean(hogs_pg))
        S["hog_interval_q"] = [float(q) for q in np.percentile(hog_int, [10, 25, 50, 75, 90])] if hog_int else None
        S["hog_first_t_q"] = [float(q) for q in np.percentile(hog_first_t, [10, 50, 90])] if hog_first_t else None
        S["games_without_hog"] = float(np.mean([h == 0 for h in hogs_pg]))
        S["same_card_cycle_q"] = [float(q) for q in np.percentile(cycle, [25, 50, 75])] if cycle else None
        S["first_play_t_q"] = [float(q) for q in np.percentile(first_play, [10, 50, 90])]
        S["first_card"] = {c: round(v / len(first_play), 3) for c, v in first_card.most_common()}
        PL = {}
        for c in CARDS:
            C = cells[c]; m = sum(C.values())
            if not m:
                continue
            xs = np.array([k[0] for k in C.elements()]); ys = np.array([k[1] for k in C.elements()])
            PL[c] = {"n": m, "top": [["%d,%d" % k, round(v / m, 3)] for k, v in C.most_common(6)],
                     "mean_y": round(float(ys.mean()), 2), "mean_dx_center": round(float(np.abs(xs - 8.5).mean()), 2),
                     "y_hist": {str(int(y)): round(float(np.mean(ys == y)), 3) for y in sorted(set(ys.tolist()))},
                     "enemy_half_share": round(float(np.mean(ys < 16)), 3),
                     "cells": {"%d,%d" % k: v for k, v in C.items()}}
        S["placement"] = PL
        R[side] = S
    # interaction: responses to hog plays, support plays, elixir difference at hog time
    for side in ("us", "fl"):
        oth = "fl" if side == "us" else "us"
        delays, resp_cards, resp_el, support, edge, resp_none = [], Counter(), [], Counter(), [], 0
        n_h = 0
        for g in gs:
            A = sorted(side_plays(g, side)); B = sorted(side_plays(g, oth))
            ta = elixir_trace([(p[0], p[1]) for p in A], g["t_end"]); tb = elixir_trace([(p[0], p[1]) for p in B], g["t_end"])
            # elixir of B at any time: approximate by the pre-value of B's next play is wrong; resimulate on a grid
            eb = egrid(B, g["t_end"]); ea = egrid(A, g["t_end"])
            for p in A:
                if p[1] != "hog-rider":
                    continue
                n_h += 1
                t0 = p[0]
                i0 = min(int(t0 / 0.05), len(eb) - 1)
                edge.append(ea[i0] - eb[i0])
                R_ = [q for q in B if t0 <= q[0] <= t0 + 8.0]
                if R_:
                    delays.append(R_[0][0] - t0)
                    for q in R_:
                        resp_cards[q[1]] += 1
                    resp_el.append(sum(COST[q[1]] for q in R_))
                else:
                    resp_none += 1; resp_el.append(0)
                for q in A:
                    if q is not p and abs(q[0] - t0) <= 3.0:
                        support[q[1]] += 1
        R[side]["hog_push"] = {"n": n_h, "elixir_edge_at_hog_mean": float(np.mean(edge)) if edge else None,
                               "elixir_edge_q": [float(q) for q in np.percentile(edge, [10, 50, 90])] if edge else None,
                               "defender_resp_delay_q": [float(q) for q in np.percentile(delays, [10, 25, 50, 75, 90])] if delays else None,
                               "defender_no_resp_8s": resp_none / max(1, n_h), "defender_elixir_in_8s": float(np.mean(resp_el)) if resp_el else None,
                               "defender_resp_cards_per_hog": {c: round(v / max(1, n_h), 3) for c, v in resp_cards.most_common()},
                               "support_within_3s_per_hog": {c: round(v / max(1, n_h), 3) for c, v in support.most_common()}}
    return R


def egrid(P, T, dt=0.05):
    e, k, out = E0, 0, []
    for i in range(int(round(T / dt)) + 1):
        t = i * dt
        while k < len(P) and P[k][0] <= t + 1e-6:
            e = max(0.0, e - COST.get(P[k][1], 0)); k += 1
        out.append(e)
        e = min(10.0, e + rate(t) * dt)
    return np.array(out)


def main():
    names = sys.argv[1:] or list(GROUPS)
    for nm in names:
        gs = load(GROUPS[nm])
        if not gs:
            print("EMPTY", nm, flush=True); continue
        R = summarize(gs)
        json.dump(R, open(OUT / ("logs_%s.json" % nm), "w"))
        print("GROUP", nm, R["n_games"], "G %.3f" % R["mean_G"], "usW %.3f" % R["result"]["us_win"], flush=True)
    print("ANAT_LOGS_DONE", flush=True)


if __name__ == "__main__":
    main()
