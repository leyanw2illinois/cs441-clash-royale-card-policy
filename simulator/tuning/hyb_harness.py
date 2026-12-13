"""hyb (2026-12-11): hybrid-controller games (NEW file). Follows dg_harness.py (flt_harness + dg shadow) and bs_harness.py's
seat logic, which are only imported. Mode rule and design written before any game: out/hyb/mode_rule.txt.

run(specs, seeds, out_dir, fls, policy, arm, agent_seat, rule_y): specs[k] is seat k's controller:
  {"kind": "ours"}                       our model: bs_harness ModelSeat look / lock / submit every 2 ticks on the
                                         latency-old observation (flt_harness logic), legal = crforge mask
  {"kind": "fl", "fl": name}             FirstLight (flt_fl.FLBatch.step every 5 ticks, adapter v1, argmax)
  {"kind": "hyb", "fl": name, "fl_mode": "D" | "A"}
                                         hybrid: FL runs as a dg shadow (dg_fl.DGBatch.step_shadow) and its play is
                                         executed iff the seat is in mode fl_mode at FL's decision tick; our model's
                                         committed play is submitted iff the seat is in the other mode at the submit
                                         tick (else dropped). Every executed play goes into FL's executed-play window
                                         (recorded into FL's history / LSTM at its next step) and into S.hist; our
                                         plays are also registered in the FL adapter's own-play bookkeeping as
                                         FLSeat2.to_crforge does for FL's own plays.
The agent seat's mode (rule_y: D0 16000, D2 19000) is computed every tick for every agent kind (statistics).
games.jsonl: one record per game in the AGENT seat's frame. Seeds: seeds[g] for game g.
"""
import json
import math
import time
from pathlib import Path

import numpy as np

import bs_harness as BH
import simcore as sc
from fl_seat import CARD_ID

FL_TICKS, OUR_TICKS, T_FIRST = 5, 2, 90
SLOT = 576
CELL_KEYS = ("own_left_hp", "own_right_hp", "own_king_hp", "enemy_left_hp", "enemy_right_hp", "enemy_king_hp")
MAXK = ("own_left_max_hp", "own_right_max_hp", "own_king_max_hp", "enemy_left_max_hp", "enemy_right_max_hp",
        "enemy_king_max_hp")


def fl_note_own(seat, o, sl, col, row):
    """A play on FL's seat that FL did not choose: same adapter bookkeeping as FLSeat.to_crforge + FLSeat2 'pend'."""
    tick = seat.h(o, "tick")
    c = CARD_ID.get(seat.voc[int(o[seat.H["hand_card"][sl]])])
    pos = seat.nat_pos(col * 1000 + 500, row * 1000 + 500)
    pend = "pend" in (seat.fixes or ())
    seat.own_cmds.append(((tick + 1) if pend else (tick + seat.s.play_delay_ticks), c, pos))
    if pend:
        seat.pending_play_order.append((tick, c, sl, pos))


def run(specs, seeds, out_dir, fls, policy, arm, agent_seat=0, rule_y=16000, n_envs=64, threads=2, deck=None,
        flags=None, max_seconds=400.0, progress_every=60.0):
    from crforge_env import LadderConfig, VectorBattle
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(x) for x in seeds]
    n_games = len(seeds)
    deck = list(deck or sc.HOG26_CF)
    flags = list(flags or [0] * 8)
    n_envs = min(n_envs, n_games)
    a_ = int(agent_seat)
    for k in (0, 1):
        assert specs[k]["kind"] != "hyb" or k == a_, "hybrid only on the agent seat"
    v = VectorBattle(n_envs, threads, install=str(BH.INSTALL), tables=str(BH.TABLES),
                     config=LadderConfig(decision_ticks=1, max_ticks=int(max_seconds * 20)))
    s = v.schema
    voc = list(v.vocabulary)
    hx = lambda k: int(np.ravel(s.header[k])[0])
    H = {k: hx(k) for k in ("tick", "elixir", "next_card", "entity_count") + CELL_KEYS + MAXK}
    HAND = np.ravel(s.header["hand_card"]).astype(int)
    HPEND = np.ravel(s.header["hand_pending"]).astype(int)
    I = {k: int(np.ravel(s.info[k])[0]) for k in ("winner", "crowns_0", "crowns_1", "illegal_0", "illegal_1", "fault",
                                                  "truncated")}
    EH = [H[q] for q in ("enemy_left_hp", "enemy_right_hp", "enemy_king_hp")]
    ih = []
    for nm in voc:
        try:
            ih.append(sc.unit_class(nm) == "hog-rider")
        except Exception:
            ih.append(False)
    ishog = np.array(ih, bool)
    cfg0 = BH.default_cfg(arm)
    lat_t = OUR_TICKS * int(round(cfg0["live"].latency / BH.DT))
    RS = lat_t + 4
    ours_seats = [k for k in (0, 1) if specs[k]["kind"] in ("ours", "hyb")]
    ring = {k: np.zeros((RS, n_envs, v.observations.shape[2]), np.int32) for k in ours_seats}

    class Game:
        def __init__(self, g, step0):
            self.g, self.seed, self.step0 = g, seeds[g], step0
            self.S = {k: BH.ModelSeat(k, self.seed, cfg0) for k in ours_seats}
            self.F = {}
            for k in (0, 1):
                if specs[k]["kind"] in ("fl", "hyb"):
                    self.F[k] = fls[specs[k]["fl"]].game(s, voc, k, deck, deck, flags, "hyb%d-%d" % (k, self.seed),
                                                         self.seed)
            self.win = {0: [], 1: []}
            self.pend = {0: None, 1: None}
            self.plays = {0: [], 1: []}
            self.refused = [0, 0]
            self.leak = [0.0, 0.0]
            self.fl_err = []
            self.mode = None
            self.m = {"def_ticks": 0, "att_ticks": 0, "onsets": [], "dropped": 0, "fl_sup": 0, "our_sup": 0,
                      "clash": 0, "dec": {"ours_D": 0, "ours_A": 0, "fl_D": 0, "fl_A": 0}}
            self.hogs = {}
            self.ehp = 0.0
            self.first_own = self.first_enemy = None

    def hand_of(o):
        ids = o[HAND]
        if (ids < 0).any() or o[HPEND].any():
            return None
        return [sc.card_k(voc[int(c)]) for c in ids]

    def board_raw(o):
        n = int(o[H["entity_count"]])
        E = None
        if n:
            c = s.columns(o)
            E = {k: np.asarray(c[k][:n]) for k in ("id", "kind", "side", "row", "x", "y", "hp", "max_hp", "deploy_ms")}
        return E, [float(o[H[q]]) for q in CELL_KEYS], [float(o[H[q]]) for q in MAXK]

    def scan(o):
        """(defence?, own hog ids) for one seat observation in the seat's own frame (mode_rule.txt)."""
        n = int(o[H["entity_count"]])
        if n == 0:
            return False, ()
        c = s.columns(o)
        side = np.asarray(c["side"][:n])
        kind = np.asarray(c["kind"][:n])
        fg = np.asarray(c["flags"][:n])
        x = np.asarray(c["x"][:n]).astype(np.float64)
        y = np.asarray(c["y"][:n]).astype(np.float64)
        en = (side == 1) & (kind == 1) & ((fg & 32) == 0) & ((fg & 1) != 0)
        dfn = False
        if en.any():
            ex, ey = x[en], y[en]
            if (ey < rule_y).any():
                dfn = True
            else:
                hp = np.asarray(c["hp"][:n])
                for j in np.flatnonzero((side == 0) & (kind == 2) & (hp > 0)):
                    rg = 7000.0 if (int(fg[j]) & 64) else 7500.0
                    if (np.hypot(ex - x[j], ey - y[j]) <= rg).any():
                        dfn = True
                        break
        row = np.asarray(c["row"][:n])
        hm = (side == 0) & ishog[np.clip(row, 0, len(ishog) - 1)]
        return dfn, np.asarray(c["id"][:n])[hm]

    def safe(fn, items, who):
        try:
            return fn(items)
        except Exception:
            out = []
            for it, (i, k) in zip(items, who):
                try:
                    out.append(fn([it])[0])
                except Exception as e2:
                    out.append(None)
                    games[i].fl_err.append("seat %d t %.2f %s: %s" % (k, it[3] / 20, type(e2).__name__, str(e2)[:160]))
            return out

    fout = open(out_dir / "games.jsonl", "a")  # hyb_run keeps the finished games of an interrupted run
    done_n, step, next_g = 0, 0, 0
    t_wall0 = last_prog = time.time()
    games = [None] * n_envs
    active = np.zeros(n_envs, bool)
    t_sim = t_fl = t_our = t_scan = 0.0

    def start_batch():
        nonlocal next_g
        ids = list(range(next_g, min(next_g + n_envs, n_games)))
        pad = ids + [ids[-1]] * (n_envs - len(ids))
        v.reset([seeds[g] for g in pad], deck, deck, slots0=list(flags), slots1=list(flags))
        for i in range(n_envs):
            games[i] = Game(ids[i], step) if i < len(ids) else None
            active[i] = i < len(ids)
        next_g += len(ids)

    v.set_autoreset(False)
    start_batch()
    while True:
        if not active.any():
            if next_g >= n_games:
                break
            if step % 10 == 0:
                start_batch()
        if step % 10 == 0 and next_g < n_games:
            for i in np.flatnonzero(~active):
                if next_g >= n_games:
                    break
                g = next_g
                next_g += 1
                v.reset_env(int(i), int(seeds[g]))
                games[i] = Game(g, step)
                active[i] = True
        obs = v.observations
        for k in ours_seats:
            ring[k][step % RS] = obs[:, k]
        tick = obs[:, 0, H["tick"]].copy()
        actions = np.zeros((n_envs, 2), np.int32)
        act_idx = np.flatnonzero(active)
        # ---------------- the agent seat's mode (every tick) and Hog tracking
        ts = time.time()
        for i in act_idx:
            G = games[i]
            o = obs[i, a_]
            dfn, hids = scan(o)
            md = "D" if dfn else "A"
            t = tick[i] / 20.0
            if tick[i] >= T_FIRST:
                G.m["def_ticks" if dfn else "att_ticks"] += 1
            if md == "D" and G.mode == "A":
                G.m["onsets"].append([round(t, 2), round(float(o[H["elixir"]]) / 1e4, 2)])
            G.mode = md
            ehp = float(sum(max(0.0, float(o[q])) for q in EH))
            G.ehp = ehp
            seen = set()
            for u in hids:
                u = int(u)
                seen.add(u)
                h = G.hogs.get(u)
                if h is None:
                    G.hogs[u] = [t, t, ehp, None]
                elif h[3] is None:
                    h[1] = t
            for u, h in G.hogs.items():
                if h[3] is None and u not in seen:
                    h[3] = ehp
        t_scan += time.time() - ts
        # ---------------- FirstLight seats (plain and shadow), one batch per network per 5 ticks
        t0 = time.time()
        for name, fl in fls.items():
            items, who, sitems, swho = [], [], [], []
            for i in act_idx:
                if tick[i] % FL_TICKS:
                    continue
                G = games[i]
                for k, Gf in G.F.items():
                    if specs[k]["fl"] != name:
                        continue
                    if specs[k]["kind"] == "fl":
                        items.append((Gf, obs[i, k], v.masks[i, k], int(tick[i])))
                        who.append((i, k))
                    else:
                        sitems.append((Gf, obs[i, k], v.masks[i, k], int(tick[i]), G.win[k]))
                        swho.append((i, k))
                        G.win[k] = []
            res = safe(fl.step, items, who) if items else []
            sres = safe(fl.step_shadow, sitems, swho) if sitems else []
            for (i, k), it, r in zip(who + swho, items + sitems, list(res) + list(sres)):
                if r is None:
                    continue
                G = games[i]
                Gf, of, mf, tk = it[0], it[1], it[2], it[3]
                if k == a_:
                    G.m["dec"]["fl_" + G.mode] += 1
                if specs[k]["kind"] == "hyb" and G.mode != specs[k]["fl_mode"]:
                    if any(x_.get("kind") == "play_card" for x_ in r):
                        G.m["fl_sup"] += 1
                    continue
                a, info = Gf.seat.to_crforge(r, of, mf)
                if a:
                    sl, col, row = int(info[0]), int(info[1]), int(info[2])
                    cf = voc[int(of[HAND[sl]])]
                    x, y = sc.own_tile_to_cell(col, row)
                    actions[i, k] = a
                    G.pend[k] = ("fl", tk / 20.0, sc.card_k(cf), x, y, sl, cf, col, row)
        t1 = time.time()
        t_fl += t1 - t0
        # ---------------- our model's seats: looks every 0.1 s (bs_harness / flt_harness logic)
        reqs, rw = [], []
        for i in act_idx:
            if tick[i] % OUR_TICKS:
                continue
            G = games[i]
            t = tick[i] / 20.0
            for k, S in G.S.items():
                for ev in S.chan.pop_due(t):
                    S.hist.add(ev[1], 1, ev[2], ev[3], ev[4])
                if not S.sched.look_due(t):
                    continue
                t_p, free = S.sched.take_look(t)
                kb = min(lat_t, step - G.step0)
                o = ring[k][(step - kb) % RS, i]
                S.st["looks"] += 1
                if not free:
                    continue
                hand = hand_of(o)
                if hand is None:
                    S.st["hand_wait"] += 1
                    continue
                nxt = sc.card_k(voc[int(o[H["next_card"]])])
                el = o[H["elixir"]] / 10000.0
                el = math.floor(el + 1e-9) if S.cfg["live"].elixir_floor else float(el)
                mrow = v.masks[i, k]

                def legal(card, mrow=mrow, hand=hand):
                    cm = sc.seg_to_cell_mask(mrow[1 + hand.index(card) * SLOT: 1 + (hand.index(card) + 1) * SLOT])
                    return cm if card in sc.ANYWHERE_CARDS_K else cm & BH.OWN_HALF
                reqs.append({"hist": S.hist, "t": t_p, "hand": hand, "next": nxt, "elixir": el, "tau": S.cfg["tau"],
                             "legal": legal, "t_look": t, "g": G.g, "seat": k, "board_raw": board_raw(o),
                             "towers": [float(o[H[q]]) for q in BH.TOWER_KEYS]})
                rw.append((i, k))
        if reqs:
            for (i, k), r, d in zip(rw, reqs, policy.decide_batch(reqs)):
                G = games[i]
                S = G.S[k]
                S.st["decisions"] += 1
                if k == a_:
                    G.m["dec"]["ours_" + G.mode] += 1
                S.st["below_tau"] += int(d["p_play"] < S.cfg["tau"])
                if d["play"]:
                    if specs[k]["kind"] == "hyb" and G.mode == specs[k]["fl_mode"]:
                        G.m["our_sup"] += 1
                        continue
                    lock = S.sched.commit_play(r["t_look"], {"card": d["card"], "x": int(d["x"]), "y": int(d["y"]),
                                                             "src": "model"})
                    S.st["lock_plays"].append((r["t_look"], lock))
        for i in act_idx:
            if tick[i] % OUR_TICKS:
                continue
            G = games[i]
            t = tick[i] / 20.0
            for k, S in G.S.items():
                if not S.sched.submit_due(t):
                    continue
                P = S.sched.pop_submit()
                if specs[k]["kind"] == "hyb" and G.mode == specs[k]["fl_mode"]:
                    G.m["dropped"] += 1
                    continue
                if actions[i, k]:
                    G.m["clash"] += 1
                    continue
                o = obs[i, k]
                hand = [sc.card_k(voc[int(c)]) if c > 0 and not o[HPEND[q]] else None for q, c in enumerate(o[HAND])]
                if P["card"] not in hand:
                    S.st["submit_fail"] += 1
                    S.st["fails"]["not_in_hand"] = S.st["fails"].get("not_in_hand", 0) + 1
                    continue
                q = hand.index(P["card"])
                cm = sc.seg_to_cell_mask(v.masks[i, k, 1 + q * SLOT: 1 + (q + 1) * SLOT])
                if P["card"] not in sc.ANYWHERE_CARDS_K:
                    cm = cm & BH.OWN_HALF
                x, y = P["x"], P["y"]
                if not cm[y, x]:
                    nl = sc.nearest_legal(cm, x, y)
                    if nl is None:
                        S.st["submit_fail"] += 1
                        S.st["fails"]["slot_closed"] = S.st["fails"].get("slot_closed", 0) + 1
                        continue
                    S.st["mask_reject"] += 1
                    x, y = nl
                col, row = sc.cell_to_own_tile(x, y)
                actions[i, k] = s.play(q, col, row)
                G.pend[k] = ("model", t, P["card"], x, y, q, voc[int(o[HAND[q]])], col, row)
                if specs[k]["kind"] == "hyb":
                    fl_note_own(G.F[k].seat, o, q, col, row)
        t2 = time.time()
        t_our += t2 - t1
        ill0 = v.infos[:, [I["illegal_0"], I["illegal_1"]]].copy()
        v.actions[:] = actions
        v.step()
        step += 1
        obs = v.observations
        ill1 = v.infos[:, [I["illegal_0"], I["illegal_1"]]]
        tick2 = obs[:, 0, H["tick"]]
        t_sim += time.time() - t2
        for i in act_idx:
            G = games[i]
            t = tick2[i] / 20.0
            for k in (0, 1):
                p = G.pend[k]
                if not (actions[i, k] and p is not None):
                    continue
                G.pend[k] = None
                src, tp, ck, x, y, sl, cf, col, row = p
                if ill1[i, k] > ill0[i, k]:
                    G.refused[k] += 1
                    if k in G.S:
                        G.S[k].st["fails"]["refused"] = G.S[k].st["fails"].get("refused", 0) + 1
                    continue
                G.plays[k].append([round(tp, 2), ck, int(x), int(y), src, G.mode if k == a_ else None])
                if k in G.S:
                    G.S[k].hist.add(tp, 0, ck, x, y)
                if specs[k]["kind"] == "hyb":
                    G.win[k].append((int(round(tp * 20)), (sl, cf, col, row)))
                ko = 1 - k
                if ko in G.S:
                    G.S[ko].chan.on_play(tp, ck, sc.GRID_W - 1 - x, sc.GRID_H - 1 - y)
            for k in (0, 1):
                if obs[i, k, H["elixir"]] >= 100000:
                    G.leak[k] += sc.elixir_rate(t) / 20.0
            o = obs[i, a_]
            if G.first_own is None and min(o[H["own_left_hp"]], o[H["own_right_hp"]]) <= 0:
                G.first_own = round(t, 2)
            if G.first_enemy is None and min(o[H["enemy_left_hp"]], o[H["enemy_right_hp"]]) <= 0:
                G.first_enemy = round(t, 2)
            if v.dones[i]:
                inf = v.infos[i]
                w = int(inf[I["winner"]])
                cr = [int(inf[I["crowns_0"]]), int(inf[I["crowns_1"]])]
                ehp = float(sum(max(0.0, float(o[q])) for q in EH))
                hogs = [[round(h[0], 2), round(h[1], 2), int((h[3] if h[3] is not None else ehp) < h[2] - 1e-6)]
                        for h in G.hogs.values()]
                rec = {"g": G.g, "seed": G.seed, "agent_seat": a_, "specs": specs, "rule_y": rule_y,
                       "t_end": round(t, 2), "winner": w,
                       "result": 1.0 if w == a_ else (0.0 if w == 1 - a_ else 0.5),
                       "crowns_for": cr[a_], "crowns_against": cr[1 - a_],
                       "fault": int(inf[I["fault"]]), "truncated": int(inf[I["truncated"]]),
                       "towers_end": {q: int(o[H[q]]) for q in CELL_KEYS},
                       "towers_max": {q: int(o[H[q]]) for q in MAXK},
                       "first_own_tower_t": G.first_own, "first_enemy_tower_t": G.first_enemy,
                       "plays": G.plays[a_], "opp_plays": G.plays[1 - a_], "refused": G.refused[a_],
                       "leak": round(G.leak[a_], 3), "opp_leak": round(G.leak[1 - a_], 3),
                       "mode": G.m, "hogs": hogs,
                       "ours": {str(k): {q: S.st[q] for q in ("decisions", "below_tau", "looks", "hand_wait",
                                                              "mask_reject", "submit_fail", "fails")}
                                for k, S in G.S.items()},
                       "fl": {str(k): dict(Gf.seat.stats) for k, Gf in G.F.items()},
                       "n_fl_err": len(G.fl_err), "fl_err": G.fl_err[:3]}
                if rec["fault"]:
                    si = v.seat_info(int(i), 0)
                    rec["fault_text"] = "%s: %s" % (si.get("fault"), str(si.get("fault_message"))[:300])
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                for Gf in G.F.values():
                    Gf.end()
                done_n += 1
                active[i] = False
                games[i] = None
                v.reset_env(int(i), 0)
        for i in np.flatnonzero(~active & (np.asarray(v.dones) != 0)):
            v.reset_env(int(i), 0)
        if time.time() - last_prog > progress_every:
            last_prog = time.time()
            w_ = time.time() - t_wall0
            print("[%s] %d/%d games, %.0fs, %.3f games/s, split fl %.0f our %.0f sim %.0f scan %.0f" % (
                arm["name"], done_n, n_games, w_, done_n / max(w_, 1e-9), t_fl, t_our, t_sim, t_scan), flush=True)
    fout.close()
    wall = time.time() - t_wall0
    v.close()
    meta = {"arm": arm["name"], "specs": specs, "agent_seat": a_, "rule_y": rule_y, "n_games": n_games,
            "seeds": [seeds[0], seeds[-1]], "n_envs": n_envs, "threads": threads, "wall_s": round(wall, 1),
            "games_per_s": round(n_games / wall, 4),
            "split_s": {"fl": round(t_fl, 1), "ours": round(t_our, 1), "sim": round(t_sim, 1), "scan": round(t_scan, 1)},
            "fl": {nm: {"ckpt": fl.ckpt, "adapter": fl.adapter, "fixes": sorted(fl.fixes or []), "timing": fl.timing(),
                        "rec": dict(getattr(fl, "rec", {})), "rec_err": list(getattr(fl, "rec_err", []))[:8]}
                   for nm, fl in fls.items()}, "steps": step}
    json.dump(meta, open(out_dir / "meta.json", "w"), indent=1)
    return meta
