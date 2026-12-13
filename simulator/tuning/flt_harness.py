"""flt (2026-12-09): games of the learner (seat 0, bs_harness ModelSeat logic, BS policy) against batched FirstLight (seat 1,
flt_fl.FLBatch, adapter v1 by default).  NEW file; bs_harness.py / fl_adapter are only imported.

crforge steps ONE tick (as fl_exhibition.py): FL acts every 5 ticks on the current observation (first play of its turn),
the learner seat runs bs_harness's look / lock / submit logic every 2 ticks (0.1 s, bs_harness's step) on the observation
latency ticks old.  games.jsonl records have bs_harness's fields (seat-0 terms) plus "fl".  Game g = seed seed0 + g.
Single learner deck: envs restart as games finish, restarts aligned to 10-tick boundaries so every env's FL turn falls
on the same steps (one batch per 5 ticks).  Per-game learner decks: batches (all envs reset together, as bs_harness).

imit=True: every executed FL play is re-expressed in the learner's input format from FL's seat (own history: FL's plays
at their decision time in FL's cell frame, the learner's plays at command time as perfect opponent info; hand, next,
floor elixir, board from FL's own observation at the decision tick) -> OUT/fl_imit.npz (bs_decisions.npz layout,
label = hand slot, x / y = FL's executed cell) and mapping counts in meta.json["imit"].
shadow=K: games g < K also run the exact v1 path (PolicyService on CPU, json round trip, one session per game) on the same
observations; meta.json["shadow"] counts identical FL decisions (equivalence check of the batched path).
"""
import json
import math
import time
from pathlib import Path

import numpy as np

import bs_harness as BH
import simcore as sc
import policy_batch as PB
import bs_model as BM
from bs_policy import SAVE_KEYS

FL_TICKS, OUR_TICKS = 5, 2
SLOT = 576
CELL_KEYS = ("own_left_hp", "own_right_hp", "own_king_hp", "enemy_left_hp", "enemy_right_hp", "enemy_king_hp")
MAXK = ("own_left_max_hp", "own_right_max_hp", "own_king_max_hp", "enemy_left_max_hp", "enemy_right_max_hp",
        "enemy_king_max_hp")


def run(arm, n_games, seed0, out_dir, fl, policy, n_envs=64, threads=2, deck0=None, slots0=None, fl_deck=None,
        fl_flags=None, max_seconds=400.0, imit=False, shadow=0, shadow_ckpt=None, progress_every=60.0):
    from crforge_env import LadderConfig, VectorBattle
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    deck0 = list(deck0 or sc.HOG26_CF)
    per_game = isinstance(deck0[0], (list, tuple))
    fl_deck = list(fl_deck or sc.HOG26_CF)
    fl_flags = list(fl_flags or [0] * 8)
    n_envs = min(n_envs, n_games)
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
    cfg0 = BH.default_cfg(arm)
    lat_t = OUR_TICKS * int(round(cfg0["live"].latency / BH.DT))
    RS = lat_t + 4
    ring = np.zeros((RS, n_envs, v.observations.shape[2]), np.int32)
    ref = None
    if shadow:
        import json as _j
        import torch
        from native_runner.training.v4.serve_policy import PolicyService
        from native_runner.training.v4.policy_session import load_policy_v4
        ref_loaded = load_policy_v4(shadow_ckpt or fl.ckpt, device="cpu")
        ref = {"agree": 0, "differ": 0, "first_diff": [], "games": 0}

    class Game:
        def __init__(self, g, step0):
            self.g, self.seed, self.step0 = g, seed0 + g, step0
            self.S = BH.ModelSeat(0, self.seed, cfg0)
            self.flg = fl.game(s, voc, 1, fl_deck, deck0[g] if per_game else deck0, fl_flags, "flt-%d" % self.seed, self.seed)
            self.fl_plays, self.fl_leak, self.fl_err, self.pend_fl = [], 0.0, [], None
            self.first_own = self.first_enemy = None
            self.fl_dec = 0
            self.fl_hist = PB.History()
            self.fl_chan = sc.OppInfoChannel(sc.LiveParams(opp_info="perfect"), BH.rng_for(self.seed, 13))
            self.fl_seen = {}
            self.svc = None
            if ref is not None and g < shadow:
                self.svc = PolicyService(ref_loaded, device="cpu")
                ref["games"] += 1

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

    imit_log = {k: [] for k in SAVE_KEYS + BM.BOARD_KEYS}
    imit_meta = []
    imit_n = {}

    def cnt(k):
        imit_n[k] = imit_n.get(k, 0) + 1

    def imit_row(G, o, t, mf):
        """FL's decision state in the learner's input format (before its play is known to be executed)."""
        hand = hand_of(o)
        if hand is None:
            return "pending_slot", None
        nxt = sc.card_k(voc[int(o[H["next_card"]])])
        el = o[H["elixir"]] / 10000.0
        el = math.floor(el + 1e-9) if cfg0["live"].elixir_floor else float(el)
        pol = policy.pol
        pol.events = G.fl_hist.events
        d = pol.sample(t, hand, nxt, el)
        pol.events = []
        d["is_hog26"] = set(hand) <= PB.HOG26_SET
        A = PB.tensorize([d], pol.vocab)
        E, tw, mx = board_raw(o)
        Bd = BM.featurize(E, tw, mx, t, G.fl_seen)
        return "ok", (A, Bd, hand, el)

    fout = open(out_dir / "games.jsonl", "w")
    done_n, step, next_g = 0, 0, 0
    t_wall0 = last_prog = time.time()
    games = [None] * n_envs
    active = np.zeros(n_envs, bool)
    t_sim = t_fl = t_our = 0.0

    def start_batch():
        nonlocal next_g
        ids = list(range(next_g, min(next_g + n_envs, n_games)))
        pad = ids + [ids[-1]] * (n_envs - len(ids))
        if per_game:
            v.reset([seed0 + g for g in pad], [list(deck0[g]) for g in pad], [fl_deck] * n_envs,
                    slots0=[list(slots0[g]) if slots0 is not None else [0] * 8 for g in pad], slots1=[fl_flags] * n_envs)
        else:
            v.reset([seed0 + g for g in pad], deck0, fl_deck, slots0=(list(slots0) if slots0 is not None else None),
                    slots1=fl_flags)
        for i in range(n_envs):
            games[i] = Game(ids[i], step) if i < len(ids) else None
            active[i] = i < len(ids)
        next_g += len(ids)

    v.set_autoreset(per_game)
    start_batch()
    while True:
        if not active.any():
            if next_g >= n_games:
                break
            if per_game or step % 10 == 0:
                start_batch()
        if not per_game and step % 10 == 0 and next_g < n_games:
            for i in np.flatnonzero(~active):
                if next_g >= n_games:
                    break
                g = next_g; next_g += 1
                v.reset_env(int(i), int(seed0 + g))
                games[i] = Game(g, step); active[i] = True
        obs = v.observations
        ring[step % RS] = obs[:, 0]
        tick = obs[:, 0, H["tick"]].copy()
        actions = np.zeros((n_envs, 2), np.int32)
        act_idx = np.flatnonzero(active)
        # ---------------- FirstLight seat (seat 1), every 5 ticks, one batch
        t0 = time.time()
        items, who = [], []
        for i in act_idx:
            if tick[i] % FL_TICKS == 0:
                items.append((games[i].flg, obs[i, 1], v.masks[i, 1], int(tick[i]))); who.append(i)
        if items:
            try:
                res = fl.step(items)
            except Exception as e:                         # isolate the failing game(s)
                res = []
                for it, i in zip(items, who):
                    try:
                        res.append(fl.step([it])[0])
                    except Exception as e2:
                        res.append(None)
                        games[i].fl_err.append("t=%.2f %s: %s" % (it[3] / 20, type(e2).__name__, str(e2)[:160]))
            for (Gf, of, mf, tk), i, r in zip(items, who, res):
                G = games[i]
                t = tk / 20.0
                for ev in G.fl_chan.pop_due(t):
                    G.fl_hist.add(ev[1], 1, ev[2], ev[3], ev[4])
                if imit:
                    n = int(of[H["entity_count"]])
                    if n:
                        for uid in np.asarray(s.columns(of)["id"][:n]):
                            G.fl_seen.setdefault(int(uid), t)
                if G.svc is not None:
                    ob = Gf.last_ob.to_dict()
                    rpc = lambda req: G.svc.handle(json.loads(json.dumps(req)))
                    if tk == 0 or not getattr(G, "svc_started", False):
                        el = of[H["elixir"]] / 1e4
                        rpc({"op": "start", "episode": Gf.seat.episode().to_dict(), "observation": ob,
                             "initial_elixir": {"0": el, "1": el}}); G.svc_started = True
                    elif tk < 90:
                        rpc({"op": "observe", "observation": ob})
                    elif r is not None:
                        rr = rpc({"op": "act", "observation": ob})["actions"]
                        same = json.loads(json.dumps(rr)) == json.loads(json.dumps(r))
                        ref["agree" if same else "differ"] += 1
                        if not same and len(ref["first_diff"]) < 5:
                            ref["first_diff"].append({"g": G.g, "tick": tk, "ref": rr, "batched": r})
                if r is None:
                    continue
                G.fl_dec += 1
                a, info = Gf.seat.to_crforge(r, of, mf)
                if a:
                    actions[i, 1] = a
                    row_ = None
                    if imit:
                        st_, row_ = imit_row(G, of, t, mf)
                        if row_ is None:
                            row_ = st_
                    G.pend_fl = (t, voc[int(of[HAND[info[0]]])], info[1], info[2], info[0], row_, mf.copy() if imit else None)
        t1 = time.time(); t_fl += t1 - t0
        # ---------------- learner seat (seat 0), bs_harness logic every 0.1 s
        reqs, rw = [], []
        for i in act_idx:
            if tick[i] % OUR_TICKS:
                continue
            G = games[i]; S = G.S
            t = tick[i] / 20.0
            for ev in S.chan.pop_due(t):
                S.hist.add(ev[1], 1, ev[2], ev[3], ev[4])
            if not S.sched.look_due(t):
                continue
            t_p, free = S.sched.take_look(t)
            kb = min(lat_t, step - G.step0)
            o = ring[(step - kb) % RS, i]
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
            if S.cfg["legal"] == "mask":
                mrow = v.masks[i, 0]

                def legal(card, mrow=mrow, hand=hand):
                    cm = sc.seg_to_cell_mask(mrow[1 + hand.index(card) * SLOT: 1 + (hand.index(card) + 1) * SLOT])
                    return cm if card in sc.ANYWHERE_CARDS_K else cm & BH.OWN_HALF
            else:
                legal = BH.live_legal
            reqs.append({"hist": S.hist, "t": t_p, "hand": hand, "next": nxt, "elixir": el, "tau": S.cfg["tau"],
                         "legal": legal, "t_look": t, "g": G.g, "seat": 0, "board_raw": board_raw(o),
                         "towers": [float(o[H[q]]) for q in BH.TOWER_KEYS]})
            rw.append(i)
        if reqs:
            for i, r, d in zip(rw, reqs, policy.decide_batch(reqs)):
                S = games[i].S
                S.st["decisions"] += 1
                S.st["below_tau"] += int(d["p_play"] < S.cfg["tau"])
                if d["play"]:
                    lock = S.sched.commit_play(r["t_look"], {"card": d["card"], "x": int(d["x"]), "y": int(d["y"]), "src": "model"})
                    S.st["lock_plays"].append((r["t_look"], lock))
        for i in act_idx:
            if tick[i] % OUR_TICKS:
                continue
            G = games[i]; S = G.S
            t = tick[i] / 20.0
            if not S.sched.submit_due(t):
                continue
            P = S.sched.pop_submit()
            o = obs[i, 0]
            hand = [sc.card_k(voc[int(c)]) if c >= 0 and not o[HPEND[q]] else None for q, c in enumerate(o[HAND])]
            if P["card"] not in hand:
                S.st["submit_fail"] += 1; S.st["fails"]["not_in_hand"] = S.st["fails"].get("not_in_hand", 0) + 1
                continue
            q = hand.index(P["card"])
            cm = sc.seg_to_cell_mask(v.masks[i, 0, 1 + q * SLOT: 1 + (q + 1) * SLOT])
            if S.cfg["legal"] == "live":
                cm = cm & BH.live_legal(P["card"])
            elif P["card"] not in sc.ANYWHERE_CARDS_K:
                cm = cm & BH.OWN_HALF
            x, y = P["x"], P["y"]
            if not cm[y, x]:
                nl = sc.nearest_legal(cm, x, y)
                if nl is None:
                    S.st["submit_fail"] += 1; S.st["fails"]["slot_closed"] = S.st["fails"].get("slot_closed", 0) + 1
                    continue
                S.st["mask_reject"] += 1
                S.st["rejects"].append([P["card"], P["src"], x, y, nl[0], nl[1]])
                x, y = nl
            col, row = sc.cell_to_own_tile(x, y)
            actions[i, 0] = s.play(q, col, row)
            S.pending_cmd = (t, P["card"], x, y, P["src"])
        t2 = time.time(); t_our += t2 - t1
        ill0 = v.infos[:, [I["illegal_0"], I["illegal_1"]]].copy()
        v.actions[:] = actions
        v.step()
        step += 1
        obs = v.observations
        ill1 = v.infos[:, [I["illegal_0"], I["illegal_1"]]]
        tick2 = obs[:, 0, H["tick"]]
        t_sim += time.time() - t2
        for i in act_idx:
            G = games[i]; S = G.S
            t = tick2[i] / 20.0
            if actions[i, 0] and S.pending_cmd is not None:
                tp, card, x, y, src = S.pending_cmd
                S.pending_cmd = None
                if ill1[i, 0] > ill0[i, 0]:
                    S.st["submit_fail"] += 1; S.st["fails"]["refused"] = S.st["fails"].get("refused", 0) + 1
                else:
                    S.hist.add(tp, 0, card, x, y)
                    S.st["plays"].append([round(tp, 2), card, x, y, src])
                    G.fl_chan.on_play(tp, card, sc.GRID_W - 1 - x, sc.GRID_H - 1 - y)
            if actions[i, 1] and G.pend_fl is not None:
                tp, cf, col, row, sl, row_, mf = G.pend_fl
                G.pend_fl = None
                if ill1[i, 1] == ill0[i, 1]:
                    ck = sc.card_k(cf)
                    x, y = sc.opp_tile_to_cell(col, row)
                    S.chan.on_play(tp, ck, x, y)
                    G.fl_plays.append([round(tp, 2), ck, x, y, "fl"])
                    fx, fy = sc.GRID_W - 1 - x, sc.GRID_H - 1 - y          # FL's own cell frame
                    G.fl_hist.add(tp, 0, ck, fx, fy)
                    if imit:
                        cnt("fl_plays")
                        if isinstance(row_, str):
                            cnt("unmapped_" + row_)
                        else:
                            A, Bd, hand, el = row_
                            cm = sc.seg_to_cell_mask(mf[1 + sl * SLOT: 1 + (sl + 1) * SLOT])
                            if ck not in sc.ANYWHERE_CARDS_K:
                                cm = cm & BH.OWN_HALF
                            if hand[sl] != ck:
                                cnt("unmapped_slot_card_mismatch")
                            elif el < PB.cost_of(ck):
                                cnt("unmapped_unaffordable_floor_elixir")
                            elif not cm[fy, fx]:
                                cnt("unmapped_outside_learner_legal")
                            else:
                                cnt("mapped")
                                for k in SAVE_KEYS:
                                    imit_log[k].append(np.asarray(A[k][0]))
                                for k in BM.BOARD_KEYS:
                                    imit_log[k].append(np.asarray(Bd[k]))
                                imit_meta.append((G.seed, tp, sl, fx, fy))
            o = obs[i, 0]
            el = o[H["elixir"]] / 10000.0
            if el >= 10.0 - 1e-6:
                S.st["leak"] += sc.elixir_rate(t) / 20.0
                S.st["cap_s"] += 0.05
            if obs[i, 1, H["elixir"]] >= 100000:
                G.fl_leak += sc.elixir_rate(t) / 20.0
            if G.first_own is None and min(o[H["own_left_hp"]], o[H["own_right_hp"]]) <= 0:
                G.first_own = round(t, 2)
            if G.first_enemy is None and min(o[H["enemy_left_hp"]], o[H["enemy_right_hp"]]) <= 0:
                G.first_enemy = round(t, 2)
            if v.dones[i]:
                inf = v.infos[i]
                st = S.st
                fp = [p[1] for p in G.fl_plays]
                rec = {"g": G.g, "seed": G.seed, "t_end": round(t, 2), "winner": int(inf[I["winner"]]),
                       "crowns_for": int(inf[I["crowns_0"]]), "crowns_against": int(inf[I["crowns_1"]]),
                       "fault": int(inf[I["fault"]]), "truncated": int(inf[I["truncated"]]), "elixir_end": round(float(el), 3),
                       "towers_end": {k: int(o[H[k]]) for k in CELL_KEYS},
                       "princess_max": int(o[H["own_left_max_hp"]]), "enemy_princess_max": int(o[H["enemy_left_max_hp"]]),
                       "king_max": int(o[H["own_king_max_hp"]]), "enemy_king_max": int(o[H["enemy_king_max_hp"]]),
                       "first_own_tower_t": G.first_own, "first_enemy_tower_t": G.first_enemy,
                       "plays": st["plays"], "opp_plays": G.fl_plays, "decisions": st["decisions"],
                       "below_tau": st["below_tau"], "looks": st["looks"], "hand_wait": st["hand_wait"],
                       "mask_reject": st["mask_reject"], "submit_fail": st["submit_fail"], "leak": round(st["leak"], 3),
                       "lock_plays": st["lock_plays"], "locked_s": S.sched.locked_time(st["lock_plays"], t),
                       "rejects": st["rejects"], "cap_s": round(st["cap_s"], 1), "fails": st["fails"],
                       "fl": {"decisions": G.fl_dec, "plays": len(fp), "leak": round(G.fl_leak, 2),
                              "hog_share": round(fp.count("hog-rider") / max(1, len(fp)), 3),
                              "adapter": dict(G.flg.seat.stats), "n_errors": len(G.fl_err), "errors": G.fl_err[:3]}}
                if rec["fault"]:
                    si = v.seat_info(int(i), 0)
                    rec["fault_text"] = "%s: %s" % (si.get("fault"), str(si.get("fault_message"))[:300])
                fout.write(json.dumps(rec) + "\n"); fout.flush()
                G.flg.end()
                if G.svc is not None:
                    G.svc.handle({"op": "end"})
                done_n += 1
                active[i] = False
                games[i] = None
                if not per_game:
                    v.reset_env(int(i), 0)
        if not per_game:                     # idle envs must not be stepped while done (bs_harness)
            for i in np.flatnonzero(~active & (np.asarray(v.dones) != 0)):
                v.reset_env(int(i), 0)
        if time.time() - last_prog > progress_every:
            last_prog = time.time()
            w = time.time() - t_wall0
            print("[%s] %d/%d games, %.0fs, %.3f games/s, split fl %.0f our %.0f sim %.0f | fl %s" % (
                arm["name"], done_n, n_games, w, done_n / max(w, 1e-9), t_fl, t_our, t_sim, fl.timing()), flush=True)
    fout.close()
    wall = time.time() - t_wall0
    v.close()
    meta = {"arm": arm["name"], "opp": "fl", "fl_ckpt": fl.ckpt, "fl_adapter": fl.adapter, "fl_fix": sorted(fl.fixes or []),
            "fl_sample": fl.sample, "fl_roundtrip": fl.roundtrip, "n_games": n_games, "seed0": seed0, "n_envs": n_envs,
            "threads": threads, "wall_s": round(wall, 1), "games_per_s": round(n_games / wall, 4),
            "split_s": {"fl": round(t_fl, 1), "ours": round(t_our, 1), "sim": round(t_sim, 1)}, "fl_timing": fl.timing(),
            "steps": step, "per_game_decks": per_game}
    if imit:
        meta["imit"] = imit_n
        if imit_meta:
            M = np.array(imit_meta, dtype=np.float64)
            D = {k: np.stack(v_) for k, v_ in imit_log.items() if v_}
            D = {k: (v_.astype(np.int16) if v_.dtype == np.int64 else (v_.astype(np.float16) if k in ("h_agef", "u_f") else v_))
                 for k, v_ in D.items()}
            D.update({"seed": M[:, 0].astype(np.int64), "t": M[:, 1].astype(np.float32), "label": M[:, 2].astype(np.int64),
                      "x": M[:, 3].astype(np.int64), "y": M[:, 4].astype(np.int64),
                      "p_play": np.full(len(M), np.nan, np.float32), "tau": np.full(len(M), np.nan, np.float32),
                      "logp_card": np.zeros(len(M), np.float32), "logp_cell": np.zeros(len(M), np.float32)})
            np.savez(out_dir / "fl_imit.npz", **D)
    if ref is not None:
        meta["shadow"] = ref
    json.dump(meta, open(out_dir / "meta.json", "w"), indent=1)
    return meta
