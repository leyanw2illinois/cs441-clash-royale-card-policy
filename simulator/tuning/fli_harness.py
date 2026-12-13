"""fli (2026-12-09): crforge games with FirstLight on one or both seats (NEW file; flt_fl / bs_harness / fl_adapter are only
imported).

  mode "flfl": both seats FirstLight (one flt_fl.FLBatch, both seats in the same padded batch), mirror deck.
  mode "vs"  : seat 0 = the learner (bs_harness ModelSeat logic, as flt_harness), seat 1 = FirstLight.
FirstLight adapter: v1 (fl_seat2.FLSeat2: to_crforge at the decision) or Everlight (fl_seat_ev.FLSeatEv: plan() at the
decision, due() every tick, submitted() after the step) - chosen by the adapter class (has plan()).
crforge steps ONE tick; FL decides every 5 ticks on the current observation; continuous restarts aligned to 10 ticks.

Per FL seat the record keeps everything the replay format needs (fli_prep.py):
  init_hand (4 crforge names at tick 0), reveal (successive next_card values from tick 0, collapsed, first 8),
  plays [t_touch, card_cf, x, y (seat's own cell frame), slot, hand_cf(4), pending(4), next_cf, elixir, reserved]
  (t_touch = tick the command was given to crforge = when the card is placed; elixir / reserved at that tick).
shadow=K: games g < K run the reference PolicyService path (json round trip, CPU) for seat 1 on the same observations
(equivalence of the batched path); counts in meta["shadow"].
"""
import json
import math
import time
from pathlib import Path

import numpy as np

import bs_harness as BH
import simcore as sc

FL_TICKS, OUR_TICKS = 5, 2
SLOT = 576
CELL_KEYS = ("own_left_hp", "own_right_hp", "own_king_hp", "enemy_left_hp", "enemy_right_hp", "enemy_king_hp")


def run(mode, n_games, seed0, out_dir, fl, deck_cf, flags, policy=None, arm=None, n_envs=64, threads=2,
        max_seconds=400.0, shadow=0, progress_every=60.0, tag="fli"):
    from crforge_env import LadderConfig, VectorBattle
    assert mode in ("flfl", "vs")
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    n_envs = min(n_envs, n_games)
    v = VectorBattle(n_envs, threads, install=str(BH.INSTALL), tables=str(BH.TABLES),
                     config=LadderConfig(decision_ticks=1, max_ticks=int(max_seconds * 20)))
    s = v.schema
    voc = list(v.vocabulary)
    hx = lambda k: int(np.ravel(s.header[k])[0])
    H = {k: hx(k) for k in ("tick", "elixir", "elixir_reserved", "next_card") + CELL_KEYS + tuple(BH.TOWER_KEYS)}
    HAND = np.ravel(s.header["hand_card"]).astype(int)
    HPEND = np.ravel(s.header["hand_pending"]).astype(int)
    I = {k: int(np.ravel(s.info[k])[0]) for k in ("winner", "crowns_0", "crowns_1", "illegal_0", "illegal_1", "fault",
                                                  "truncated")}
    fl_seats = (0, 1) if mode == "flfl" else (1,)
    cfg0 = BH.default_cfg(arm) if mode == "vs" else None
    lat_t = OUR_TICKS * int(round(cfg0["live"].latency / BH.DT)) if mode == "vs" else 0
    RS = lat_t + 4
    ring = np.zeros((RS, n_envs, v.observations.shape[2]), np.int32) if mode == "vs" else None
    ref = None
    if shadow:
        from native_runner.training.v4.serve_policy import PolicyService
        from native_runner.training.v4.policy_session import load_policy_v4
        ref_loaded = load_policy_v4(fl.ckpt, device="cpu")
        ref = {"agree": 0, "differ": 0, "first_diff": [], "games": 0}

    def cfn(i):
        return voc[int(i)] if i >= 0 else None

    class Game:
        def __init__(self, g, step0):
            self.g, self.seed, self.step0 = g, seed0 + g, step0
            self.S = BH.ModelSeat(0, self.seed, cfg0) if mode == "vs" else None
            self.flg = {k: fl.game(s, voc, k, deck_cf, deck_cf, flags, "%s-%d-%d" % (tag, self.seed, k), self.seed)
                        for k in fl_seats}
            self.ev = {k: hasattr(self.flg[k].seat, "plan") for k in fl_seats}
            self.rec = {k: {"plays": [], "init_hand": None, "reveal": [], "decisions": 0, "requests": 0, "refused": 0,
                            "leak": 0.0, "err": []} for k in fl_seats}
            self.pend = {}
            self.svc = None
            self.svc_started = False
            if ref is not None and g < shadow:
                self.svc = PolicyService(ref_loaded, device="cpu")
                ref["games"] += 1

    def snap(o):
        return ([cfn(int(c)) for c in o[HAND]], [int(bool(o[q])) for q in HPEND], cfn(int(o[H["next_card"]])),
                round(float(o[H["elixir"]]) / 1e4, 4), round(float(o[H["elixir_reserved"]]) / 1e4, 4))

    def hand_of(o):
        ids = o[HAND]
        if (ids < 0).any() or o[HPEND].any():
            return None
        return [sc.card_k(voc[int(c)]) for c in ids]

    def board_raw(o):
        n = int(o[hx("entity_count")])
        E = None
        if n:
            c = s.columns(o)
            E = {k: np.asarray(c[k][:n]) for k in ("id", "kind", "side", "row", "x", "y", "hp", "max_hp", "deploy_ms")}
        MAXK = ("own_left_max_hp", "own_right_max_hp", "own_king_max_hp", "enemy_left_max_hp", "enemy_right_max_hp",
                "enemy_king_max_hp")
        return E, [float(o[H[q]]) for q in CELL_KEYS], [float(o[hx(q)]) for q in MAXK]

    fout = open(out_dir / "games.jsonl", "w")
    done_n, step, next_g = 0, 0, 0
    t_wall0 = last_prog = time.time()
    games = [None] * n_envs
    active = np.zeros(n_envs, bool)
    t_sim = t_fl = t_our = 0.0
    v.set_autoreset(False)
    v.reset([seed0 + g for g in range(n_envs)], list(deck_cf), list(deck_cf), slots0=list(flags), slots1=list(flags))
    for i in range(n_envs):
        games[i] = Game(i, 0); active[i] = True
    next_g = n_envs
    while True:
        if not active.any() and next_g >= n_games:
            break
        if step % 10 == 0 and next_g < n_games:
            for i in np.flatnonzero(~active):
                if next_g >= n_games:
                    break
                g = next_g; next_g += 1
                v.reset_env(int(i), int(seed0 + g))
                games[i] = Game(g, step); active[i] = True
        obs = v.observations
        if ring is not None:
            ring[step % RS] = obs[:, 0]
        tick = obs[:, 0, H["tick"]].copy()
        actions = np.zeros((n_envs, 2), np.int32)
        act_idx = np.flatnonzero(active)
        # ---------------- bookkeeping of the replay-format facts (hand at tick 0, next-card reveals)
        for i in act_idx:
            G = games[i]
            for k in fl_seats:
                R = G.rec[k]
                o = obs[i, k]
                if R["init_hand"] is None:
                    R["init_hand"] = [cfn(int(c)) for c in o[HAND]]
                if len(R["reveal"]) < 8:
                    nc = cfn(int(o[H["next_card"]]))
                    if not R["reveal"] or R["reveal"][-1] != nc:
                        R["reveal"].append(nc)
        # ---------------- FirstLight seats, every 5 ticks, one batch
        t0 = time.time()
        items, who = [], []
        for i in act_idx:
            if tick[i] % FL_TICKS == 0:
                for k in fl_seats:
                    items.append((games[i].flg[k], obs[i, k], v.masks[i, k], int(tick[i]))); who.append((i, k))
        if items:
            try:
                res = fl.step(items)
            except Exception:
                res = []
                for it, (i, k) in zip(items, who):
                    try:
                        res.append(fl.step([it])[0])
                    except Exception as e2:
                        res.append(None)
                        games[i].rec[k]["err"].append("t=%.2f %s: %s" % (it[3] / 20, type(e2).__name__, str(e2)[:160]))
            for (Gf, of, mf, tk), (i, k), r in zip(items, who, res):
                G = games[i]
                if G.svc is not None and k == 1:
                    ob = Gf.last_ob.to_dict()
                    rpc = lambda req: G.svc.handle(json.loads(json.dumps(req)))
                    if not G.svc_started:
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
                R = G.rec[k]
                R["decisions"] += 1
                if any(a.get("kind") == "play_card" for a in r):
                    R["requests"] += 1
                if G.ev[k]:
                    Gf.seat.plan(r, of, mf)
                else:
                    a, info = Gf.seat.to_crforge(r, of, mf)
                    if a:
                        actions[i, k] = a
                        G.pend[k] = (tk / 20.0, voc[int(of[HAND[info[0]]])], info[1], info[2], info[0], snap(of), None)
        for i in act_idx:                                      # Everlight: give due plays to crforge every tick
            G = games[i]
            for k in fl_seats:
                if not G.ev[k] or not G.flg[k].started or actions[i, k]:
                    continue
                of, mf = obs[i, k], v.masks[i, k]
                try:
                    a, info, p = G.flg[k].seat.due(of, mf)
                    G.flg[k].seat.pop_dropped()
                except Exception as e:
                    G.rec[k]["err"].append("t=%.2f %s: %s" % (tick[i] / 20, type(e).__name__, str(e)[:160]))
                    continue
                if a:
                    actions[i, k] = a
                    G.pend[k] = (tick[i] / 20.0, voc[int(of[HAND[info[0]]])], info[1], info[2], info[0], snap(of), p)
        t1 = time.time(); t_fl += t1 - t0
        # ---------------- learner seat 0 (mode vs): flt_harness / bs_harness logic every 0.1 s
        if mode == "vs":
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
                mrow = v.masks[i, 0]

                def legal(card, mrow=mrow, hand=hand):
                    cm = sc.seg_to_cell_mask(mrow[1 + hand.index(card) * SLOT: 1 + (hand.index(card) + 1) * SLOT])
                    return cm if card in sc.ANYWHERE_CARDS_K else cm & BH.OWN_HALF
                reqs.append({"hist": S.hist, "t": t_p, "hand": hand, "next": nxt, "elixir": el, "tau": S.cfg["tau"],
                             "legal": legal, "t_look": t, "g": G.g, "seat": 0, "board_raw": board_raw(o),
                             "towers": [float(o[H[q]]) for q in BH.TOWER_KEYS]})
                rw.append(i)
            if reqs:
                for i, r, d in zip(rw, reqs, policy.decide_batch(reqs)):
                    S = games[i].S
                    S.st["decisions"] += 1
                    if d["play"]:
                        lock = S.sched.commit_play(r["t_look"], {"card": d["card"], "x": int(d["x"]), "y": int(d["y"]),
                                                                 "src": "model"})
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
                    S.st["submit_fail"] += 1
                    continue
                q = hand.index(P["card"])
                cm = sc.seg_to_cell_mask(v.masks[i, 0, 1 + q * SLOT: 1 + (q + 1) * SLOT])
                if P["card"] not in sc.ANYWHERE_CARDS_K:
                    cm = cm & BH.OWN_HALF
                x, y = P["x"], P["y"]
                if not cm[y, x]:
                    nl = sc.nearest_legal(cm, x, y)
                    if nl is None:
                        S.st["submit_fail"] += 1
                        continue
                    S.st["mask_reject"] += 1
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
            G = games[i]
            t = tick2[i] / 20.0
            if mode == "vs":
                S = G.S
                if actions[i, 0] and S.pending_cmd is not None:
                    tp, card, x, y, src = S.pending_cmd
                    S.pending_cmd = None
                    if ill1[i, 0] > ill0[i, 0]:
                        S.st["submit_fail"] += 1
                    else:
                        S.hist.add(tp, 0, card, x, y)
                        S.st["plays"].append([round(tp, 2), card, x, y, src])
                o = obs[i, 0]
                if o[H["elixir"]] >= 100000:
                    S.st["leak"] += sc.elixir_rate(t) / 20.0
            for k in fl_seats:
                if obs[i, k, H["elixir"]] >= 100000:
                    G.rec[k]["leak"] += sc.elixir_rate(t) / 20.0
                if actions[i, k] and k in G.pend:
                    tp, cf, col, row, sl, sn, p = G.pend.pop(k)
                    ok = bool(ill1[i, k] == ill0[i, k])
                    if G.ev[k] and p is not None:
                        G.flg[k].seat.submitted(p, ok)
                    if not ok:
                        G.rec[k]["refused"] += 1
                        continue
                    fx, fy = sc.own_tile_to_cell(col, row)            # this seat's own cell frame
                    G.rec[k]["plays"].append([round(tp, 2), cf, int(fx), int(fy), int(sl)] + list(sn))
                    if mode == "vs":
                        ck = sc.card_k(cf)
                        x, y = sc.opp_tile_to_cell(col, row)
                        G.S.chan.on_play(tp, ck, x, y)
            if v.dones[i]:
                inf = v.infos[i]
                o = obs[i, 0]
                rec = {"g": G.g, "seed": G.seed, "mode": mode, "t_end": round(t, 2), "winner": int(inf[I["winner"]]),
                       "crowns_for": int(inf[I["crowns_0"]]), "crowns_against": int(inf[I["crowns_1"]]),
                       "fault": int(inf[I["fault"]]), "truncated": int(inf[I["truncated"]]),
                       "towers_end": {k: int(o[H[k]]) for k in CELL_KEYS}, "deck_cf": list(deck_cf), "flags": list(flags),
                       "fl": {str(k): {**{q: G.rec[k][q] for q in ("plays", "init_hand", "reveal", "decisions",
                                                                  "requests", "refused")},
                                       "leak": round(G.rec[k]["leak"], 2), "adapter": dict(G.flg[k].seat.stats),
                                       "n_errors": len(G.rec[k]["err"]), "errors": G.rec[k]["err"][:3]}
                              for k in fl_seats}}
                if mode == "vs":
                    st = G.S.st
                    rec.update({"plays": st["plays"], "decisions": st["decisions"], "leak": round(st["leak"], 3),
                                "submit_fail": st["submit_fail"], "mask_reject": st["mask_reject"]})
                    fp = [p_[1] for p_ in G.rec[1]["plays"]]
                    rec["fl"].update({"plays": len(fp), "leak": round(G.rec[1]["leak"], 2),
                                      "hog_share": round(sum(1 for c in fp if sc.card_k(c) == "hog-rider") / max(1, len(fp)), 3)})
                if rec["fault"]:
                    si = v.seat_info(int(i), 0)
                    rec["fault_text"] = "%s: %s" % (si.get("fault"), str(si.get("fault_message"))[:300])
                fout.write(json.dumps(rec) + "\n"); fout.flush()
                for k in fl_seats:
                    G.flg[k].end()
                if G.svc is not None:
                    G.svc.handle({"op": "end"})
                done_n += 1
                active[i] = False
                games[i] = None
                v.reset_env(int(i), 0)
        for i in np.flatnonzero(~active & (np.asarray(v.dones) != 0)):
            v.reset_env(int(i), 0)
        if time.time() - last_prog > progress_every:
            last_prog = time.time()
            w = time.time() - t_wall0
            print("[%s] %d/%d games, %.0fs, %.3f games/s, split fl %.0f our %.0f sim %.0f | fl %s" % (
                tag, done_n, n_games, w, done_n / max(w, 1e-9), t_fl, t_our, t_sim, fl.timing()), flush=True)
    fout.close()
    wall = time.time() - t_wall0
    v.close()
    meta = {"tag": tag, "mode": mode, "fl_ckpt": fl.ckpt, "fl_adapter": fl.adapter, "fl_fix": sorted(fl.fixes or []),
            "n_games": n_games, "seed0": seed0, "n_envs": n_envs, "threads": threads, "wall_s": round(wall, 1),
            "games_per_h": round(3600 * n_games / wall, 1),
            "split_s": {"fl": round(t_fl, 1), "ours": round(t_our, 1), "sim": round(t_sim, 1)}, "fl_timing": fl.timing(),
            "steps": step}
    if ref is not None:
        meta["shadow"] = ref
    json.dump(meta, open(out_dir / "meta.json", "w"), indent=1)
    return meta
