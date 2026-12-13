"""EXHIBITION (not a result against FirstLight as its authors run it): our pre_v3 (L10p: tau 0.08, lock 1.0 s,
perfect opponent-play info, default latency 0.57 s / submit 0.83 s, no shield, CPU) vs FirstLight through the
unvalidated v0 adapter (fl_seat.py).  Hog 2.6 on both sides, level 11 both, our seat = g % 2.
crforge steps 1 tick; our seat runs harness.ModelSeat logic every 2 ticks (0.1 s, as harness.run) on the
observation 12 ticks old; FL acts every 5 ticks on the current observation (first play of its turn only).
usage: python fl_exhibition.py FL_CKPT OUT_DIR G0 G1 SEED0     (games g in [G0, G1))
2026-12-08 (adapter v1): environment switches, all off by default (= the v0 run of 2026-12-07):
  FL_FIX=mult,pend,...  observation-contract corrections of fl_seat2.FLSeat2 (see its docstring); "all" for every fix
  FL_SAMPLE=1           FL decodes by sampling (serve_policy --sample, FL's own interactive default) instead of argmax
  FL_FORMS=1            FL's side plays hero Musketeer / evo Cannon / evo Skeletons (its trained deck); ours plain
  FL_DIAG=1             per-decision log OUT_DIR/diag.jsonl: gate logits, requested vs executed action, scalars"""
import json, math, os, sys, time, traceback
from pathlib import Path
HERE = Path(__file__).resolve().parent
SIM = Path.home() / "katacr-reproduction" / "sim"
sys.path.insert(0, str(SIM / "tuning")); sys.path.insert(0, str(HERE))
import harness                                     # read-only use: ModelSeat, frames, paths (adds crforge site dir)
import numpy as np
import torch
torch.set_num_threads(1)
import simcore as sc
from crforge_env import LadderConfig, VectorBattle
from policy_batch import BatchPolicy
from native_runner.training.v4.serve_policy import PolicyService
from native_runner.training.v4.policy_session import load_policy_v4
from fl_seat2 import FLSeat2 as FLSeat
import fl_diag
# 2026-12-09: FL_BRANCH=everlight -> FirstLight yes-delay "Everlight" seat (fl_seat_ev.FLSeatEv; needs env_ev.sh).
# Unset: exactly the v1 code path (fl_exhibition_v1.py is the file before this switch).
EV = os.environ.get("FL_BRANCH", "").strip().lower() == "everlight"
if EV:
    from fl_seat_ev import FLSeatEv as FLSeat, check_code_tree
    import fl_diag_ev
    check_code_tree()

LAT_TICKS = 12                                       # harness: round(0.57 / 0.1) = 6 steps of 2 ticks
OWN_HALF = harness.OWN_HALF
SLOT = 576


def main(ckpt, out_dir, g0, g1, seed0):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    pol = BatchPolicy(harness.WEIGHTS / "pre_v3.pt", harness.WEIGHTS / "t_pre_bin_kin_init.pt", device="cpu")
    svc = PolicyService(load_policy_v4(ckpt, device="cpu"), device="cpu", sample=os.environ.get("FL_SAMPLE") == "1")
    if os.environ.get("FL_SAMPLE") == "1":
        torch.manual_seed(int(seed0) + int(g0))
    done = set()
    if EV and (out / "games.jsonl").exists():   # resumable: a restart skips finished games, drops partial diag lines
        for l in open(out / "games.jsonl"):
            try:
                done.add(json.loads(l)["g"])
            except Exception:
                pass
        if (out / "diag.jsonl").exists():
            keep = []
            for l in open(out / "diag.jsonl"):
                try:
                    if json.loads(l)["g"] in done:
                        keep.append(l)
                except Exception:
                    pass
            open(out / "diag.jsonl", "w").writelines(keep)
    diag = (fl_diag_ev.DiagEv if EV else fl_diag.Diag)(svc, out / "diag.jsonl") if os.environ.get("FL_DIAG") == "1" else None
    v = VectorBattle(1, 1, install=str(harness.INSTALL), tables=str(harness.TABLES),
                     config=LadderConfig(decision_ticks=1, max_ticks=400 * 20))
    s, voc = v.schema, list(v.vocabulary)
    H = {k: int(np.ravel(s.header[k])[0]) for k in ("tick", "elixir", "next_card") + harness.TOWER_KEYS}
    HAND = np.ravel(s.header["hand_card"]).astype(int); HPEND = np.ravel(s.header["hand_pending"]).astype(int)
    I = {k: int(np.ravel(s.info[k])[0]) for k in ("winner", "crowns_0", "crowns_1", "illegal_0", "illegal_1", "fault")}
    live = sc.LiveParams(lock_mean=1.0, opp_info="perfect")
    cfg = {"tau": 0.08, "shield": False, "live": live, "legal": "live", "strict": False, "shield_opts": None,
           "log_ticks": False}
    fout = open(out / "games.jsonl", "a")
    rpc = lambda req: svc.handle(json.loads(json.dumps(req)))
    for g in range(g0, g1):
        if g in done:
            continue
        seed = seed0 + g; ko = g % 2; kf = 1 - ko
        # FL_FORMS=1: FL's side plays the specialist's trained forms (hero Musketeer, evo Cannon, evo Skeletons);
        # our side stays plain.  Diagnostic only (not the mirror benchmark).
        fflags = [0, 2, 1, 0, 0, 1, 0, 0] if os.environ.get("FL_FORMS") == "1" else [0] * 8
        if any(fflags):
            cfs = [s.slot_hero if f == 2 else s.slot_evolution if f == 1 else 0 for f in fflags]
            v.reset([seed], list(sc.HOG26_CF), list(sc.HOG26_CF), slots0=(cfs if kf == 0 else None),
                    slots1=(cfs if kf == 1 else None))
        else:
            v.reset([seed], list(sc.HOG26_CF), list(sc.HOG26_CF))
        S = harness.ModelSeat(ko, seed, cfg)
        fl = FLSeat(s, voc, kf, sc.HOG26_CF, sc.HOG26_CF, fflags, f"exh-{seed}", seed)
        ring = {}
        side = {k: {"plays": [], "leak": 0.0} for k in ("ours", "fl")}
        errors, started, t0, pend_fl = [], False, time.time(), None
        while True:
            obs = v.observations
            tick = int(obs[0, 0, H["tick"]]); t = tick / 20.0
            ring[tick] = obs[0, ko].copy(); ring.pop(tick - LAT_TICKS - 4, None)
            actions = np.zeros((1, 2), np.int32)
            # ---- FL seat
            if tick % 5 == 0:
                of, mf = obs[0, kf], v.masks[0, kf]
                try:
                    ob = fl.observation(of, mf).to_dict()
                    if not started:
                        el = of[H["elixir"]] / 1e4
                        rpc({"op": "start", "episode": fl.episode().to_dict(), "observation": ob,
                             "initial_elixir": {"0": el, "1": el}}); started = True
                    elif tick < 90:
                        rpc({"op": "observe", "observation": ob})
                    else:
                        if diag: diag.before(g, tick, of, ob, s)
                        r = rpc({"op": "act", "observation": ob})
                        if EV:                     # queue; given to crforge by fl.due() at its touch tick
                            plans = fl.plan(r["actions"], of, mf)
                            if diag: diag.after_plan(r["actions"], plans, fl)
                        else:
                            a, info = fl.to_crforge(r["actions"], of, mf)
                            if diag: diag.after(r["actions"], a, info, fl)
                            if a:
                                actions[0, kf] = a
                                pend_fl = (t, voc[int(of[HAND[info[0]]])], info[1], info[2])
                except Exception as e:
                    errors.append(f"t={t} {type(e).__name__}: {str(e)[:200]}")
                    if len(errors) == 1:
                        traceback.print_exc()
            if EV and started:
                try:
                    of, mf = obs[0, kf], v.masks[0, kf]
                    a, info, pq = fl.due(of, mf)
                    if a:
                        actions[0, kf] = a
                        pend_fl = (t, voc[int(of[HAND[info[0]]])], info[1], info[2]); pend_q = (pq, info)
                    for dq in fl.pop_dropped():
                        if diag: diag.accepted_ev(False, dq, None)
                except Exception as e:
                    errors.append(f"t={t} {type(e).__name__}: {str(e)[:200]}")
                    if len(errors) == 1:
                        traceback.print_exc()
            # ---- our seat (harness.ModelSeat logic, every 0.1 s)
            if tick % 2 == 0:
                for ev in S.chan.pop_due(t):
                    S.hist.add(ev[1], 1, ev[2], ev[3], ev[4])
                if S.sched.look_due(t):
                    t_p, free = S.sched.take_look(t)
                    o = ring.get(max(0, tick - LAT_TICKS), ring[min(ring)])
                    S.st["looks"] += 1
                    ids = o[HAND]
                    if free and not ((ids < 0).any() or o[HPEND].any()):
                        hand = [sc.card_k(voc[int(c)]) for c in ids]
                        el = math.floor(o[H["elixir"]] / 1e4 + 1e-9)
                        req = {"hist": S.hist, "t": t_p, "hand": hand, "next": sc.card_k(voc[int(o[H["next_card"]])]),
                               "elixir": el, "tau": 0.08, "legal": harness.live_legal, "t_look": t, "g": g, "seat": ko,
                               "towers": [float(o[H[q]]) for q in harness.TOWER_KEYS]}
                        d = pol.decide_batch([req])[0]
                        S.st["decisions"] += 1
                        if d["play"]:
                            lock = S.sched.commit_play(t, {"card": d["card"], "x": int(d["x"]), "y": int(d["y"]), "src": "model"})
                            S.st["lock_plays"].append((t, lock))
                    elif free:
                        S.st["hand_wait"] += 1
                if S.sched.submit_due(t):
                    P = S.sched.pop_submit()
                    o = obs[0, ko]
                    hand = [sc.card_k(voc[int(c)]) if c >= 0 and not o[HPEND[q]] else None for q, c in enumerate(o[HAND])]
                    if P["card"] not in hand:
                        S.st["submit_fail"] += 1
                    else:
                        q = hand.index(P["card"])
                        cm = sc.seg_to_cell_mask(v.masks[0, ko, 1 + q * SLOT: 1 + (q + 1) * SLOT]) & harness.live_legal(P["card"])
                        x, y = P["x"], P["y"]
                        if not cm[y, x]:
                            nl = sc.nearest_legal(cm, x, y)
                            if nl is None:
                                S.st["submit_fail"] += 1; x = None
                            else:
                                S.st["mask_reject"] += 1; x, y = nl
                        if x is not None:
                            col, row = sc.cell_to_own_tile(x, y)
                            actions[0, ko] = s.play(q, col, row)
                            S.pending_cmd = (t, P["card"], x, y, row)
            ill0 = v.infos[0, [I["illegal_0"], I["illegal_1"]]].copy()
            v.actions[:] = actions
            v.step()
            ill1 = v.infos[0, [I["illegal_0"], I["illegal_1"]]]
            if actions[0, ko] and S.pending_cmd is not None:
                tp, card, x, y, row = S.pending_cmd; S.pending_cmd = None
                if ill1[ko] == ill0[ko]:
                    S.hist.add(tp, 0, card, x, y); side["ours"]["plays"].append([round(tp, 2), card, row])
            if actions[0, kf] and pend_fl is not None:
                tp, cf, col, row = pend_fl; pend_fl = None
                if EV:
                    if diag: diag.accepted_ev(ill1[kf] == ill0[kf], pend_q[0], pend_q[1])
                    fl.submitted(pend_q[0], bool(ill1[kf] == ill0[kf]))
                elif diag: diag.accepted(ill1[kf] == ill0[kf])
                if ill1[kf] == ill0[kf]:
                    x, y = sc.opp_tile_to_cell(col, row)
                    S.chan.on_play(tp, sc.card_k(cf), x, y)
                    side["fl"]["plays"].append([round(tp, 2), sc.card_k(cf), row])
            o2 = v.observations[0]
            for k, nm in ((ko, "ours"), (kf, "fl")):
                if o2[k, H["elixir"]] >= 100000:
                    side[nm]["leak"] += sc.elixir_rate(t) / 20.0
            if v.dones[0]:
                break
        inf = v.infos[0]
        w = int(inf[I["winner"]])
        res = "draw" if w not in (0, 1) else ("win" if w == ko else "loss")
        rec = {"g": g, "seed": seed, "our_seat": ko, "t_end": round(int(v.observations[0, 0, H["tick"]]) / 20, 2),
               "result_ours": res, "winner_raw": w, "crowns_ours": int(inf[I["crowns_" + str(ko)]]),
               "crowns_fl": int(inf[I["crowns_" + str(kf)]]), "fault": int(inf[I["fault"]]),
               "ours": {"plays": side["ours"]["plays"], "leak": round(side["ours"]["leak"], 2),
                        "decisions": S.st["decisions"], "submit_fail": S.st["submit_fail"], "mask_reject": S.st["mask_reject"]},
               "fl": {"plays": side["fl"]["plays"], "leak": round(side["fl"]["leak"], 2), "adapter": dict(fl.stats)},
               "fl_cfg": {"fix": sorted(fl.fixes), "sample": os.environ.get("FL_SAMPLE") == "1", "ckpt": str(ckpt)},
               "n_errors": len(errors), "errors": errors[:3], "wall_s": round(time.time() - t0, 1)}
        if EV:
            rec["fl_cfg"].update(branch="everlight", jitter=fl.jitter)
        fout.write(json.dumps(rec) + "\n"); fout.flush()
        print(f"game {g} seat {ko} {res} {rec['crowns_ours']}-{rec['crowns_fl']} plays {len(side['ours']['plays'])}/"
              f"{len(side['fl']['plays'])} err {len(errors)} wall {rec['wall_s']}", flush=True)
        try:
            svc.handle({"op": "end"})
        except Exception:
            pass
    v.close()
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
