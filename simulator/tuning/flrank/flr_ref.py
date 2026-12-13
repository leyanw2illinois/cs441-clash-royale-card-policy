"""flrank (2026-12-11): replay check of the two-process harness (NEW file).

  python flr_ref.py --run DIR --seed S --seat K [--engine svc|batch] [--device cpu]

Replays one game of DIR/acts.jsonl: seat 1-K gets exactly the crforge commands it gave in the two-FL game, seat K is
driven by the single-FL path of policy pol[K], in one process with only that policy's code tree:
  engine svc   : FirstLight's own PolicyService (serve_policy, JSON round trip, CPU) with the fl_exhibition.py sequence
                 (tick 0 start, < 90 observe, act every 5 ticks; v1 to_crforge / Everlight plan + due every tick +
                 submitted), i.e. the single-FL runner of 3.30 / 3.34 / 3.41;
  engine batch : flt_fl.FLBatch in process (the flt / fli path), one game.
Every tick, seat K's crforge command must equal the logged one.  Stops at the first difference.  Writes
OUT/validate/ref_<seed>_s<K>_<engine>.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flr_common as C                         # noqa: E402


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--seat", type=int, required=True)
    ap.add_argument("--engine", default="svc", choices=["svc", "batch"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--vdir", default="validate", help="output folder under out/flrank")
    a = ap.parse_args()
    run = Path(a.run)
    L = None
    for l_ in open(run / "acts.jsonl"):
        d = json.loads(l_)
        if d["seed"] == a.seed:
            L = d
    assert L is not None, "seed not in acts.jsonl"
    K = a.seat
    name = L["pol"][K]
    C.setup_tree(name)
    import numpy as np                         # noqa: E402
    import torch                               # noqa: E402
    torch.set_num_threads(1)
    import simcore as sc                       # noqa: E402,F401
    import bs_harness as BH                    # noqa: E402
    import flt_fl                              # noqa: E402
    nr = C.check_tree(name)
    from crforge_env import LadderConfig, VectorBattle
    P = C.POL[name]
    v = VectorBattle(1, 1, install=str(BH.INSTALL), tables=str(BH.TABLES),
                     config=LadderConfig(decision_ticks=1, max_ticks=int(C.MAX_SECONDS * 20)))
    s, voc = v.schema, list(v.vocabulary)
    H = {k: int(np.ravel(s.header[k])[0]) for k in ("tick", "elixir", "own_left_hp", "own_right_hp", "own_king_hp",
                                                     "enemy_left_hp", "enemy_right_hp", "enemy_king_hp")}
    I = {k: int(np.ravel(s.info[k])[0]) for k in ("winner", "crowns_0", "crowns_1", "illegal_0", "illegal_1")}
    v.reset([a.seed], list(C.DECK), list(C.DECK), slots0=list(C.FLAGS), slots1=list(C.FLAGS))
    fixes = set(P["fix"].split(","))
    if a.engine == "svc":
        from native_runner.training.v4.serve_policy import PolicyService
        from native_runner.training.v4.policy_session import load_policy_v4
        Seat = flt_fl.load_adapter(P["adapter"])
        fl = Seat(s, voc, K, list(C.DECK), list(C.DECK), list(C.FLAGS), C.episode_id(a.seed, K), a.seed, fixes=fixes)
        svc = PolicyService(load_policy_v4(P["ckpt"], device="cpu"), device="cpu")
        rpc = lambda req: svc.handle(json.loads(json.dumps(req)))
        G = None
    else:
        FB = flt_fl.FLBatch(P["ckpt"], device=a.device, fixes=fixes, adapter=P["adapter"])
        G = FB.game(s, voc, K, list(C.DECK), list(C.DECK), list(C.FLAGS), C.episode_id(a.seed, K), a.seed)
        fl = G.seat
    ev = hasattr(fl, "plan")
    opp = {t: x for t, x in L["acts"][str(1 - K)]}
    mine = {t: x for t, x in L["acts"][str(K)]}
    started = False
    n_tick = n_dec = n_cmd = n_req = 0
    first_diff, errors = None, []
    t0 = time.time()
    while True:
        obs = v.observations
        tick = int(obs[0, 0, H["tick"]])
        of, mf = obs[0, K], v.masks[0, K]
        actions = np.zeros((1, 2), np.int32)
        pq = None
        if tick % C.FL_TICKS == 0:
            try:
                if G is None:
                    ob = fl.observation(of, mf).to_dict()
                    r = None
                    if not started:
                        el = of[H["elixir"]] / 1e4
                        rpc({"op": "start", "episode": fl.episode().to_dict(), "observation": ob,
                             "initial_elixir": {"0": el, "1": el}}); started = True
                    elif tick < 90:
                        rpc({"op": "observe", "observation": ob})
                    else:
                        r = rpc({"op": "act", "observation": ob})["actions"]
                else:
                    r = FB.step([(G, of, mf, tick)])[0]
                    started = G.started
                if r is not None:
                    n_dec += 1
                    if any(x.get("kind") == "play_card" for x in r):
                        n_req += 1
                    if ev:
                        fl.plan(r, of, mf)
                    else:
                        x, info = fl.to_crforge(r, of, mf)
                        if x:
                            actions[0, K] = x
            except Exception as e:
                errors.append("t=%.2f %s: %s" % (tick / 20, type(e).__name__, str(e)[:200]))
        if ev and started and not actions[0, K]:
            try:
                x, info, pq = fl.due(of, mf)
                fl.pop_dropped()
                if x:
                    actions[0, K] = x
            except Exception as e:
                errors.append("t=%.2f %s: %s" % (tick / 20, type(e).__name__, str(e)[:200]))
        n_tick += 1
        if int(actions[0, K]) != int(mine.get(tick, 0)):
            first_diff = {"tick": tick, "ref": int(actions[0, K]), "logged": int(mine.get(tick, 0))}
            break
        if actions[0, K]:
            n_cmd += 1
        actions[0, 1 - K] = opp.get(tick, 0)
        ill0 = v.infos[0, [I["illegal_0"], I["illegal_1"]]].copy()
        v.actions[:] = actions
        v.step()
        ill1 = v.infos[0, [I["illegal_0"], I["illegal_1"]]]
        if ev and actions[0, K] and pq is not None:
            fl.submitted(pq, bool(ill1[K] == ill0[K]))
        if v.dones[0]:
            break
    o2 = v.observations[0]
    inf = v.infos[0]
    end = {"end_tick": int(o2[0, H["tick"]]), "winner_raw": int(inf[I["winner"]]),
           "crowns": [int(inf[I["crowns_0"]]), int(inf[I["crowns_1"]])],
           "towers0": {q: int(o2[0, H[q]]) for q in H if q not in ("tick", "elixir")}}
    same_end = (first_diff is None and end["end_tick"] == L["end_tick"] and end["winner_raw"] == L["winner_raw"]
                and end["crowns"] == L["crowns"] and all(end["towers0"][q] == L["towers"]["0"][q] for q in end["towers0"]))
    res = {"seed": a.seed, "seat": K, "pol": name, "engine": a.engine, "device": a.device if a.engine == "batch" else "cpu", "native_runner": nr, "ticks_compared": n_tick,
           "decisions": n_dec, "requests": n_req, "commands_equal": n_cmd, "commands_logged": len(mine),
           "first_diff": first_diff, "same_end": bool(same_end), "end": end,
           "logged_end": {k: L[k] for k in ("end_tick", "winner_raw", "crowns")}, "n_errors": len(errors),
           "errors": errors[:3], "wall_s": round(time.time() - t0, 1)}
    od = C.OUT / a.vdir
    od.mkdir(parents=True, exist_ok=True)
    (od / ("ref_%d_s%d_%s.json" % (a.seed, K, a.engine))).write_text(json.dumps(res, indent=1))
    print("REF", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
