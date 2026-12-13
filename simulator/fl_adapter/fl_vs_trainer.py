"""FirstLight policy (seat 0, Hog 2.6) vs our scripted trainer v3 (seat 1, beatdown deck) in crforge, CPU only.
usage: python fl_vs_trainer.py CKPT OUT_DIR N_GAMES SEED0"""
import json, os, site, sys, time, traceback
from pathlib import Path

SIM = Path.home() / "katacr-reproduction" / "sim"
site.addsitedir(str(SIM / "venv" / "lib" / "python3.11" / "site-packages"))
os.environ.setdefault("JAVA_HOME", str(SIM / "jdk21"))
sys.path.insert(0, str(SIM / "tuning"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
torch.set_num_threads(1)
from crforge_env import LadderConfig, VectorBattle
from trainer_bot import TrainerBotV3
import simcore as sc
from native_runner.training.v4.serve_policy import PolicyService
from native_runner.training.v4.policy_session import load_policy_v4
from fl_seat import FLSeat

INSTALL = SIM / "crforge" / "env" / "build" / "install" / "env"
TABLES = SIM / "crforge-cache" / "tables" / "16.635.8"
DT_TICKS = 5


def main(ckpt, out_dir, n_games, seed0):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    loaded = load_policy_v4(ckpt, device="cpu")
    svc = PolicyService(loaded, device="cpu", sample=os.environ.get("FL_SAMPLE") == "1")
    v = VectorBattle(1, 1, install=str(INSTALL), tables=str(TABLES),
                     config=LadderConfig(decision_ticks=DT_TICKS, max_ticks=400 * 20))
    s, voc = v.schema, list(v.vocabulary)
    H = s.header
    hx = lambda o, k: int(o[H[k][0]])
    fout = open(out / "games.jsonl", "a")
    for g in range(n_games):
        seed = seed0 + g
        v.reset([seed], list(sc.HOG26_CF), list(sc.BEATDOWN_CF))
        seat = FLSeat(s, voc, 0, sc.HOG26_CF, sc.BEATDOWN_CF, [0] * 8, f"crforge-{seed}", seed)
        trainer = TrainerBotV3(np.random.default_rng([seed, 4]))
        rpc = lambda req: svc.handle(json.loads(json.dumps(req)))
        t0 = time.time(); started = False; next_opp = 0.0
        plays, opp_plays, errors, leak, cap_s, n_act, inf_ms = [], [], [], 0.0, 0.0, 0, 0.0
        while True:
            o0, m0 = v.observations[0, 0], v.masks[0, 0]
            o1, m1 = v.observations[0, 1], v.masks[0, 1]
            tick = hx(o0, "tick"); t = tick / 20.0
            a0 = a1 = 0
            try:
                obs = seat.observation(o0, m0).to_dict()
                if not started:
                    el = hx(o0, "elixir") / 10000.0
                    r = rpc({"op": "start", "episode": seat.episode().to_dict(), "observation": obs,
                             "initial_elixir": {"0": el, "1": el}})
                    started = True
                elif tick < 90:
                    r = rpc({"op": "observe", "observation": obs})
                else:
                    r = rpc({"op": "act", "observation": obs})
                    n_act += 1; inf_ms += r["inference_ms"]
                    a0, info = seat.to_crforge(r["actions"], o0, m0)
                    if info:
                        plays.append([round(t, 2), voc[int(o0[H["hand_card"][info[0]]])], info[1], info[2],
                                      round(hx(o0, "elixir") / 1e4, 2)])
            except Exception as e:
                errors.append(f"t={t} {type(e).__name__}: {str(e)[:300]}")
                if len(errors) == 1:
                    traceback.print_exc()
                if len(errors) > 20:
                    break
            if t + 1e-9 >= next_opp:
                next_opp = t + 0.5
                n = hx(o1, "entity_count"); c = s.columns(o1)
                units = [{"name": voc[int(c["row"][j])] if c["row"][j] >= 0 else "?", "side": int(c["side"][j]),
                          "kind": int(c["kind"][j]), "x": float(c["x"][j]), "y": float(c["y"][j]),
                          "hp": int(c["hp"][j])} for j in range(n)]
                hand1 = [voc[int(x)] if x >= 0 else "?" for x in o1[list(H["hand_card"])]]
                a1 = int(trainer.act(t, hx(o1, "elixir") / 1e4, hand1, m1, units) or 0)
                if a1 and a1 < s.first_ability:
                    sl, col, row = s.decode(a1); opp_plays.append([round(t, 2), hand1[sl], col, row])
                else:
                    a1 = 0
            if hx(o0, "elixir") >= 100000:
                leak += DT_TICKS / 20.0 * sc.elixir_rate(t); cap_s += DT_TICKS / 20.0
            v.actions[:] = np.array([[a0, a1]], np.int32)
            v.step()
            if v.dones[0]:
                break
        inf = v.info(0)
        o0 = v.observations[0, 0]
        rec = {"g": g, "seed": seed, "t_end": round(hx(o0, "tick") / 20.0, 2), "winner": inf.get("winner"),
               "crowns_fl": inf.get("crowns_0"), "crowns_trainer": inf.get("crowns_1"), "fault": inf.get("fault"),
               "n_plays": len(plays), "n_opp_plays": len(opp_plays), "leak": round(leak, 2), "cap_s": round(cap_s, 1),
               "acts": n_act, "mean_inf_ms": round(inf_ms / max(1, n_act), 1), "wall_s": round(time.time() - t0, 1),
               "adapter": dict(seat.stats), "n_errors": len(errors), "errors": errors[:3], "plays": plays,
               "opp_plays": opp_plays}
        fout.write(json.dumps(rec) + "\n"); fout.flush()
        print(f"game {g} seed {seed} winner {rec['winner']} crowns {rec['crowns_fl']}-{rec['crowns_trainer']} "
              f"plays {len(plays)} leak {rec['leak']} err {len(errors)} wall {rec['wall_s']}", flush=True)
        try:
            svc.handle({"op": "end"})
        except Exception:
            pass
    v.close()
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
