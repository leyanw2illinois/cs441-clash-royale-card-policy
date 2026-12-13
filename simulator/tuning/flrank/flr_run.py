"""flrank (2026-12-11): FirstLight-vs-FirstLight head-to-head games in crforge, each policy in its own process (NEW file).

  python flr_run.py --pair A,B --name N [--seed0 S --games G --envs E --device cuda --outdir DIR]

Hog 2.6 mirror (bsd deck 0, plain), level 11, crforge LadderConfig(decision_ticks=1) defaults (mask version 2, 20-tick
= 1.0 s play delay, abilities never requested by the adapters), both policies argmax.  Game g = seed seed0 + g;
policy A sits in seat g % 2 (alternating).  crforge steps one tick; each FL worker (flr_worker.py, its own code tree)
decides every 5 ticks; continuous restarts aligned to 10 ticks, as fli_harness.py.
Per game (games.jsonl): result, crowns, towers, G and score for A, per seat: accepted plays, elixir leaked (elixir at 10,
rate / 20 per tick, as fli), refused commands, adapter stats, Hog units tracked every 2 ticks from the seat's own
observation (rs3_run.HogRouter rule: reached = enemy tower HP sum at the Hog's disappearance < at its first sight - 1).
acts.jsonl: every crforge command of both seats [tick, action] for the replay check (flr_ref.py).
Resumable: seeds already in games.jsonl are skipped; flr_done.json is written LAST.
"""
import argparse
import hashlib
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flr_common as C                          # noqa: E402
sys.path.insert(0, str(C.TUN))
import numpy as np                              # noqa: E402
import simcore as sc                            # noqa: E402
import bs_harness as BH                         # noqa: E402  (adds the crforge site dir)
from crforge_env import LadderConfig, VectorBattle   # noqa: E402

CELL_KEYS = ("own_left_hp", "own_right_hp", "own_king_hp", "enemy_left_hp", "enemy_right_hp", "enemy_king_hp")


class Worker:
    def __init__(self, name, device, log, b1=True):
        self.name, self.ev = name, C.POL[name]["ev"]
        self.p = subprocess.Popen([C.PY, "-u", str(HERE / "flr_worker.py"), name, device] + (["b1"] if b1 else []),
                                  stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=open(log, "a"))
        self.hello = self.recv()
        self.res = []

    def send(self, m):
        pickle.dump(m, self.p.stdin, protocol=pickle.HIGHEST_PROTOCOL)
        self.p.stdin.flush()

    def recv(self):
        return pickle.load(self.p.stdout)

    def close(self):
        self.send({"op": "quit"})
        r = self.recv()
        self.p.wait(timeout=60)
        return r


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--pair", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed0", type=int, default=None)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--envs", type=int, default=50)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--outdir", default=str(C.OUT))
    ap.add_argument("--batched", action="store_true", help="padded multi-game FL calls (first pilot); default: one call per game")
    a = ap.parse_args()
    A, B = a.pair.split(",")
    assert A in C.POL and B in C.POL and A != B
    seed0 = C.PAIR_SEED0[(A, B)] if a.seed0 is None else a.seed0
    assert C.SEED_LO <= seed0 and seed0 + a.games - 1 <= C.SEED_HI, "seeds outside 299000-299299"
    out = Path(a.outdir) / a.name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "flr_done.json").is_file():
        print("skip (done):", out)
        return
    done = set()
    if (out / "games.jsonl").exists():
        for l_ in open(out / "games.jsonl"):
            try:
                done.add(json.loads(l_)["seed"])
            except Exception:
                pass
        # drop a partial acts line of an unfinished game
        if (out / "acts.jsonl").exists():
            keep = [l_ for l_ in open(out / "acts.jsonl") if l_.strip() and json.loads(l_)["seed"] in done]
            open(out / "acts.jsonl", "w").writelines(keep)
    todo = [g for g in range(a.games) if seed0 + g not in done]
    print("pair %s vs %s, seeds %d..%d, %d to play (%d done)" % (A, B, seed0, seed0 + a.games - 1, len(todo), len(done)),
          flush=True)
    if not todo:
        (out / "flr_done.json").write_text(json.dumps({"games": len(done)}))
        print("FLR_DONE", out, len(done), "games", flush=True)
        return
    W = {A: Worker(A, a.device, out / ("worker_%s.log" % A), not a.batched),
         B: Worker(B, a.device, out / ("worker_%s.log" % B), not a.batched)}
    for w in W.values():
        print("worker", w.hello, flush=True)
    assert W[A].hello["voc_hash"] == W[B].hello["voc_hash"]
    n_envs = min(a.envs, max(1, len(todo)))
    v = VectorBattle(n_envs, a.threads, install=str(BH.INSTALL), tables=str(BH.TABLES),
                     config=LadderConfig(decision_ticks=1, max_ticks=int(C.MAX_SECONDS * 20)))
    s = v.schema
    voc = list(v.vocabulary)
    assert W[A].hello["voc_hash"] == hashlib.md5("\n".join(voc).encode()).hexdigest()
    hx = lambda k: int(np.ravel(s.header[k])[0])
    H = {k: hx(k) for k in ("tick", "elixir", "entity_count") + CELL_KEYS}
    I = {k: int(np.ravel(s.info[k])[0]) for k in ("winner", "crowns_0", "crowns_1", "illegal_0", "illegal_1", "fault",
                                                  "truncated")}
    ishog = []
    for nm in voc:
        try:
            ishog.append(sc.unit_class(nm) == "hog-rider")
        except Exception:
            ishog.append(False)
    ishog = np.array(ishog)
    EH = [H[q] for q in ("enemy_left_hp", "enemy_right_hp", "enemy_king_hp")]

    fout = open(out / "games.jsonl", "a")
    aout = open(out / "acts.jsonl", "a")
    games = [None] * n_envs
    active = np.zeros(n_envs, bool)
    queue = list(todo)
    step = 0
    t_w0 = last = time.time()
    t_sim = t_wk = 0.0
    n_done = 0

    def new_game(i, g):
        seatA = g % 2
        pol = {seatA: A, 1 - seatA: B}
        G = {"g": g, "seed": seed0 + g, "pol": pol, "step0": step,
             "side": {k: {"plays": [], "leak": 0.0, "refused": 0, "acts": [], "hogs": {}} for k in (0, 1)}}
        for k in (0, 1):
            W[pol[k]].new.append((int(i), k, seed0 + g))
        return G

    for w in W.values():
        w.new = []
    first = queue[:n_envs]
    queue = queue[n_envs:]
    v.set_autoreset(False)
    v.reset([seed0 + g for g in first], list(C.DECK), list(C.DECK), slots0=list(C.FLAGS), slots1=list(C.FLAGS))
    for i, g in enumerate(first):
        games[i] = new_game(i, g)
        active[i] = True
    while active.any() or queue:
        if step % 10 == 0 and queue:
            for i in np.flatnonzero(~active):
                if not queue:
                    break
                g = queue.pop(0)
                v.reset_env(int(i), int(seed0 + g))
                games[i] = new_game(i, g)
                active[i] = True
        obs = v.observations
        masks = v.masks
        tick = obs[:, 0, H["tick"]].copy()
        act_idx = np.flatnonzero(active)
        t0 = time.time()
        for nm, w in W.items():
            sl, tk, rows_o, rows_m = [], [], [], []
            for i in act_idx:
                G = games[i]
                k = 0 if G["pol"][0] == nm else 1
                if w.ev or tick[i] % C.FL_TICKS == 0:
                    sl.append(int(i)); tk.append(int(tick[i]))
                    rows_o.append(obs[i, k]); rows_m.append(masks[i, k])
            msg = {"op": "step", "res": w.res, "new": w.new, "slots": sl, "ticks": tk,
                   "obs": np.stack(rows_o) if rows_o else np.zeros((0,) + obs.shape[2:], obs.dtype),
                   "mask": np.stack(rows_m) if rows_m else np.zeros((0,) + masks.shape[2:], masks.dtype)}
            w.res, w.new = [], []
            w.send(msg)
        actions = np.zeros((n_envs, 2), np.int32)
        info = {}
        for nm, w in W.items():
            r = w.recv()
            for slot, x in r["act"].items():
                G = games[slot]
                k = 0 if G["pol"][0] == nm else 1
                actions[slot, k] = x[0]
                info[(slot, k)] = x
        t1 = time.time(); t_wk += t1 - t0
        # Hog tracking every 2 ticks from each seat's own observation (rs3_run.HogRouter rule)
        for i in act_idx:
            if tick[i] % 2:
                continue
            for k in (0, 1):
                o = obs[i, k]
                t = float(tick[i]) / 20.0
                D = games[i]["side"][k]["hogs"]
                ehp = float(sum(max(0.0, float(o[q])) for q in EH))
                n = int(o[H["entity_count"]])
                seen = set()
                if n:
                    c = s.columns(o)
                    ids, side, row = np.asarray(c["id"][:n]), np.asarray(c["side"][:n]), np.asarray(c["row"][:n])
                    mm = (side == 0) & ishog[np.clip(row, 0, len(ishog) - 1)]
                    for u in ids[mm]:
                        u = int(u)
                        seen.add(u)
                        h = D.get(u)
                        if h is None:
                            D[u] = {"t0": t, "t1": t, "ehp0": ehp, "ehp_end": None}
                        elif h["ehp_end"] is None:
                            h["t1"] = t
                for u, h in D.items():
                    if u not in seen and h["ehp_end"] is None:
                        h["ehp_end"] = ehp
        ill0 = v.infos[:, [I["illegal_0"], I["illegal_1"]]].copy()
        v.actions[:] = actions
        v.step()
        step += 1
        obs2 = v.observations
        ill1 = v.infos[:, [I["illegal_0"], I["illegal_1"]]]
        tick2 = obs2[:, 0, H["tick"]]
        t_sim += time.time() - t1
        ended = []
        for i in act_idx:
            G = games[i]
            t = tick2[i] / 20.0
            for k in (0, 1):
                Sd = G["side"][k]
                if obs2[i, k, H["elixir"]] >= 100000:
                    Sd["leak"] += sc.elixir_rate(t) / 20.0
                if actions[i, k]:
                    ok = bool(ill1[i, k] == ill0[i, k])
                    W[G["pol"][k]].res.append((int(i), ok))
                    Sd["acts"].append([int(tick[i]), int(actions[i, k])])
                    x = info[(int(i), k)]
                    if ok:
                        Sd["plays"].append([round(float(tick[i]) / 20.0, 2), x[1], x[3], x[4], x[2]])
                    else:
                        Sd["refused"] += 1
            if v.dones[i]:
                ended.append(i)
        if ended:
            recs = {}
            for nm, w in W.items():
                sl = [int(i) for i in ended]
                w.send({"op": "end", "res": w.res, "end": sl})
                w.res = []
                recs[nm] = w.recv()["rec"]
            for i in ended:
                G = games[i]
                inf = v.infos[i]
                o0, o1 = obs2[i, 0], obs2[i, 1]
                tw = {0: {q: int(o0[H[q]]) for q in CELL_KEYS}, 1: {q: int(o1[H[q]]) for q in CELL_KEYS}}
                cr = {0: int(inf[I["crowns_0"]]), 1: int(inf[I["crowns_1"]])}
                w_ = int(inf[I["winner"]])
                kA = 0 if G["pol"][0] == A else 1
                kB = 1 - kA
                own = sum(tw[kA][q] for q in CELL_KEYS[:3]); en = sum(tw[kA][q] for q in CELL_KEYS[3:])
                GA = (own - en) / 1000.0 + 2.0 * (cr[kA] - cr[kB])
                sA = 1.0 if w_ == kA else (0.0 if w_ == kB else 0.5)
                rec = {"g": G["g"], "seed": G["seed"], "A": A, "B": B, "seat_A": kA, "t_end": round(float(tick2[i]) / 20, 2),
                       "winner_raw": w_, "crowns": [cr[0], cr[1]], "fault": int(inf[I["fault"]]),
                       "truncated": int(inf[I["truncated"]]), "towers": tw, "G_A": round(GA, 4), "score_A": sA,
                       "seat": {}}
                for k in (0, 1):
                    Sd = G["side"][k]
                    hogs = [[round(h["t0"], 2), round(h["t1"], 2), bool(h["ehp_end"] is not None and h["ehp_end"] < h["ehp0"] - 1)]
                            for h in Sd["hogs"].values()]
                    hp = [p for p in Sd["plays"] if p[1] == "HogRider"]
                    rec["seat"][str(k)] = {"pol": G["pol"][k], "plays": Sd["plays"], "n_plays": len(Sd["plays"]),
                                           "leak": round(Sd["leak"], 3), "refused": Sd["refused"], "hogs": hogs,
                                           "n_hog_plays": len(hp), "first_hog": hp[0][0] if hp else None,
                                           "worker": recs[G["pol"][k]][int(i)]}
                if rec["fault"]:
                    si = v.seat_info(int(i), 0)
                    rec["fault_text"] = "%s: %s" % (si.get("fault"), str(si.get("fault_message"))[:300])
                fout.write(json.dumps(rec) + "\n"); fout.flush()
                aout.write(json.dumps({"seed": G["seed"], "pol": [G["pol"][0], G["pol"][1]], "t_end": rec["t_end"],
                                       "end_tick": int(tick2[i]), "winner_raw": w_, "crowns": rec["crowns"],
                                       "towers": tw, "acts": {str(k): G["side"][k]["acts"] for k in (0, 1)}}) + "\n")
                aout.flush()
                n_done += 1
                active[i] = False
                games[i] = None
                v.reset_env(int(i), 0)
        for i in np.flatnonzero(~active & (np.asarray(v.dones) != 0)):
            v.reset_env(int(i), 0)
        if time.time() - last > 60:
            last = time.time()
            wl = time.time() - t_w0
            print("[%s] %d/%d games, step %d, %.0fs, workers %.0fs sim %.0fs" % (a.name, n_done, len(todo), step, wl,
                                                                                 t_wk, t_sim), flush=True)
    fout.close(); aout.close()
    bye = {nm: w.close() for nm, w in W.items()}
    v.close()
    wall = time.time() - t_w0
    meta = {"A": A, "B": B, "seed0": seed0, "fl_calls": "padded multi-game" if a.batched else "one per game (b1)", "games": a.games, "played_now": len(todo), "n_envs": n_envs,
            "wall_s": round(wall, 1), "steps": step, "split_s": {"workers": round(t_wk, 1), "sim": round(t_sim, 1)},
            "workers": {nm: {**W[nm].hello, **bye[nm]} for nm in W}, "deck": C.DECK, "flags": C.FLAGS,
            "config": "LadderConfig(decision_ticks=1, max_ticks=8000) defaults: mask version 2, level 11"}
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    n = sum(1 for _ in open(out / "games.jsonl"))
    if n >= a.games:
        (out / "flr_done.json").write_text(json.dumps({"games": n, "wall_s": round(wall, 1)}))
    print("FLR_DONE", out, n, "games", round(wall, 1), "s", flush=True)


if __name__ == "__main__":
    main()
