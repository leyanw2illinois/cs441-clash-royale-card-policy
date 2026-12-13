"""rs3 (2026-12-10): xi_r1 (+ rollout search) vs FirstLight General; "best response to a known opponent" (NEW file).

  python rs3_run.py --name N --mode off|fair --roll fl|fli_ge --H 10 --games G --seed0 S [--check C] [--outdir out/rs3]

seat 0 = xi_r1 (RSPolicy, original timing, tau 0.055), seat 1 = FirstLight General (flt_fl.FLBatch, adapter v1, the
evaluation network).  mode off = plain.  roll fl = rs3_search.FLRollSearcher: rollout opponent = copies of the real FL
game state stepped by the same network; roll fli_ge = rs_search.Searcher with fli_ge as rollout opponent (rs2 F-arm).
K6, fair fork, leaf = rs_search value.  --check C: determinism check on up to C forked states (priv fork).
Hog tracking (HogRouter): every look of seat 0 scans the main game's own hog-rider entities; a hog "reached a tower" if
the enemy towers' HP at the first look after it disappeared is below their HP when it was first seen (proxy).
Seeds 294200-294219 (smoke), 296000-296063 (arms), 297000-297599 (distillation generation).
Writes DIR/N/games.jsonl, hogs.jsonl, searches.jsonl, rs3_done.json LAST."""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flt_run as FR            # noqa: E402
import numpy as np              # noqa: E402
import torch                    # noqa: E402
import simcore as sc            # noqa: E402
import rs_search as RS          # noqa: E402
import rs3_search as R3         # noqa: E402
from rs2_run import RollPol     # noqa: E402


class RegFL(FR.flt_fl.FLBatch):
    """FLBatch that registers its games by seed, records each real FL play decision (tick, crforge action, info) and,
    while a determinism check is pending, saves pre-step copies at 10-tick boundaries."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.reg, self.pre, self.searcher = {}, {}, None

    def game(self, schema, vocab, seat, deck, opp_deck, flags, episode_id, seed):
        G = super().game(schema, vocab, seat, deck, opp_deck, flags, episode_id, seed)
        G.seed_, G.last_act = int(seed), None
        orig = G.seat.to_crforge

        def tc(r, of, mf, G=G, orig=orig):
            out = orig(r, of, mf)
            G.last_act = (int(G.last_ob.tick) if G.last_ob is not None else -1, out[0], out[1])
            return out
        G.seat.to_crforge = tc
        self.reg[int(seed)] = G
        return G

    def step(self, items):
        S = self.searcher
        if S is not None and getattr(S, "check_left", 0) > 0:
            for (G, of, mf, tick) in items:
                if tick % 10 == 0 and tick >= 200 and G.started:
                    self.pre[G.seed_] = [int(tick), R3.clone_fl(G, self), np.array(of).copy()]
        out = super().step(items)
        for (G, of, mf, tick), r in zip(items, out):
            p = self.pre.get(getattr(G, "seed_", -1))
            if p is not None and len(p) == 3 and p[0] == tick:
                p.append(r)
        return out


class HogRouter(RS.SearchRouter):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.hogs = {}
        self.ishog = None

    def _scan(self, reqs):
        V = RS.VREF[-1] if RS.VREF else None
        if V is None:
            return
        s = V.schema
        if self.ishog is None:
            voc = list(V.vocabulary)
            ih = []
            for nm in voc:
                try:
                    ih.append(sc.unit_class(nm) == "hog-rider")
                except Exception:
                    ih.append(False)
            self.ishog = np.array(ih)
            hx = lambda q: int(np.ravel(s.header[q])[0])
            self.HE = [hx(q) for q in ("enemy_left_hp", "enemy_right_hp", "enemy_king_hp")]
            self.HC, self.HT = hx("entity_count"), hx("tick")
        for r in reqs:
            if int(r.get("seat", 0)) != 0:
                continue
            g = int(r["g"])
            o = V.observations[g, 0]
            t = float(o[self.HT]) / 20.0
            ehp = float(sum(max(0.0, float(o[q])) for q in self.HE))
            D = self.hogs.setdefault(g, {})
            n = int(o[self.HC])
            seen = set()
            if n:
                c = s.columns(o)
                ids, side, row = np.asarray(c["id"][:n]), np.asarray(c["side"][:n]), np.asarray(c["row"][:n])
                m = (side == 0) & self.ishog[np.clip(row, 0, len(self.ishog) - 1)]
                for u in ids[m]:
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

    def decide_batch(self, reqs):
        try:
            self._scan(reqs)
        except Exception as e:                  # tracking must never break a game
            self.scan_err = str(e)[:200]
        return super().decide_batch(reqs)


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--name", required=True)
    p.add_argument("--mode", required=True, choices=["off", "fair", "priv"])
    p.add_argument("--roll", default="fl", choices=["fl", "fli_ge"])
    p.add_argument("--card", default="xi_r1")
    p.add_argument("--games", type=int, required=True)
    p.add_argument("--seed0", type=int, required=True)
    p.add_argument("--K", type=int, default=6)
    p.add_argument("--H", type=float, default=10.0)
    p.add_argument("--tau", type=float, default=0.055)
    p.add_argument("--check", type=int, default=0)
    p.add_argument("--slots", type=int, default=256)
    p.add_argument("--device", default="cuda")
    p.add_argument("--outdir", default=str(HERE / "out" / "rs3"))
    a = p.parse_args()
    lo, hi = a.seed0, a.seed0 + a.games - 1
    assert (294200 <= lo and hi <= 294219) or (296000 <= lo and hi <= 296063) or (297000 <= lo and hi <= 297599), \
        "rs3 seeds: 294200-294219, 296000-296063, 297000-297599"
    torch.set_num_threads(1)
    out = Path(a.outdir) / a.name
    if (out / "rs3_done.json").is_file():
        print("skip (done):", out)
        return
    out.mkdir(parents=True, exist_ok=True)
    n = a.games
    D0 = FR.DECKS[0]
    pol = RS.RSPolicy(FR.resolve(a.card), FR.TIMING, a.device, mode="greedy")
    live = sc.LiveParams(lock_mean=1.0, opp_info="perfect")
    arm = {"name": a.name, "tau": a.tau, "shield": False, "shield_opts": None, "live": live, "legal": "mask",
           "log_ticks": False, "strict": False}
    fl = RegFL(FR.FL_ALIAS["general"], device=a.device, fixes=set(FR.V1_FIX.split(",")), adapter="fl_seat2:FLSeat2",
               roundtrip=False, sample=False)
    kw = dict(threads=1, K=a.K, H=a.H, reps=1, mode=a.mode, we=0.2, wb=0.2, sub_delay=live.submit_delay,
              lock=live.lock_mean, tau=a.tau, seed=a.seed0 * 10)
    searcher, flroll = None, None
    if a.mode != "off":
        if a.roll == "fl":
            flroll = copy.copy(fl)
            flroll.t = {k: 0.0 for k in fl.t}
            flroll.n = {"act": 0, "calls": 0}
            searcher = R3.FLRollSearcher(pol, a.slots, flroll, fl.reg, a.seed0, pre=fl.pre, check=a.check, **kw)
            fl.searcher = searcher
        else:
            rp = RollPol(pol, RS.RSPolicy(FR.resolve("fli_ge"), FR.TIMING, a.device, mode="greedy"), 0)
            searcher = RS.Searcher(rp, 1, a.slots, **kw)
    router = HogRouter({0: pol, 1: pol}, 0, searcher, frac=1.0, K=a.K, seed=a.seed0)
    RS.patch_capture()
    t0 = time.time()
    FR.flt_harness.run(arm, n, a.seed0, out, fl, router, n_envs=n, threads=1, deck0=D0["cf"], slots0=D0["flags"],
                       fl_deck=D0["cf"], fl_flags=D0["flags"])
    assert RS.VREF and RS.VREF[-1].count == n, "main vector not captured"
    wall = time.time() - t0
    with open(out / "hogs.jsonl", "w") as f:
        for g, Dh in sorted(router.hogs.items()):
            hs = [[round(h["t0"], 2), round(h["t1"], 2), (h["ehp_end"] is not None and h["ehp_end"] < h["ehp0"] - 1)]
                  for h in Dh.values()]
            f.write(json.dumps({"seed": a.seed0 + g, "hogs": hs}) + "\n")
    done = {"args": vars(a), "wall_s": round(wall, 1), "s_per_game": round(wall / n, 1), "router": router.changed,
            "fl_main": fl.timing(), "scan_err": getattr(router, "scan_err", None)}
    if searcher is not None:
        with open(out / "searches.jsonl", "w") as f:
            for r in searcher.log:
                f.write(json.dumps(r) + "\n")
        done["search"] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in searcher.stats.items()}
        done["s_per_search"] = round(searcher.stats["wall"] / max(1, searcher.stats["searches"]), 4)
        if flroll is not None:
            done["fl_roll"] = flroll.timing()
            done["check"] = searcher.chk
            done["fl_err_msg"] = getattr(searcher, "fl_err_msg", None)
    done["cuda_max_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2 ** 20) if torch.cuda.is_available() else 0
    (out / "rs3_done.json").write_text(json.dumps(done))
    print("RS3_RUN_DONE", out, json.dumps(done)[:800], flush=True)


if __name__ == "__main__":
    main()
