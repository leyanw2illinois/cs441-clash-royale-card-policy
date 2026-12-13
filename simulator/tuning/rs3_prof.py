"""rs3 (2026-12-10): measurement only (NEW file).  Where do the rollout searcher's clone and FL-step costs go?

  python rs3_prof.py [--t0 1800] [--neq 40] [--seed 294219]   -> out/rs3/prof/prof.json, prof.txt

One plain game (xi_r1 vs FirstLight General, mode off, rs3_run harness).  At the first FL call with tick >= t0:
 1. per-attribute deepcopy cost of the FLGame (tensorizer / seat / game attributes) and cache sizes;
 2. cost of rs3_search.clone_fl (current) and of rs3_fast.clone_fast variants;
 3. equivalence: clones made with clone_fl (A), clone_fast share-only (B) and clone_fast share + empty caches (C) are
    stepped beside the real game with the same observations for the next --neq FL calls (each alone); the FL outputs and
    LSTM states of A, B, C must equal the real game's;
 4. FL step cost for batches of 1 / 8 / 32 / 64 fresh clones on the same observation (per act: obs, tensorize, model,
    decode; per call).
Then the process exits (no rs3_done.json; the game is not a result)."""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch                    # noqa: E402
import rs3_run as RR            # noqa: E402
import rs3_search as R3         # noqa: E402
import rs3_fast as RF           # noqa: E402

BASE = RR.RegFL
FLB = RR.FR.flt_fl.FLBatch
OUT = HERE / "out" / "rs3" / "prof"


def same_out(a, b):
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def same_state(X, G):
    return bool(torch.equal(X.state.hidden, G.state.hidden) and torch.equal(X.state.cell, G.state.cell))


class ProfFL(BASE):
    T0, NEQ = 1800, 40

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.R, self.eq, self.left = {}, None, None

    def _attr_costs(self, G):
        memo0 = {id(G.B): self}
        for nm in RF.SHARE_TZ[:5]:
            v = G.tz.__dict__.get(nm)
            if v is not None:
                memo0[id(v)] = v
        for nm in RF.SHARE_SEAT:
            v = G.seat.__dict__.get(nm)
            if v is not None:
                memo0[id(v)] = v
        rows = []
        for where, obj in (("tz", G.tz), ("seat", G.seat), ("G", G)):
            for nm, v in obj.__dict__.items():
                if where == "G" and nm in ("tz", "seat", "B"):
                    continue
                if where == "seat" and nm == "to_crforge":
                    continue
                t = time.perf_counter()
                try:
                    copy.deepcopy(v, dict(memo0))
                    ms = (time.perf_counter() - t) * 1e3
                except Exception as e:      # noqa: BLE001
                    ms = -1.0
                n = len(v) if isinstance(v, (dict, list, tuple, set)) else None
                rows.append([where + "." + nm, round(ms, 3), n, type(v).__name__])
        rows.sort(key=lambda r: -r[1])
        return rows

    def _timeit(self, f, G, n=5):
        ts = []
        for _ in range(n):
            t = time.perf_counter()
            f(G)
            ts.append((time.perf_counter() - t) * 1e3)
        return round(sorted(ts)[len(ts) // 2], 2)

    def _batch(self, G, of, mf, tick):
        res = {}
        for nb in (1, 8, 32, 64):
            Xs = [RF.clone_fast(G, self) for _ in range(nb)]
            t0 = dict(self.t)
            n0 = dict(self.n)
            torch.cuda.synchronize()
            t = time.perf_counter()
            FLB.step(self, [(X, of, mf, tick) for X in Xs])
            torch.cuda.synchronize()
            wall = (time.perf_counter() - t) * 1e3
            acts = self.n["act"] - n0["act"]
            res[nb] = {"wall_ms": round(wall, 2), "acts": acts, "calls": self.n["calls"] - n0["calls"],
                       "per_act_ms": {k: round((self.t[k] - t0[k]) * 1e3 / max(1, acts), 3) for k in self.t}}
            del Xs
        return res

    def step(self, items):
        if self.eq is None and self.left is None:
            for (G, of, mf, tick) in items:
                if tick >= self.T0 and G.started and G.n_act > 0:
                    self._profile(G, of, mf, tick)
                    break
        out = super().step(items)
        if self.eq is not None:
            G, clones = self.eq
            for (G_, of, mf, tick), r in zip(items, out):
                if G_ is not G:
                    continue
                for nm, X in clones.items():
                    rx = FLB.step(self, [(X, of, mf, tick)])[0]
                    c = self.R["eq"][nm]
                    c["calls"] += 1
                    c["same_out"] += int(same_out(rx, r))
                    c["same_state"] += int(same_state(X, G))
                    c["acts_real"] += int(bool(r))
                self.left -= 1
            if self.left <= 0:
                self._finish()
        return out

    def _profile(self, G, of, mf, tick):
        R = self.R
        R["tick"] = int(tick)
        R["caches"] = {nm: len(v) for nm, v in G.tz.__dict__.items() if nm.endswith("_cache") and isinstance(v, dict)}
        R["attr_ms"] = self._attr_costs(G)[:25]
        R["clone_ms"] = {
            "clone_fl (current)": self._timeit(lambda g: R3.clone_fl(g, self), G),
            "clone_fast share only": self._timeit(lambda g: RF.clone_fast(g, self, share=True, empty_caches=False), G),
            "clone_fast empty caches only": self._timeit(lambda g: RF.clone_fast(g, self, share=False, empty_caches=True), G),
            "clone_fast share + empty caches": self._timeit(lambda g: RF.clone_fast(g, self), G),
        }
        R["batch"] = self._batch(G, of, mf, tick)
        clones = {"A clone_fl": R3.clone_fl(G, self),
                  "B clone_fast share only": RF.clone_fast(G, self, share=True, empty_caches=False),
                  "C clone_fast share + empty caches": RF.clone_fast(G, self)}
        R["eq"] = {nm: {"calls": 0, "same_out": 0, "same_state": 0, "acts_real": 0} for nm in clones}
        self.eq, self.left = (G, clones), self.NEQ

    def _finish(self):
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "prof.json").write_text(json.dumps(self.R, indent=1, default=str))
        L = ["rs3 profile at tick %d (game time %.1f s); tensorizer cache sizes %s" % (
            self.R["tick"], self.R["tick"] / 20.0, self.R["caches"]),
             "deepcopy cost per attribute (ms, top 12): " + "; ".join("%s %.1f (n=%s)" % (a, b, c) for a, b, c, _ in
                                                                     self.R["attr_ms"][:12]),
             "clone cost (median of 5, ms): " + "; ".join("%s %.2f" % kv for kv in self.R["clone_ms"].items()),
             "equivalence vs the real game over the next FL calls: " + "; ".join(
                 "%s out %d/%d state %d/%d (real acts %d)" % (k, v["same_out"], v["calls"], v["same_state"], v["calls"],
                                                             v["acts_real"]) for k, v in self.R["eq"].items()),
             "batched FL step on fresh clones (same observation):"]
        for nb, b in self.R["batch"].items():
            L.append("  batch %3d: wall %.1f ms (%.2f ms/act), calls %d, per act %s" % (
                nb, b["wall_ms"], b["wall_ms"] / max(1, b["acts"]), b["calls"], b["per_act_ms"]))
        (OUT / "prof.txt").write_text("\n".join(L) + "\n")
        print("RS3_PROF_DONE\n" + "\n".join(L), flush=True)
        sys.stdout.flush()
        os._exit(0)


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--t0", type=int, default=1800)
    p.add_argument("--neq", type=int, default=40)
    p.add_argument("--seed", type=int, default=294219)
    a = p.parse_args()
    assert 294200 <= a.seed <= 294219
    ProfFL.T0, ProfFL.NEQ = a.t0, a.neq
    RR.RegFL = ProfFL
    sys.argv = ["rs3_run.py", "--name", "P%d" % a.t0, "--mode", "off", "--games", "1", "--seed0", str(a.seed),
                "--outdir", str(OUT)]
    RR.main()
    print("game ended before the profile point", flush=True)


if __name__ == "__main__":
    main()
