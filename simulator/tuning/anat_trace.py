"""anat (2026-12-09): flt_run.py games (learner seat 0 vs batched FirstLight seat 1) with a state trace and optional
inference-side knobs for the learner.  NEW file; flt_run / flt_harness / bs_policy are imported, never edited.

  python anat_trace.py --knob SPEC [--trace] -- <flt_run.py args>     (seeds must lie in 280000-289999)

Trace (--trace): crforge's VectorBattle is wrapped (composition) so that after every step, for every env holding a game:
  ticks  : seed, tick, 6 tower HP (seat-0 view: own L, own R, own K, enemy L, enemy R, enemy K), elixir seat 0, elixir seat 1
  ents   : every 5 ticks, seat-0 view entity table: seed, tick, id, kind, side, x, y, hp, max_hp
-> OUT/<name>__fl/trace.npz (+ trace_meta.json with the vocabulary and column names).
Knob SPEC (comma list, learner seat only):
  none
  force=E[@T0-T1]  a look (in the window) with (floored) elixir >= E plays regardless of the timing threshold (tau -> -1)
  pen:CARD=D[@T0-T1]  subtract D from CARD's hand-slot logit while T0 <= look time < T1 (default always)
  hogsup=D:Musketeer+IceGolemite:15-25   Hog logit -D unless an own troop of those crforge names is at cell y 15..25
  place:CARD=x;y|x;y   move CARD's chosen cell to the listed cell nearest to it (only if that cell is legal)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flt_run                  # noqa: E402  (paths, crforge site dir)
import flt_harness              # noqa: E402
import crforge_env              # noqa: E402
from bs_policy import BSBatchPolicy   # noqa: E402

_VB = crforge_env.VectorBattle

TRACE = {"on": False, "out": None}
KN = {"force": None, "pen": {}, "place": {}, "hogsup": None}
VOC = []
STATS = {"hog_blocked_looks": 0, "moved": 0}


class TraceVB:
    def __init__(self, *a, **k):
        self._v = _VB(*a, **k)
        try:
            VOC[:] = [str(x) for x in self._v.vocabulary]
        except Exception:
            pass
        s = self._v.schema
        hx = lambda q: int(np.ravel(s.header[q])[0])
        self._ix = [hx(q) for q in ("tick",) + flt_harness.CELL_KEYS + ("elixir", "entity_count")]
        self._seed = [None] * a[0]
        self._ticks, self._ents = [], []

    def __getattr__(self, k):
        return getattr(self._v, k)

    def reset(self, seeds, *a, **k):
        r = self._v.reset(seeds, *a, **k)
        seen = set()
        for i, sd in enumerate(seeds):
            self._seed[i] = None if sd in seen else int(sd)
            seen.add(sd)
        return r

    def reset_env(self, i, seed, *a, **k):
        r = self._v.reset_env(i, seed, *a, **k)
        self._seed[i] = int(seed) if seed else None
        return r

    def step(self, *a, **k):
        r = self._v.step(*a, **k)
        if TRACE["on"]:
            obs = self._v.observations
            s = self._v.schema
            ix = self._ix
            for i, sd in enumerate(self._seed):
                if sd is None:
                    continue
                o0, o1 = obs[i, 0], obs[i, 1]
                tk = int(o0[ix[0]])
                self._ticks.append([sd, tk] + [int(o0[j]) for j in ix[1:7]] + [int(o0[ix[7]]), int(o1[ix[7]])])
                if tk % 5 == 0 or self._v.dones[i]:
                    n = int(o0[ix[8]])
                    if n:
                        c = s.columns(o0)
                        for j in range(n):
                            self._ents.append((sd, tk, int(c["id"][j]), int(c["kind"][j]), int(c["row"][j]), int(c["side"][j]), int(c["x"][j]),
                                               int(c["y"][j]), int(c["hp"][j]), int(c["max_hp"][j])))
        return r

    def close(self):
        if TRACE["on"] and TRACE["out"] is not None:
            out = Path(TRACE["out"]); out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / "trace.npz", ticks=np.array(self._ticks, np.int64),
                                ents=np.array(self._ents, np.int64).reshape(-1, 10))
            try:
                voc = [str(x) for x in self._v.vocabulary]
            except Exception as e:
                voc = ["ERR " + str(e)]
            json.dump({"vocabulary": voc, "ticks_cols": ["seed", "tick"] + list(flt_harness.CELL_KEYS) + ["elixir0", "elixir1"],
                       "ents_cols": ["seed", "tick", "id", "kind", "row", "side", "x", "y", "hp", "max_hp"]},
                      open(out / "trace_meta.json", "w"))
        return self._v.close()


_orig_dec = BSBatchPolicy.decide_batch


def _dec(self, reqs):
    if KN["force"] is not None:
        for r in reqs:
            if r["elixir"] is not None and float(r["elixir"]) >= KN["force"][0] and KN["force"][1] <= r["t_look"] < KN["force"][2]:
                r["tau"] = -1.0
    rowpen = [dict() for _ in reqs]
    for i, r in enumerate(reqs):
        for c, (d_, lo_, hi_) in KN["pen"].items():
            if lo_ <= float(r["t_look"]) < hi_:
                rowpen[i][c] = d_
        if KN["hogsup"] is not None and "hog-rider" in r["hand"]:
            E = r["board_raw"][0]
            ok = False
            if E is not None and VOC:
                for j in range(len(E["id"])):
                    if int(E["side"][j]) != 0 or int(E["kind"][j]) != 1:
                        continue
                    nm = VOC[int(E["row"][j])] if 0 <= int(E["row"][j]) < len(VOC) else ""
                    cy = 32 - float(E["y"][j]) / 1000.0
                    if nm in KN["hogsup"][1] and KN["hogsup"][2] <= cy <= KN["hogsup"][3]:
                        ok = True
                        break
            if not ok:
                rowpen[i]["hog-rider"] = rowpen[i].get("hog-rider", 0.0) + KN["hogsup"][0]
                STATS["hog_blocked_looks"] += 1
    if any(rowpen):
        cm = self.pol.card_model
        if not hasattr(cm, "_anat_orig"):
            object.__setattr__(cm, "_anat_orig", cm.all_placements)
        hands = [r["hand"] for r in reqs]

        def ap(b, _o=cm._anat_orig, hands=hands, rowpen=rowpen):
            lg, lp = _o(b)
            lg = lg.clone()
            for i, h in enumerate(hands):
                for q, c in enumerate(h):
                    if c in rowpen[i]:
                        lg[i, q] -= rowpen[i][c]
            return lg, lp
        object.__setattr__(cm, "all_placements", ap)
    elif hasattr(self.pol.card_model, "_anat_orig"):
        object.__setattr__(self.pol.card_model, "all_placements", self.pol.card_model._anat_orig)
    out = _orig_dec(self, reqs)
    if KN["place"]:
        for o, r in zip(out, reqs):
            if not o.get("play") or o.get("card") not in KN["place"]:
                continue
            x, y = int(o["x"]), int(o["y"])
            lg = r.get("legal")
            m = lg(o["card"]) if lg is not None else None
            best = None
            for (cx, cy) in KN["place"][o["card"]]:
                if m is not None and not m[cy, cx]:
                    continue
                d = (cx - x) ** 2 + (cy - y) ** 2
                if best is None or d < best[0]:
                    best = (d, cx, cy)
            if best is not None:
                o["x"], o["y"] = best[1], best[2]
                STATS["moved"] += 1
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--knob", default="none")
    p.add_argument("--trace", action="store_true")
    a, rest = p.parse_known_args()
    rest = [x for x in rest if x != "--"]
    for part in a.knob.split(","):
        if part in ("", "none"):
            continue
        if part.startswith("force="):
            v_ = part[6:]
            lo_, hi_ = 0.0, 1e9
            if "@" in v_:
                v_, w_ = v_.split("@")
                lo_, hi_ = (float(q) for q in w_.split("-"))
            KN["force"] = (float(v_), lo_, hi_)
        elif part.startswith("pen:"):
            c, d = part[4:].split("=")
            lo_, hi_ = 0.0, 1e9
            if "@" in d:
                d, w_ = d.split("@")
                lo_, hi_ = (float(v) for v in w_.split("-"))
            KN["pen"][c] = (float(d), lo_, hi_)
        elif part.startswith("place:"):
            c, cells = part[6:].split("=")
            KN["place"][c] = [tuple(int(v) for v in q.split(";")) for q in cells.split("|")]
        elif part.startswith("hogsup="):
            # hogsup=D:Name1+Name2:ylo-yhi  -> hog logit -D unless an own troop of those names is at cell y in [ylo, yhi]
            d_, nms, yr = part[7:].split(":")
            lo_, hi_ = (float(v) for v in yr.split("-"))
            KN["hogsup"] = (float(d_), set(nms.split("+")), lo_, hi_)
        else:
            raise SystemExit("unknown knob " + part)
    g = lambda k: rest[rest.index(k) + 1]
    s0, n = int(g("--seed0")), int(g("--games"))
    assert 280000 <= s0 and s0 + n - 1 <= 289999, "anat seeds must lie in 280000-289999"
    assert 280000 <= int(g("--seed_lo")) and int(g("--seed_hi")) <= 289999
    TRACE["on"] = a.trace
    TRACE["out"] = str(Path(g("--outdir")) / (g("--name") + "__fl"))
    assert "/anat" in TRACE["out"], "outputs only under out/anat"
    crforge_env.VectorBattle = TraceVB
    BSBatchPolicy.decide_batch = _dec
    print("ANAT knob", KN, "trace", a.trace, flush=True)
    sys.argv = [str(HERE / "flt_run.py")] + rest
    flt_run.main()
    print("ANAT_TRACE_DONE", STATS, flush=True)


if __name__ == "__main__":
    main()
