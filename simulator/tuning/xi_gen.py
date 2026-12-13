"""xi (2026-12-09): expert-iteration generation (NEW file; rs_search.py and the harnesses are only imported).

  python xi_gen.py --name N --kind mirror|fl --card CK --games G --seed0 S --seed_lo LO --seed_hi HI
                   [--decks "0:18,1:6,..."] [--K 6 --H 10 --tau 0.055 --slots 256] --outdir DIR

Games with privileged rollout search (rs_search.Searcher, mode priv, K candidates + WAIT, horizon H, value weights
0.2 / 0.2, one rollout per option) at every would-be play (p_play >= tau) of the searching seats:
  mirror: CK greedy in BOTH seats, same deck on both sides (deck per game from --decks "id:count,..." in that order),
          both seats searched (bs_harness.run, lock 1.0, opp_info perfect, crforge mask, level 11, abilities off);
  fl:     CK seat 0 (Hog 2.6, searched) vs FirstLight General seat 1 (Hog 2.6, flt_harness.run as flt_run.py, adapter v1).
The searched choice is played (so the games follow the search policy).  Every searched decision is one row of
OUT/labels.npz: the policy's model input at that decision (bs_policy.SAVE_KEYS, as bs_decisions.npz) + label (hand slot
of the searched card, -1 = WAIT) + x / y (searched cell, -1 for WAIT) + seed, seat, deck, group (0 mirror, 1 fl), t,
pol_label / pol_x / pol_y (the policy's own play), best (option index; n_cands = WAIT), gain (value best - value policy).
Writes OUT/<name>/: games.jsonl, meta.json, labels.npz, searches.jsonl, xi_done.json LAST.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flt_run as FR            # noqa: E402  (FL paths, DECKS, resolve, TIMING, flt_fl, flt_harness)
import numpy as np              # noqa: E402
import torch                    # noqa: E402
import simcore as sc            # noqa: E402
import bs_harness as BH         # noqa: E402
import policy_batch as PB       # noqa: E402
import rs_search as RS          # noqa: E402
from bs_policy import SAVE_KEYS  # noqa: E402

LAST = {}
_TZ = PB.tensorize


def _tensorize(samples, vocab):          # keep the last model input batch (RSPolicy calls PB.tensorize)
    A = _TZ(samples, vocab)
    LAST["A"] = A
    return A


PB.tensorize = _tensorize

NUNITS = {"skeletons": 3, "skeleton-army": 15, "goblins": 4, "goblin-gang": 6, "spear-goblins": 3, "minions": 3,
          "minion-horde": 6, "barbarians": 5, "archers": 2, "bats": 5, "guards": 3, "royal-recruits": 6, "royal-hogs": 4,
          "three-musketeers": 3, "wall-breakers": 2, "elite-barbarians": 2, "rascals": 3, "skeleton-dragons": 2,
          "fire-spirit": 3}


def unit_value(nm):
    """Elixir value of one live unit of crforge row nm (card cost / units the card makes; 0 for towers / non-units)."""
    base = sc._strip_form(nm)
    card = sc.CARD_CF2K.get(nm) or sc.CARD_CF2K.get(base)
    if card is None:
        try:
            cls = sc.unit_class(nm)
        except Exception:
            return 0.0
        if cls is None:
            return 0.0
        rev = {u: c for c, u in sc.cn.CARD_UNIT.items()}
        card = rev.get(cls, cls)
        if card not in PB.cost_of.__globals__["COST"]:
            return 0.5
    if nm in sc.TOWER_ROWS:
        return 0.0
    return PB.cost_of(card) / NUNITS.get(card, 1)


class XIPolicy(RS.RSPolicy):
    def _decide(self, reqs):
        out = super()._decide(reqs)
        A = LAST["A"]
        for i, r in enumerate(reqs):
            if r.get("want_cands") and out[i].get("cands"):
                out[i]["_A"] = {k: np.array(A[k][i]) for k in SAVE_KEYS}
        return out


class XISearcher(RS.Searcher):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.uv = np.array([unit_value(nm) for nm in self.voc])


class XIRouter:
    def __init__(self, pol, seats, searcher, K, seed0, deck_of, group):
        self.p, self.seats, self.searcher, self.K = pol, set(seats), searcher, K
        self.seed0, self.deck_of, self.group = seed0, deck_of, group
        self.dev = pol.dev
        self.lrows = {k: [] for k in SAVE_KEYS}
        self.meta = []
        self.changed = {"searched": 0, "kept": 0, "other_play": 0, "wait": 0}
        self.t_print = time.time()

    @property
    def pol(self):
        return self.p.pol

    @property
    def forward_calls(self):
        return self.p.forward_calls

    @property
    def rows(self):
        return self.p.rows

    def decide_batch(self, reqs):
        for r in reqs:
            if int(r.get("seat", 0)) in self.seats:
                r["want_cands"] = self.K
        out = self.p.decide_batch(reqs)
        items = []
        for i, r in enumerate(reqs):
            d = out[i]
            if int(r.get("seat", 0)) in self.seats and d["play"] and d.get("cands"):
                items.append({"env": int(r["g"]), "g": int(r["g"]), "seat": int(r["seat"]), "hist": r["hist"],
                              "cands": d["cands"], "t": float(r["t_look"]), "ri": i})
        if not items:
            return out
        for it, (best, m) in zip(items, self.searcher.search(RS.VREF[-1], items)):
            r, d = reqs[it["ri"]], out[it["ri"]]
            hand, cands = r["hand"], it["cands"]
            self.changed["searched"] += 1
            if best == len(cands):
                self.changed["wait"] += 1
                lab, x, y = -1, -1, -1
                d["play"] = False
                d["reason"] = "search_wait"
            else:
                self.changed["kept" if best == 0 else "other_play"] += 1
                card, x, y = cands[best]
                lab = hand.index(card)
                d.update({"card": card, "x": int(x), "y": int(y), "slot_index": lab})
            A = d.pop("_A")
            for k in SAVE_KEYS:
                self.lrows[k].append(A[k])
            g = it["g"]
            self.meta.append((lab, x, y, self.seed0 + g, it["seat"], self.deck_of[g], self.group, it["t"],
                              hand.index(cands[0][0]), cands[0][1], cands[0][2], best, len(cands), m[best] - m[0]))
        if time.time() - self.t_print > 60:
            self.t_print = time.time()
            st = self.searcher.stats
            print("[xi] t_game %.1f | searches %d, %.3f s each | rows %d | %s" % (
                items[0]["t"], st["searches"], st["wall"] / max(1, st["searches"]), len(self.meta), self.changed), flush=True)
        return out

    def save(self, path):
        M = np.array(self.meta, dtype=np.float64).reshape(-1, 14)
        D = {k: np.stack(v) for k, v in self.lrows.items() if v}
        D = {k: (v.astype(np.int16) if v.dtype == np.int64 else (v.astype(np.float16) if k == "h_agef" else v))
             for k, v in D.items()}
        cols = ("label", "x", "y", "seed", "seat", "deck", "group", "t", "pol_label", "pol_x", "pol_y", "best", "n_cands", "gain")
        for j, c in enumerate(cols):
            D[c] = M[:, j].astype(np.float32 if c in ("t", "gain") else np.int64)
        tmp = str(path) + ".tmp.npz"
        np.savez(tmp, **D)
        os.replace(tmp, path)
        return len(M)


def parse_decks(spec, n):
    out = []
    for part in spec.split(","):
        k, c = part.split(":")
        out += [int(k)] * int(c)
    assert len(out) == n, "deck spec gives %d games, --games is %d" % (len(out), n)
    return out


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--name", required=True)
    p.add_argument("--kind", required=True, choices=["mirror", "fl"])
    p.add_argument("--card", required=True)
    p.add_argument("--games", type=int, required=True)
    p.add_argument("--seed0", type=int, required=True)
    p.add_argument("--seed_lo", type=int, required=True)
    p.add_argument("--seed_hi", type=int, required=True)
    p.add_argument("--decks", default="0:1")
    p.add_argument("--K", type=int, default=6)
    p.add_argument("--H", type=float, default=10.0)
    p.add_argument("--tau", type=float, default=0.055)
    p.add_argument("--slots", type=int, default=256)
    p.add_argument("--device", default="cuda")
    p.add_argument("--outdir", required=True)
    a = p.parse_args()
    n = a.games
    assert a.seed_lo <= a.seed0 and a.seed0 + n - 1 <= a.seed_hi, "seeds outside the allowed range"
    assert (140000 <= a.seed_lo and a.seed_hi <= 199999) or (290000 <= a.seed_lo and a.seed_hi <= 299999), "xi seed ranges only"
    torch.set_num_threads(1)
    out = Path(a.outdir) / a.name
    if (out / "xi_done.json").is_file():
        print("skip (done):", out)
        return
    out.mkdir(parents=True, exist_ok=True)
    decks = parse_decks(a.decks, n) if a.kind == "mirror" else [0] * n
    D = FR.DECKS
    pol = XIPolicy(FR.resolve(a.card), FR.TIMING, a.device, mode="greedy")
    live = sc.LiveParams(lock_mean=1.0, opp_info="perfect")
    arm = {"name": a.name, "tau": a.tau, "shield": False, "shield_opts": None, "live": live, "legal": "mask",
           "trainer": "v3", "log_ticks": False, "strict": False, "shield_variant": "none"}
    searcher = XISearcher(pol, 2 if a.kind == "mirror" else 1, a.slots, threads=1, K=a.K, H=a.H, reps=1, mode="priv",
                          we=0.2, wb=0.2, sub_delay=live.submit_delay, lock=live.lock_mean, tau=a.tau, seed=a.seed0)
    router = XIRouter(pol, (0, 1) if a.kind == "mirror" else (0,), searcher, a.K, a.seed0, decks, 0 if a.kind == "mirror" else 1)
    RS.patch_capture()
    t0 = time.time()
    if a.kind == "mirror":
        cfg1 = {"tau": a.tau, "shield": False, "live": live, "legal": "mask", "strict": False}
        dl = [D[k]["cf"] for k in decks]
        fl_ = [D[k]["flags"] for k in decks]
        BH.run(arm, n, a.seed0, out, opp="model", opp_cfg=cfg1, decks1=dl, slots1=fl_, policy=router, n_envs=n,
               threads=1, device=a.device, levels="11", deck0=dl, slots0=fl_)
    else:
        fl = FR.flt_fl.FLBatch(FR.FL_ALIAS["general"], device=a.device, fixes=set(FR.V1_FIX.split(",")),
                               adapter="fl_seat2:FLSeat2", roundtrip=False, sample=False)
        FR.flt_harness.run(arm, n, a.seed0, out, fl, router, n_envs=n, threads=1, deck0=D[0]["cf"], slots0=D[0]["flags"],
                           fl_deck=D[0]["cf"], fl_flags=D[0]["flags"])
    assert RS.VREF and RS.VREF[-1].count == n, "main vector not captured"
    nrows = router.save(out / "labels.npz")
    with open(out / "searches.jsonl", "w") as f:
        for r in searcher.log:
            f.write(json.dumps(r) + "\n")
    st = searcher.stats
    mem = round(torch.cuda.max_memory_reserved() / 2 ** 20) if torch.cuda.is_available() else 0
    done = {"args": vars(a), "rows": nrows, "wall_s": round(time.time() - t0, 1), "router": router.changed,
            "search": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in st.items()},
            "s_per_search": round(st["wall"] / max(1, st["searches"]), 4), "decks": {str(k): decks.count(k) for k in sorted(set(decks))},
            "cuda_max_reserved_mib": mem}
    (out / "xi_done.json").write_text(json.dumps(done))
    print("XI_GEN_DONE", out, json.dumps(done), flush=True)


if __name__ == "__main__":
    main()
