"""vn (2026-12-10): traced games for the value net (NEW file; harnesses / policies only imported).

  python vn_gen.py --name N --kind fl|mirror --card CK [--card1 CK1] --games G --seed0 S --outdir DIR [--every 2]

Plain greedy policies (BSBatchPolicy, original timing, tau 0.055), no search.
  fl:     CK seat 0 (Hog 2.6) vs FirstLight General (flt_run --mode greedy setup, adapter v1); seat 0 traced.
  mirror: CK seat 0 vs CK1 seat 1, same deck both sides, deck of game g = (seed0 + g) % 10 (bsd decks 0-9); both
          seats traced (bs_harness.run as bsd_run --opp vs).
Every --every-th look of a traced seat is one row: the policy's model input at that look (bs_policy.SAVE_KEYS, exactly
what PB.tensorize built for the decision), towers (seat frame: own L/R/K, enemy L/R/K hp + 4 max hp), t, seed, seat,
deck.  The game outcome is joined later from games.jsonl.  Seeds 295000-295999 only.
Writes DIR/N/: games.jsonl, rows.npz, vn_done.json LAST."""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flt_run as FR            # noqa: E402
import numpy as np              # noqa: E402
import torch                    # noqa: E402
import simcore as sc            # noqa: E402
import bs_harness as BH         # noqa: E402
import policy_batch as PB       # noqa: E402
from bs_policy import BSBatchPolicy, SeatRouter, SAVE_KEYS  # noqa: E402

LAST = {}
_TZ = PB.tensorize


def _tensorize(samples, vocab):
    A = _TZ(samples, vocab)
    LAST["A"] = A
    return A


PB.tensorize = _tensorize


class TracePolicy(BSBatchPolicy):
    def __init__(self, card, device, every, seed0, decks, rows):
        super().__init__(card, FR.TIMING, device, mode="greedy")
        self.every, self.seed0, self.decks, self.R = every, seed0, decks, rows
        self.cnt = defaultdict(int)

    def decide_batch(self, reqs):
        out = super().decide_batch(reqs)
        A = LAST["A"]
        for i, r in enumerate(reqs):
            key = (int(r["g"]), int(r["seat"]))
            self.cnt[key] += 1
            if self.cnt[key] % self.every:
                continue
            for k in SAVE_KEYS:
                self.R[k].append(np.array(A[k][i]))
            self.R["towers"].append(np.array(r["towers"], np.float32))
            self.R["t"].append(float(r["t_look"]))
            self.R["seed"].append(self.seed0 + key[0])
            self.R["seat"].append(key[1])
            self.R["deck"].append(self.decks[key[0]])
        return out


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--name", required=True)
    p.add_argument("--kind", required=True, choices=["fl", "mirror"])
    p.add_argument("--card", required=True)
    p.add_argument("--card1", default="")
    p.add_argument("--games", type=int, required=True)
    p.add_argument("--seed0", type=int, required=True)
    p.add_argument("--every", type=int, default=2)
    p.add_argument("--tau", type=float, default=0.055)
    p.add_argument("--device", default="cuda")
    p.add_argument("--outdir", required=True)
    a = p.parse_args()
    n = a.games
    assert 295000 <= a.seed0 and a.seed0 + n - 1 <= 295999, "vn traced games use seeds 295000-295999"
    torch.set_num_threads(1)
    out = Path(a.outdir) / a.name
    if (out / "vn_done.json").is_file():
        print("skip (done):", out)
        return
    out.mkdir(parents=True, exist_ok=True)
    D = FR.DECKS
    decks = [(a.seed0 + g) % 10 for g in range(n)] if a.kind == "mirror" else [0] * n
    rows = defaultdict(list)
    pol = TracePolicy(FR.resolve(a.card), a.device, a.every, a.seed0, decks, rows)
    live = sc.LiveParams(lock_mean=1.0, opp_info="perfect")
    t0 = time.time()
    if a.kind == "mirror":
        other = TracePolicy(FR.resolve(a.card1 or a.card), a.device, a.every, a.seed0, decks, rows)
        arm = {"name": a.name, "tau": a.tau, "shield": False, "shield_opts": None, "live": live, "legal": "mask",
               "trainer": "v3", "log_ticks": False, "strict": False, "shield_variant": "none"}
        cfg1 = {"tau": a.tau, "shield": False, "live": live, "legal": "mask", "strict": False}
        dl = [D[k]["cf"] for k in decks]
        fl_ = [D[k]["flags"] for k in decks]
        BH.run(arm, n, a.seed0, out, opp="model", opp_cfg=cfg1, decks1=dl, slots1=fl_, policy=SeatRouter({0: pol, 1: other}, None),
               n_envs=n, threads=1, device=a.device, levels="11", deck0=dl, slots0=fl_)
    else:
        arm = {"name": a.name, "tau": a.tau, "shield": False, "shield_opts": None, "live": live, "legal": "mask",
               "log_ticks": False, "strict": False}
        fl = FR.flt_fl.FLBatch(FR.FL_ALIAS["general"], device=a.device, fixes=set(FR.V1_FIX.split(",")),
                               adapter="fl_seat2:FLSeat2", roundtrip=False, sample=False)
        FR.flt_harness.run(arm, n, a.seed0, out, fl, pol, n_envs=n, threads=1, deck0=D[0]["cf"], slots0=D[0]["flags"],
                           fl_deck=D[0]["cf"], fl_flags=D[0]["flags"])
    R = {k: np.stack(v) for k, v in rows.items() if k in SAVE_KEYS or k == "towers"}
    for k in ("t", "seed", "seat", "deck"):
        R[k] = np.array(rows[k], dtype=np.float32 if k == "t" else np.int64)
    R = {k: (v.astype(np.int16) if v.dtype == np.int64 and k not in ("seed",) else (v.astype(np.float16) if k == "h_agef" else v))
         for k, v in R.items()}
    tmp = str(out / "rows.tmp.npz")
    np.savez(tmp, **R)
    Path(tmp).rename(out / "rows.npz")
    done = {"args": vars(a), "rows": int(len(R["t"])), "wall_s": round(time.time() - t0, 1),
            "cuda_max_reserved_mib": round(torch.cuda.max_memory_reserved() / 2 ** 20) if torch.cuda.is_available() else 0}
    (out / "vn_done.json").write_text(json.dumps(done))
    print("VN_GEN_DONE", out, json.dumps(done), flush=True)


if __name__ == "__main__":
    main()
