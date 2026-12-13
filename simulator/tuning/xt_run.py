"""xt (2026-12-09): games for the timing test (NEW file; harnesses and policies are only imported).

  python xt_run.py --arm NAME --kind mirror|fl --card CK --timing orig|PATH [--tau 0.055] [--swap]
                   --games N --seed0 S --outdir DIR

Learner = CK greedy (BSBatchPolicy) with timing model PATH (orig = t_pre_bin_kin_init) and play threshold --tau
(forced on every learner request).
  mirror: deck of game g = g // (N / 10) (decks 0-9, N/10 seeds each), same deck both sides, opponent pre_v3 greedy with
          the ORIGINAL timing at tau 0.055 (bsd_run --opp vs setup: lock 1.0, opp_info perfect, crforge mask, level 11,
          abilities off); learner seat 0, or seat 1 with --swap.
  fl:     learner seat 0 Hog 2.6 vs FirstLight General (flt_run --mode greedy setup, adapter v1).
Seeds 390000-399999 only (block taken from the RESULTS.md ledger for xt).  Writes DIR/<arm>/<run>/: games.jsonl,
xt_stats.json (per game: learner looks, looks at/above tau, plays; p_play quantiles), xt_done.json LAST.
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flt_run as FR            # noqa: E402  (DECKS, resolve, TIMING, flt_fl, flt_harness, FL_ALIAS, V1_FIX)
import numpy as np              # noqa: E402
import torch                    # noqa: E402
import simcore as sc            # noqa: E402
import bs_harness as BH         # noqa: E402
from bs_policy import BSBatchPolicy, SeatRouter   # noqa: E402


class XTPolicy(BSBatchPolicy):
    def __init__(self, card, timing, device, tau):
        super().__init__(card, timing, device, mode="greedy")
        self.tau_fix = tau
        self.st = defaultdict(lambda: [0, 0, 0])
        self.ps = []

    def decide_batch(self, reqs):
        for r in reqs:
            r["tau"] = self.tau_fix
        out = super().decide_batch(reqs)
        for r, o in zip(reqs, out):
            s = self.st[int(r["g"])]
            s[0] += 1
            s[1] += int(o["p_play"] >= o["tau"])
            s[2] += int(bool(o["play"]))
            self.ps.append(o["p_play"])
        return out


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--arm", required=True)
    p.add_argument("--kind", required=True, choices=["mirror", "fl"])
    p.add_argument("--card", required=True)
    p.add_argument("--timing", default="orig")
    p.add_argument("--tau", type=float, default=0.055)
    p.add_argument("--swap", action="store_true")
    p.add_argument("--games", type=int, required=True)
    p.add_argument("--seed0", type=int, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--outdir", required=True)
    a = p.parse_args()
    n = a.games
    assert 390000 <= a.seed0 and a.seed0 + n - 1 <= 399999, "xt seeds are 390000-399999"
    torch.set_num_threads(1)
    run = ("m.s1" if a.swap else "m.s0") if a.kind == "mirror" else "fl"
    out = Path(a.outdir) / a.arm / run
    if (out / "xt_done.json").is_file():
        print("skip (done):", out)
        return
    out.mkdir(parents=True, exist_ok=True)
    timing = FR.TIMING if a.timing == "orig" else Path(a.timing)
    learner = XTPolicy(FR.resolve(a.card), timing, a.device, a.tau)
    live = sc.LiveParams(lock_mean=1.0, opp_info="perfect")
    D = FR.DECKS
    t0 = time.time()
    if a.kind == "mirror":
        assert n % 10 == 0
        decks = [g // (n // 10) for g in range(n)]
        arm = {"name": a.arm, "tau": 0.055, "shield": False, "shield_opts": None, "live": live, "legal": "mask",
               "trainer": "v3", "log_ticks": False, "strict": False, "shield_variant": "none"}
        other = BSBatchPolicy(FR.resolve("pre_v3"), FR.TIMING, a.device, mode="greedy")
        pol = SeatRouter({0: other, 1: learner} if a.swap else {0: learner, 1: other}, None)
        cfg1 = {"tau": 0.055, "shield": False, "live": live, "legal": "mask", "strict": False}
        dl = [D[k]["cf"] for k in decks]
        fl_ = [D[k]["flags"] for k in decks]
        BH.run(arm, n, a.seed0, out, opp="model", opp_cfg=cfg1, decks1=dl, slots1=fl_, policy=pol, n_envs=n,
               threads=1, device=a.device, levels="11", deck0=dl, slots0=fl_)
    else:
        decks = [0] * n
        arm = {"name": a.arm, "tau": a.tau, "shield": False, "shield_opts": None, "live": live, "legal": "mask",
               "log_ticks": False, "strict": False}
        fl = FR.flt_fl.FLBatch(FR.FL_ALIAS["general"], device=a.device, fixes=set(FR.V1_FIX.split(",")),
                               adapter="fl_seat2:FLSeat2", roundtrip=False, sample=False)
        FR.flt_harness.run(arm, n, a.seed0, out, fl, learner, n_envs=n, threads=1, deck0=D[0]["cf"], slots0=D[0]["flags"],
                           fl_deck=D[0]["cf"], fl_flags=D[0]["flags"])
    ps = np.array(learner.ps, dtype=np.float64)
    stats = {"per_game": {str(a.seed0 + g): v for g, v in sorted(learner.st.items())},
             "decks": {str(a.seed0 + g): decks[g] for g in range(n)},
             "p_quantiles": {str(q): round(float(np.quantile(ps, q)), 5) for q in (0.5, 0.75, 0.9, 0.95, 0.98)} if len(ps) else {},
             "p_hist": np.histogram(np.clip(ps, 0, 0.999), bins=np.linspace(0, 1, 1001))[0].tolist() if len(ps) else []}
    (out / "xt_stats.json").write_text(json.dumps(stats))
    mem = round(torch.cuda.max_memory_reserved() / 2 ** 20) if torch.cuda.is_available() else 0
    done = {"args": vars(a), "learner_seat": 1 if a.swap else 0, "timing": str(timing), "wall_s": round(time.time() - t0, 1),
            "cuda_max_reserved_mib": mem}
    (out / "xt_done.json").write_text(json.dumps(done))
    print("XT_RUN_DONE", out, json.dumps(done), flush=True)


if __name__ == "__main__":
    main()
