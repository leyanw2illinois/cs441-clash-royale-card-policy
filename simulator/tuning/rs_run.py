"""rs (2026-12-09): one chunk of games with decision-time rollout search (NEW file).

  python rs_run.py --name N --opp mirror|fl --mode off|priv|fair --games G --seed0 S [--seat 0|1] [--K 6 --H 10
                   --reps 1 --frac 1.0 --we 0.2 --wb 0.2 --tau 0.08 --slots 64]

mirror: pre_v3 greedy (tau) in both seats, Hog 2.6 (bsd deck 0), level 11, lock 1.0, opp_info perfect, crforge mask,
abilities off (bs_harness.run as bsd_run.py --opp vs); the searching seat is --seat.  fl: pre_v3 seat 0 vs FirstLight
General seat 1 (flt_harness.run as flt_run.py --mode greedy, adapter v1).  Writes out/rs/<name>/: games.jsonl,
meta.json, searches.jsonl, rs_done.json LAST.  Seeds 290000-299999 only."""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flt_run as FR            # noqa: E402  (sys.path for FL, bs_harness, flt_fl, flt_harness, DECKS, resolve, TIMING)
import torch                    # noqa: E402
import simcore as sc            # noqa: E402
import bs_harness as BH         # noqa: E402
import rs_search as RS          # noqa: E402


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--name", required=True)
    p.add_argument("--opp", required=True, choices=["mirror", "fl"])
    p.add_argument("--mode", required=True, choices=["off", "priv", "fair"])
    p.add_argument("--seat", type=int, default=0)
    p.add_argument("--games", type=int, required=True)
    p.add_argument("--seed0", type=int, required=True)
    p.add_argument("--K", type=int, default=6)
    p.add_argument("--H", type=float, default=10.0)
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--frac", type=float, default=1.0)
    p.add_argument("--we", type=float, default=0.2)
    p.add_argument("--wb", type=float, default=0.2)
    p.add_argument("--tau", type=float, default=0.08)
    p.add_argument("--slots", type=int, default=256)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--outdir", default=str(HERE / "out" / "rs"))
    a = p.parse_args()
    assert 290000 <= a.seed0 and a.seed0 + a.games - 1 <= 299999, "seeds must lie in 290000-299999"
    torch.set_num_threads(1)
    out = Path(a.outdir) / a.name
    if (out / "rs_done.json").is_file():
        print("skip (done):", out)
        return
    out.mkdir(parents=True, exist_ok=True)
    n = a.games
    D0 = FR.DECKS[0]
    pol = RS.RSPolicy(FR.resolve("pre_v3"), FR.TIMING, a.device, mode="greedy")
    live = sc.LiveParams(lock_mean=1.0, opp_info="perfect")
    arm = {"name": a.name, "tau": a.tau, "shield": False, "shield_opts": None, "live": live, "legal": "mask",
           "trainer": "v3", "log_ticks": False, "strict": False, "shield_variant": "none"}
    ss = a.seat if a.opp == "mirror" else 0
    searcher = None
    if a.mode != "off":
        searcher = RS.Searcher(pol, 2 if a.opp == "mirror" else 1, a.slots, threads=a.threads, K=a.K, H=a.H,
                               reps=a.reps, mode=a.mode, we=a.we, wb=a.wb, sub_delay=live.submit_delay,
                               lock=live.lock_mean, tau=a.tau, seed=a.seed0 * 10 + ss)
    router = RS.SearchRouter({0: pol, 1: pol}, ss, searcher, frac=a.frac, K=a.K, seed=a.seed0)
    RS.patch_capture()
    t0 = time.time()
    if a.opp == "mirror":
        cfg1 = {"tau": a.tau, "shield": False, "live": live, "legal": "mask", "strict": False}
        meta = BH.run(arm, n, a.seed0, out, opp="model", opp_cfg=cfg1, decks1=[D0["cf"]] * n, slots1=[D0["flags"]] * n,
                      policy=router, n_envs=n, threads=a.threads, device=a.device, levels="11",
                      deck0=[D0["cf"]] * n, slots0=[D0["flags"]] * n)
    else:
        fl = FR.flt_fl.FLBatch(FR.FL_ALIAS["general"], device=a.device, fixes=set(FR.V1_FIX.split(",")),
                               adapter="fl_seat2:FLSeat2", roundtrip=False, sample=False)
        meta = FR.flt_harness.run(arm, n, a.seed0, out, fl, router, n_envs=n, threads=a.threads, deck0=D0["cf"],
                                  slots0=D0["flags"], fl_deck=D0["cf"], fl_flags=D0["flags"])
    assert RS.VREF and RS.VREF[-1].count == n, "main vector not captured"
    wall = time.time() - t0
    st = dict(searcher.stats) if searcher else {}
    if searcher:
        with open(out / "searches.jsonl", "w") as f:
            for r in searcher.log:
                f.write(json.dumps(r) + "\n")
    mem = round(torch.cuda.max_memory_reserved() / 2 ** 20) if torch.cuda.is_available() else 0
    done = {"args": vars(a), "wall_s": round(wall, 1), "search": {k: (round(v, 2) if isinstance(v, float) else v)
                                                                   for k, v in st.items()},
            "router": router.changed, "cuda_max_reserved_mib": mem}
    if st.get("searches"):
        done["s_per_search"] = round(st["wall"] / st["searches"], 4)
    (out / "rs_done.json").write_text(json.dumps(done))
    print("RS_RUN_DONE", out, json.dumps(done), flush=True)


if __name__ == "__main__":
    main()
