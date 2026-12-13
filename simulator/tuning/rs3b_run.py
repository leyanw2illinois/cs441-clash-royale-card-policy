"""rs3b (2026-12-11): fair-information search arms and the pre-registered fresh-seed confirmation (NEW file;
rs3_run / rs_search / rs2_run are only imported).

  python rs3b_run.py --name N --mode off|fair --roll self|fli_ge|fl --H 20 --games G --seed0 S [--outdir out/rs3b]

Same harness, policy (xi_r1, tau 0.055), FL General opponent, K6 fair fork, rs_search value leaf and Hog tracking as
rs3_run (step 2 arms F0 / R20).  Rollout opponent: self = xi_r1 itself (no knowledge of FL), fli_ge = the FL-imitation
student, fl = FL's real network (rs3_search.FLRollSearcher with rs3_fast.clone_fast).  self / fli_ge use the existing
rs_search.Searcher (the rs2 / Fold code path), only the opponent policy differs.
Seeds: 296000-296063 (dev, pairs with out/rs3 F0 / R20) or 8102200-8102399 (fresh confirmation, used once)."""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch                    # noqa: E402
import rs3_run as RR            # noqa: E402
import rs3_search as R3         # noqa: E402
import rs3_fast as RF           # noqa: E402
from rs2_run import RollPol     # noqa: E402

FR, RS, sc = RR.FR, RR.RS, RR.sc


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--name", required=True)
    p.add_argument("--mode", required=True, choices=["off", "fair"])
    p.add_argument("--roll", default="self", choices=["self", "fli_ge", "fl"])
    p.add_argument("--card", default="xi_r1")
    p.add_argument("--games", type=int, required=True)
    p.add_argument("--seed0", type=int, required=True)
    p.add_argument("--K", type=int, default=6)
    p.add_argument("--H", type=float, default=20.0)
    p.add_argument("--tau", type=float, default=0.055)
    p.add_argument("--slots", type=int, default=256)
    p.add_argument("--device", default="cuda")
    p.add_argument("--outdir", default=str(HERE / "out" / "rs3b"))
    a = p.parse_args()
    lo, hi = a.seed0, a.seed0 + a.games - 1
    assert (296000 <= lo and hi <= 296063) or (8102200 <= lo and hi <= 8102399), \
        "rs3b seeds: 296000-296063 (dev) or 8102200-8102399 (fresh)"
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
    fl = RR.RegFL(FR.FL_ALIAS["general"], device=a.device, fixes=set(FR.V1_FIX.split(",")), adapter="fl_seat2:FLSeat2",
                  roundtrip=False, sample=False)
    kw = dict(threads=1, K=a.K, H=a.H, reps=1, mode=a.mode, we=0.2, wb=0.2, sub_delay=live.submit_delay,
              lock=live.lock_mean, tau=a.tau, seed=a.seed0 * 10)
    searcher, flroll = None, None
    if a.mode != "off":
        if a.roll == "fl":
            R3.clone_fl = RF.clone_fast
            flroll = copy.copy(fl)
            flroll.t = {k: 0.0 for k in fl.t}
            flroll.n = {"act": 0, "calls": 0}
            searcher = R3.FLRollSearcher(pol, a.slots, flroll, fl.reg, a.seed0, pre=fl.pre, check=0, **kw)
            fl.searcher = searcher
        else:
            opp = RS.RSPolicy(FR.resolve(a.card if a.roll == "self" else "fli_ge"), FR.TIMING, a.device, mode="greedy")
            searcher = RS.Searcher(RollPol(pol, opp, 0), 1, a.slots, **kw)
    router = RR.HogRouter({0: pol, 1: pol}, 0, searcher, frac=1.0, K=a.K, seed=a.seed0)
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
    (out / "rs3_done.json").write_text(json.dumps(done))
    print("RS3B_RUN_DONE", out, json.dumps(done)[:600], flush=True)


if __name__ == "__main__":
    main()
