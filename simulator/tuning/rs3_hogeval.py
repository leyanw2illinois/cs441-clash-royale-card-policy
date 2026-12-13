"""rs3 (2026-12-11): Hog statistics of plain (no search) cards vs FirstLight General on the FL gate seeds (NEW file).

  python rs3_hogeval.py --card rs3_r1|xi_r1 --name N --seed0 S --games G   -> out/rs3/hogeval/N/ (games, hogs, done)
  python rs3_hogeval.py --report                                            -> out/rs3/hogeval/summary.txt

flt_gate's games.jsonl has no Hog tracking, so the Hog numbers for the gate table come from this re-run with the rs3_run
harness (rs3_run.HogRouter, same FL network / adapter / deck as rs3 step 2, tau 0.055) on seeds 236000-236191, both
cards on the same seeds.  G and score here are a cross-check only; the gate numbers are flt_gate's."""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np              # noqa: E402
import torch                    # noqa: E402
import rs3_run as RR            # noqa: E402
import rs3_report as REP        # noqa: E402

FR, RS, sc = RR.FR, RR.RS, RR.sc
OUT = HERE / "out" / "rs3" / "hogeval"


def run(card, name, seed0, n):
    assert 236000 <= seed0 and seed0 + n - 1 <= 236191
    torch.set_num_threads(1)
    out = OUT / name
    if (out / "rs3_done.json").is_file():
        print("skip (done):", out)
        return
    out.mkdir(parents=True, exist_ok=True)
    D0 = FR.DECKS[0]
    pol = RS.RSPolicy(FR.resolve(card), FR.TIMING, "cuda", mode="greedy")
    live = sc.LiveParams(lock_mean=1.0, opp_info="perfect")
    arm = {"name": name, "tau": 0.055, "shield": False, "shield_opts": None, "live": live, "legal": "mask",
           "log_ticks": False, "strict": False}
    fl = RR.RegFL(FR.FL_ALIAS["general"], device="cuda", fixes=set(FR.V1_FIX.split(",")), adapter="fl_seat2:FLSeat2",
                  roundtrip=False, sample=False)
    router = RR.HogRouter({0: pol, 1: pol}, 0, None, frac=1.0, K=6, seed=seed0)
    RS.patch_capture()
    t0 = time.time()
    FR.flt_harness.run(arm, n, seed0, out, fl, router, n_envs=n, threads=1, deck0=D0["cf"], slots0=D0["flags"],
                       fl_deck=D0["cf"], fl_flags=D0["flags"])
    with open(out / "hogs.jsonl", "w") as f:
        for g, Dh in sorted(router.hogs.items()):
            hs = [[round(h["t0"], 2), round(h["t1"], 2), (h["ehp_end"] is not None and h["ehp_end"] < h["ehp0"] - 1)]
                  for h in Dh.values()]
            f.write(json.dumps({"seed": seed0 + g, "hogs": hs}) + "\n")
    (out / "rs3_done.json").write_text(json.dumps({"card": str(FR.resolve(card)), "games": n, "seed0": seed0,
                                                   "wall_s": round(time.time() - t0, 1)}))


def report():
    L = ["rs3_r1 vs xi_r1, plain cards vs FL General, seeds 236000-236191 (rs3_run harness with Hog tracking)",
         "card     n   mean G   score  Hogs/game  first Hog s  Hogs reaching tower"]
    for c in ("xi_r1", "rs3_r1"):
        g = {}
        for d in sorted(OUT.glob(c + ".c*")):
            if (d / "rs3_done.json").is_file():
                g.update(REP.games(d))
        if not g:
            continue
        G = np.mean([v["G"] for v in g.values()]); S = np.mean([v["s"] for v in g.values()])
        hogs = np.mean([v["hogs"] for v in g.values()])
        fh = [v["first_hog"] for v in g.values() if v["first_hog"] is not None]
        rr = [x for v in g.values() for x in v.get("reach", [])]
        L.append("%-7s %3d  %+.3f  %.4f   %5.2f     %5.1f      %.3f (%d)" % (
            c, len(g), G, S, hogs, np.mean(fh) if fh else float("nan"), np.mean(rr) if rr else float("nan"), len(rr)))
    (OUT / "summary.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--card")
    p.add_argument("--name")
    p.add_argument("--seed0", type=int)
    p.add_argument("--games", type=int)
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    if a.report:
        report()
    else:
        run(a.card, a.name, a.seed0, a.games)


if __name__ == "__main__":
    main()
