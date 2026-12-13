"""flt (2026-12-09): game generation against FirstLight = opponent group "fl" (NEW file; bsd_run.py is unchanged).

  python flt_run.py --name N --card CK --games G --seed0 S --seed_lo LO --seed_hi HI [--fl general|spec2|PATH]
                    [--fl_adapter fl_seat2:FLSeat2] [--fl_fix mult,pend,events,cards,phase] [--deck0 0 | 0,3,7]
                    [--mode sample|greedy] [--imit] [--shadow K] [--envs 64 --outdir out/flt/...]

Learner = CK in seat 0 with bsd_run.py's trainer-arm settings (lock 1.0, opp_info perfect, tau 0.055 / sample tau
U(0.035, 0.085), legal = crforge mask, abilities off, level 11); FirstLight in seat 1 with Hog 2.6 (plain, level 11)
through adapter v1 (fl_seat2.FLSeat2 with the fixes given), argmax unless --fl_sample, batched on the GPU (flt_fl.py).
Writes OUT/<name>__fl/: games.jsonl, meta.json, bsd_run.json, bsd_decks_used.json (seed -> [learner deck, FL deck = 0]),
bs_decisions.npz (sample mode), fl_imit.npz (--imit), and flt_done.json LAST (a run without it is incomplete).
Seeds must lie in [seed_lo, seed_hi] (asserted).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KR = Path.home() / "katacr-reproduction"
os.environ.setdefault("FL_ROOT", str(KR / "third_party" / "FirstLight_CR"))
for p_ in (os.environ["FL_ROOT"], str(KR / "third_party" / "fl_pylib")):
    if p_ not in sys.path:
        sys.path.append(p_)
sys.path.insert(0, str(HERE))
import torch                    # noqa: E402
import simcore as sc            # noqa: E402
import bs_harness as BH         # noqa: E402  (adds the crforge site dir)
from bs_policy import BSBatchPolicy   # noqa: E402
from ck_run_cfg import resolve, TIMING   # noqa: E402
import flt_fl                   # noqa: E402
import flt_harness              # noqa: E402

DECKS = json.load(open(HERE / "out" / "bsd" / "bsd_decks.json"))["decks"]
FLC = Path(os.environ["FL_ROOT"]) / "checkpoints"
FL_ALIAS = {"general": FLC / "General" / "checkpoint-step-00000460.pt",
            "spec2": FLC / "2_6hog_expert" / "hog26-specialist2.pt"}
V1_FIX = "mult,pend,events,cards,phase"


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--name", required=True)
    p.add_argument("--card", required=True)
    p.add_argument("--fl", default="general")
    p.add_argument("--fl_adapter", default="fl_seat2:FLSeat2")
    p.add_argument("--fl_fix", default=V1_FIX)
    p.add_argument("--fl_sample", action="store_true")
    p.add_argument("--fl_device", default="cuda")
    p.add_argument("--roundtrip", action="store_true", help="json round trip of every FL observation (v1 RPC path)")
    p.add_argument("--deck0", default="0", help="learner deck id, or comma list drawn per game (rng [seed, 5151])")
    p.add_argument("--fl_deck", type=int, default=0, help="deck id FL plays (0 = Hog 2.6, the only validated pairing)")
    p.add_argument("--fl_plain", action="store_true", help="FL deck without its evolution / hero flags")
    p.add_argument("--mode", default="sample", choices=["greedy", "sample"])
    p.add_argument("--tau", type=float, default=0.055)
    p.add_argument("--tau_lo", type=float, default=0.035)
    p.add_argument("--tau_hi", type=float, default=0.085)
    p.add_argument("--temp", type=float, default=1.0)
    p.add_argument("--lock", type=float, default=1.0)
    p.add_argument("--opp_info", default="perfect")
    p.add_argument("--r_troop", type=float, default=0.6)
    p.add_argument("--games", type=int, required=True)
    p.add_argument("--seed0", type=int, required=True)
    p.add_argument("--seed_lo", type=int, required=True)
    p.add_argument("--seed_hi", type=int, required=True)
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--outdir", default=str(HERE / "out" / "flt"))
    p.add_argument("--imit", action="store_true")
    p.add_argument("--shadow", type=int, default=0)
    a = p.parse_args()
    assert a.seed_lo <= a.seed0 and a.seed0 + a.games - 1 <= a.seed_hi, "seeds outside the allowed range"
    assert a.seed0 + a.games <= 500000, "seeds >= 500000 are reserved"
    torch.set_num_threads(1)
    out = Path(a.outdir) / (a.name + "__fl")
    if (out / "flt_done.json").is_file():
        print("skip (done):", out)
        return
    seeds = [a.seed0 + g for g in range(a.games)]
    ids = [int(x) for x in a.deck0.split(",")]
    d0 = [ids[0] if len(ids) == 1 else ids[int(np.random.default_rng([int(s), 5151]).integers(len(ids)))] for s in seeds]
    per_game = len(set(d0)) > 1
    deck0 = [DECKS[k]["cf"] for k in d0] if per_game else DECKS[d0[0]]["cf"]
    slots0 = [DECKS[k]["flags"] for k in d0] if per_game else DECKS[d0[0]]["flags"]
    live = sc.LiveParams(lock_mean=a.lock, r_troop=a.r_troop, opp_info=a.opp_info)
    arm = {"name": a.name, "tau": a.tau, "shield": False, "shield_opts": None, "live": live, "legal": "mask",
           "log_ticks": False, "strict": False}
    learner = BSBatchPolicy(resolve(a.card), TIMING, a.device, mode=a.mode, seed0=a.seed0, temp=a.temp, tau_lo=a.tau_lo,
                            tau_hi=a.tau_hi, log=a.mode == "sample")
    flp = FL_ALIAS.get(a.fl, Path(a.fl))
    fixes = set(x for x in a.fl_fix.split(",") if x) if a.fl_fix != "env" else None
    fl = flt_fl.FLBatch(flp, device=a.fl_device, fixes=fixes, adapter=a.fl_adapter, roundtrip=a.roundtrip,
                        sample=a.fl_sample)
    if a.fl_sample:
        torch.manual_seed(a.seed0)
    meta = flt_harness.run(arm, a.games, a.seed0, out, fl, learner, n_envs=a.envs, threads=a.threads, deck0=deck0,
                           slots0=slots0, imit=a.imit, shadow=a.shadow,
                           fl_deck=DECKS[a.fl_deck]["cf"], fl_flags=([0] * 8 if a.fl_plain else DECKS[a.fl_deck]["flags"]))
    (out / "bsd_decks_used.json").write_text(json.dumps({s: [d0[g], a.fl_deck] for g, s in enumerate(seeds)}))
    (out / "bsd_run.json").write_text(json.dumps({"card": str(resolve(a.card)), "card1": str(flp), "swap": False,
                                                  "mode": a.mode, "lock": a.lock, "tau": a.tau, "deck0": a.deck0,
                                                  "deck1": a.fl_deck, "fl_plain": a.fl_plain, "opp": "fl", "abilities": "off",
                                                  "fl_adapter": a.fl_adapter, "fl_fix": a.fl_fix, "fl_sample": a.fl_sample}))
    if a.mode == "sample":
        k = learner.save_log(out / "bs_decisions.npz")
        (out / "si_tau.json").write_text(json.dumps({"tau": learner.taus}))
        print("bs saved", k, "decisions", flush=True)
    mem = round(torch.cuda.max_memory_reserved() / 2**20) if torch.cuda.is_available() else 0
    (out / "flt_done.json").write_text(json.dumps({"games": a.games, "wall_s": meta["wall_s"], "cuda_max_reserved_mib": mem}))
    print("FLT_RUN_DONE", out, meta["wall_s"], "s", flush=True)


if __name__ == "__main__":
    main()
