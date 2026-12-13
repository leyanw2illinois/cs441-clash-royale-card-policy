"""hyb (2026-12-11): driver for hyb_harness.py (NEW file). Standard setting: Hog 2.6 mirror (bsd deck 0, both seats),
crforge LadderConfig(decision_ticks=1) defaults (mask version 2, level 11), abilities off, FL adapter v1
(fl_seat2:FLSeat2, fixes mult,pend,events,cards,phase, argmax), ours = xi_r1 + TIMING, greedy, tau 0.055, lock 1.0,
opp_info perfect, legal = crforge mask (flt_run / flt_gate settings).

python hyb_run.py --name N --agent X|F|A|B --opp general|xi_r1 --seat 0|1 --rule 16000|19000 --lo S --hi E
  -> out/hyb/runs/N/ games.jsonl, meta.json, run.json, hyb_done.json LAST (skip when present).
Seeds lo..hi inclusive must lie in one allowed block."""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KR = Path.home() / "katacr-reproduction"
os.environ.setdefault("FL_ROOT", str(KR / "third_party" / "FirstLight_CR"))
for p_ in (os.environ["FL_ROOT"], str(KR / "third_party" / "fl_pylib")):
    if p_ not in sys.path:
        sys.path.append(p_)
sys.path.insert(0, str(HERE))
import torch  # noqa: E402
import simcore as sc  # noqa: E402
import bs_harness as BH  # noqa: E402,F401 (adds the crforge site dir)
from bs_policy import BSBatchPolicy  # noqa: E402
from ck_run_cfg import resolve, TIMING  # noqa: E402
import dg_fl  # noqa: E402
import hyb_harness as HH  # noqa: E402

DECKS = json.load(open(HERE / "out" / "bsd" / "bsd_decks.json"))["decks"]
FLC = Path(os.environ["FL_ROOT"]) / "checkpoints"
FL_ALIAS = {"general": FLC / "General" / "checkpoint-step-00000460.pt",
            "spec2": FLC / "2_6hog_expert" / "hog26-specialist2.pt"}
V1_FIX = {"mult", "pend", "events", "cards", "phase"}
CARD = KR / "event_policy" / "out" / "xi_r1.pt"
BLOCKS = [(236000, 236191), (299500, 299599), (8102200, 8102399)]
AGENTS = {"X": {"kind": "ours"}, "F": {"kind": "fl", "fl": "spec2"},
          "A": {"kind": "hyb", "fl": "spec2", "fl_mode": "D"}, "B": {"kind": "hyb", "fl": "spec2", "fl_mode": "A"}}
OPPS = {"general": {"kind": "fl", "fl": "general"}, "xi_r1": {"kind": "ours"}}


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--name", required=True)
    p.add_argument("--agent", required=True, choices=sorted(AGENTS))
    p.add_argument("--opp", required=True, choices=sorted(OPPS))
    p.add_argument("--seat", type=int, default=0, choices=[0, 1])
    p.add_argument("--rule", type=int, default=16000, choices=[16000, 19000])
    p.add_argument("--lo", type=int, required=True)
    p.add_argument("--hi", type=int, required=True)
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--max_new", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--outdir", default=str(HERE / "out" / "hyb" / "runs"))
    a = p.parse_args()
    assert any(lo <= a.lo <= a.hi <= hi for lo, hi in BLOCKS), "seeds outside the allowed blocks"
    torch.set_num_threads(1)
    out = Path(a.outdir) / a.name
    if (out / "hyb_done.json").is_file():
        print("skip (done):", out)
        return
    seeds_all = list(range(a.lo, a.hi + 1))
    gp = out / "games.jsonl"
    keep, have = [], set()
    if gp.is_file():  # resume: keep complete records of this run's seeds, drop a torn last line
        for line in open(gp):
            try:
                g_ = json.loads(line)
            except ValueError:
                continue
            if g_.get("seed") in seeds_all and g_["seed"] not in have:
                have.add(g_["seed"])
                keep.append(json.dumps(g_) + "\n")
        gp.write_text("".join(keep))
    seeds = [x for x in seeds_all if x not in have]
    if a.max_new:
        seeds = seeds[:a.max_new]
    print("resume: %d games kept, %d to run" % (len(have), len(seeds)), flush=True)
    specs = [None, None]
    specs[a.seat] = dict(AGENTS[a.agent])
    specs[1 - a.seat] = dict(OPPS[a.opp])
    names = sorted({sp["fl"] for sp in specs if sp["kind"] in ("fl", "hyb")})
    fls = {nm: dg_fl.DGBatch(FL_ALIAS[nm], device="cuda", fixes=set(V1_FIX), adapter="fl_seat2:FLSeat2") for nm in names}
    need_ours = any(sp["kind"] in ("ours", "hyb") for sp in specs)
    policy = BSBatchPolicy(resolve(str(CARD)), TIMING, "cuda", mode="greedy", seed0=a.lo, temp=1.0, tau_lo=0.035,
                           tau_hi=0.085, log=False) if need_ours else None
    live = sc.LiveParams(lock_mean=1.0, r_troop=0.6, opp_info="perfect")
    arm = {"name": a.name, "tau": 0.055, "shield": False, "shield_opts": None, "live": live, "legal": "mask",
           "log_ticks": False, "strict": False}
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps({"agent": a.agent, "opp": a.opp, "seat": a.seat, "rule": a.rule,
                                              "lo": a.lo, "hi": a.hi, "specs": specs, "card": str(CARD),
                                              "fl": {nm: str(FL_ALIAS[nm]) for nm in names}, "mode": "greedy",
                                              "tau": 0.055, "lock": 1.0, "opp_info": "perfect", "deck": 0}))
    if not seeds:
        (out / "hyb_done.json").write_text(json.dumps({"games": len(seeds_all), "wall_s": 0, "resumed": len(have)}))
        print("HYB_DONE (all kept)", out, flush=True)
        return
    meta = HH.run(specs, seeds, out, fls, policy, arm, agent_seat=a.seat, rule_y=a.rule, n_envs=a.envs,
                  threads=a.threads, deck=DECKS[0]["cf"], flags=DECKS[0]["flags"])
    mem = round(torch.cuda.max_memory_reserved() / 2**20) if torch.cuda.is_available() else 0
    if len(have) + len(seeds) < len(seeds_all):
        print("HYB_PART", out, len(have) + len(seeds), "of", len(seeds_all), flush=True)
        return
    (out / "hyb_done.json").write_text(json.dumps({"games": len(seeds_all), "resumed": len(have), "wall_s": meta["wall_s"], "cuda_mib": mem}))
    print("HYB_DONE", out, meta["wall_s"], "s", flush=True)


if __name__ == "__main__":
    main()
