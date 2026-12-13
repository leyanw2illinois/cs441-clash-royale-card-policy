"""rs2 (2026-12-09): decision-time rollout search on top of a chosen card model (NEW file; rs_search is only imported).

  python rs2_run.py --name N --opp mirror|fl --mode off|fair --card CK [--card1 CK1] [--roll_opp CKR] --games G --seed0 S
                    [--seat 0|1] [--K 6 --H 10 --tau 0.055 --slots 256]

Learner = CK greedy (RSPolicy, timing t_pre_bin_kin_init, tau) in seat --seat (fl: seat 0).
  mirror: Hog 2.6 both sides; opponent CK1 greedy (plain, original timing); bs_harness.run as rs_run.py.
  fl:     opponent FirstLight General (flt_harness.run as rs_run.py / flt_run.py --mode greedy, adapter v1).
mode fair: every would-be play of the learner is searched (K candidates + WAIT, horizon H, fair information); in the
rollouts the learner's side plays CK and the other side plays CKR (default CK).  Writes out/rs2/<name>/: games.jsonl,
meta.json, searches.jsonl, rs_done.json LAST.  Seeds 290000-299999 only (rs2 uses 293000-294999)."""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flt_run as FR            # noqa: E402
import torch                    # noqa: E402
import simcore as sc            # noqa: E402
import bs_harness as BH         # noqa: E402
import rs_search as RS          # noqa: E402


class RollPol:
    """Rollout policy: requests of the searching side (seat ss) -> own, the other side -> opp."""

    def __init__(self, own, opp, ss):
        self.own, self.opp, self.ss = own, opp, ss
        self.dev = own.dev

    def decide_batch(self, reqs, fast=False):
        out = [None] * len(reqs)
        a = [i for i, r in enumerate(reqs) if int(r.get("seat", 0)) == self.ss]
        b = [i for i, r in enumerate(reqs) if int(r.get("seat", 0)) != self.ss]
        for idx, p in ((a, self.own), (b, self.opp)):
            if idx:
                for i, d in zip(idx, p.decide_batch([reqs[i] for i in idx], fast=fast)):
                    out[i] = d
        return out


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--name", required=True)
    p.add_argument("--opp", required=True, choices=["mirror", "fl"])
    p.add_argument("--mode", required=True, choices=["off", "fair", "priv"])
    p.add_argument("--card", required=True)
    p.add_argument("--card1", default="")
    p.add_argument("--roll_opp", default="")
    p.add_argument("--seat", type=int, default=0)
    p.add_argument("--games", type=int, required=True)
    p.add_argument("--seed0", type=int, required=True)
    p.add_argument("--K", type=int, default=6)
    p.add_argument("--H", type=float, default=10.0)
    p.add_argument("--we", type=float, default=0.2)
    p.add_argument("--wb", type=float, default=0.2)
    p.add_argument("--tau", type=float, default=0.055)
    p.add_argument("--slots", type=int, default=256)
    p.add_argument("--device", default="cuda")
    p.add_argument("--outdir", default=str(HERE / "out" / "rs2"))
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
    pol = RS.RSPolicy(FR.resolve(a.card), FR.TIMING, a.device, mode="greedy")
    live = sc.LiveParams(lock_mean=1.0, opp_info="perfect")
    arm = {"name": a.name, "tau": a.tau, "shield": False, "shield_opts": None, "live": live, "legal": "mask",
           "trainer": "v3", "log_ticks": False, "strict": False, "shield_variant": "none"}
    ss = a.seat if a.opp == "mirror" else 0
    searcher = None
    if a.mode != "off":
        rp = pol
        if a.roll_opp and a.roll_opp != a.card:
            rp = RollPol(pol, RS.RSPolicy(FR.resolve(a.roll_opp), FR.TIMING, a.device, mode="greedy"), ss)
        searcher = RS.Searcher(rp, 2 if a.opp == "mirror" else 1, a.slots, threads=1, K=a.K, H=a.H, reps=1, mode=a.mode,
                               we=a.we, wb=a.wb, sub_delay=live.submit_delay, lock=live.lock_mean, tau=a.tau,
                               seed=a.seed0 * 10 + ss)
    other = pol
    if a.opp == "mirror" and a.card1 and a.card1 != a.card:
        other = RS.RSPolicy(FR.resolve(a.card1), FR.TIMING, a.device, mode="greedy")
    by_seat = {ss: pol, 1 - ss: other} if a.opp == "mirror" else {0: pol, 1: pol}
    router = RS.SearchRouter(by_seat, ss, searcher, frac=1.0, K=a.K, seed=a.seed0)
    RS.patch_capture()
    t0 = time.time()
    if a.opp == "mirror":
        cfg1 = {"tau": a.tau, "shield": False, "live": live, "legal": "mask", "strict": False}
        BH.run(arm, n, a.seed0, out, opp="model", opp_cfg=cfg1, decks1=[D0["cf"]] * n, slots1=[D0["flags"]] * n,
               policy=router, n_envs=n, threads=1, device=a.device, levels="11", deck0=[D0["cf"]] * n, slots0=[D0["flags"]] * n)
    else:
        fl = FR.flt_fl.FLBatch(FR.FL_ALIAS["general"], device=a.device, fixes=set(FR.V1_FIX.split(",")),
                               adapter="fl_seat2:FLSeat2", roundtrip=False, sample=False)
        FR.flt_harness.run(arm, n, a.seed0, out, fl, router, n_envs=n, threads=1, deck0=D0["cf"],
                           slots0=D0["flags"], fl_deck=D0["cf"], fl_flags=D0["flags"])
    assert RS.VREF and RS.VREF[-1].count == n, "main vector not captured"
    wall = time.time() - t0
    st = dict(searcher.stats) if searcher else {}
    if searcher:
        with open(out / "searches.jsonl", "w") as f:
            for r in searcher.log:
                f.write(json.dumps(r) + "\n")
    mem = round(torch.cuda.max_memory_reserved() / 2 ** 20) if torch.cuda.is_available() else 0
    done = {"args": vars(a), "learner_seat": ss, "wall_s": round(wall, 1),
            "search": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in st.items()},
            "router": router.changed, "cuda_max_reserved_mib": mem}
    if st.get("searches"):
        done["s_per_search"] = round(st["wall"] / st["searches"], 4)
    (out / "rs_done.json").write_text(json.dumps(done))
    print("RS_RUN_DONE", out, json.dumps(done), flush=True)


if __name__ == "__main__":
    main()
