"""vn (2026-12-10) stage B runner: rs2 protocol (K6, H10, fair, tau 0.055) with the leaf chosen per seat (NEW file).

  python vn_run.py --name N --opp fl|mirror --games G --seed0 S [--leaf0 off|old|v|mix] [--leaf1 off|old|v|mix]
                   [--card xi_r1] [--roll_opp fli_ge] [--vnet out/vn/ckpt/vn_v1.pt] [--outdir out/vn/b]

fl:     seat 0 = card (+ search with leaf0; off = plain), seat 1 = FirstLight General; deck Hog 2.6 (bsd deck 0).
mirror: card on both seats, each seat searches with its own leaf (leaf0 seat 0, leaf1 seat 1, nested SearchRouters,
        separate searchers); deck of game g = bsd deck (seed0 + g - 296100) % 10, same deck both sides.
Leaf: old = rs_search.Searcher.value; v = vn_search.VSearcher alpha 1; mix = alpha 0.5.  Rollout opponent: --roll_opp
for the other seat inside rollouts (fl: fli_ge as in rs2 F-arms; mirror: the card itself).
Seeds 296000-296999 only.  Writes DIR/N/games.jsonl, searches_s{0,1}.jsonl, vn_done.json LAST."""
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
import vn_search as VS          # noqa: E402
from rs2_run import RollPol     # noqa: E402


def make_searcher(leaf, rollpol, dtk, a, live, seat, vnet):
    kw = dict(threads=1, K=a.K, H=a.H, reps=1, mode="fair", we=0.2, wb=0.2, sub_delay=live.submit_delay,
              lock=live.lock_mean, tau=a.tau, seed=a.seed0 * 10 + seat)
    if leaf == "old":
        return RS.Searcher(rollpol, dtk, a.slots, **kw)
    m, voc, smp = vnet
    return VS.VSearcher(rollpol, dtk, a.slots, vnet=m, vvocab=voc, vsampler=smp, alpha=1.0 if leaf == "v" else 0.5, **kw)


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--name", required=True)
    p.add_argument("--opp", required=True, choices=["mirror", "fl"])
    p.add_argument("--leaf0", default="off", choices=["off", "old", "v", "mix"])
    p.add_argument("--leaf1", default="off", choices=["off", "old", "v", "mix"])
    p.add_argument("--card", default="xi_r1")
    p.add_argument("--roll_opp", default="")
    p.add_argument("--vnet", default=str(HERE / "out" / "vn" / "ckpt" / "vn_v1.pt"))
    p.add_argument("--games", type=int, required=True)
    p.add_argument("--seed0", type=int, required=True)
    p.add_argument("--K", type=int, default=6)
    p.add_argument("--H", type=float, default=10.0)
    p.add_argument("--tau", type=float, default=0.055)
    p.add_argument("--slots", type=int, default=256)
    p.add_argument("--device", default="cuda")
    p.add_argument("--outdir", default=str(HERE / "out" / "vn" / "b"))
    a = p.parse_args()
    assert 296000 <= a.seed0 and a.seed0 + a.games - 1 <= 296999, "vn stage B seeds 296000-296999"
    torch.set_num_threads(1)
    out = Path(a.outdir) / a.name
    if (out / "vn_done.json").is_file():
        print("skip (done):", out)
        return
    out.mkdir(parents=True, exist_ok=True)
    n = a.games
    D = FR.DECKS
    pol = RS.RSPolicy(FR.resolve(a.card), FR.TIMING, a.device, mode="greedy")
    live = sc.LiveParams(lock_mean=1.0, opp_info="perfect")
    arm = {"name": a.name, "tau": a.tau, "shield": False, "shield_opts": None, "live": live, "legal": "mask",
           "trainer": "v3", "log_ticks": False, "strict": False, "shield_variant": "none"}
    vnet = None
    if "v" in (a.leaf0, a.leaf1) or "mix" in (a.leaf0, a.leaf1):
        m, voc = VS.load_vnet(a.vnet, torch.device(a.device))
        assert list(voc.cards) == list(pol.pol.vocab.cards), "value-net vocab differs from the policy vocab"
        vnet = (m, voc, RS.RSPolicy(FR.resolve(a.card), FR.TIMING, a.device, mode="greedy").pol)
    dtk = 2 if a.opp == "mirror" else 1
    seats = (0, 1) if a.opp == "mirror" else (0,)
    leaves = {0: a.leaf0, 1: a.leaf1}
    searchers = {}
    for s in seats:
        if leaves[s] == "off":
            continue
        rp = pol
        if a.roll_opp and a.roll_opp != a.card:
            rp = RollPol(pol, RS.RSPolicy(FR.resolve(a.roll_opp), FR.TIMING, a.device, mode="greedy"), s)
        searchers[s] = make_searcher(leaves[s], rp, dtk, a, live, s, vnet)
    if a.opp == "mirror":
        inner = RS.SearchRouter({1: pol}, 1, searchers.get(1), frac=1.0, K=a.K, seed=a.seed0 + 1)
        router = RS.SearchRouter({0: pol, 1: inner}, 0, searchers.get(0), frac=1.0, K=a.K, seed=a.seed0)
        routers = {0: router, 1: inner}
    else:
        router = RS.SearchRouter({0: pol, 1: pol}, 0, searchers.get(0), frac=1.0, K=a.K, seed=a.seed0)
        routers = {0: router}
    RS.patch_capture()
    t0 = time.time()
    if a.opp == "mirror":
        ks = [(a.seed0 + g - 296100) % 10 for g in range(n)]
        dl, fl_ = [D[k]["cf"] for k in ks], [D[k]["flags"] for k in ks]
        cfg1 = {"tau": a.tau, "shield": False, "live": live, "legal": "mask", "strict": False}
        BH.run(arm, n, a.seed0, out, opp="model", opp_cfg=cfg1, decks1=dl, slots1=fl_, policy=router, n_envs=n,
               threads=1, device=a.device, levels="11", deck0=dl, slots0=fl_)
    else:
        D0 = D[0]
        fl = FR.flt_fl.FLBatch(FR.FL_ALIAS["general"], device=a.device, fixes=set(FR.V1_FIX.split(",")),
                               adapter="fl_seat2:FLSeat2", roundtrip=False, sample=False)
        FR.flt_harness.run(arm, n, a.seed0, out, fl, router, n_envs=n, threads=1, deck0=D0["cf"],
                           slots0=D0["flags"], fl_deck=D0["cf"], fl_flags=D0["flags"])
    assert RS.VREF and RS.VREF[-1].count == n, "main vector not captured"
    wall = time.time() - t0
    done = {"args": vars(a), "wall_s": round(wall, 1), "seats": {}}
    for s, S in searchers.items():
        with open(out / ("searches_s%d.jsonl" % s), "w") as f:
            for r in S.log:
                f.write(json.dumps(r) + "\n")
        st = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in S.stats.items()}
        done["seats"][str(s)] = {"leaf": leaves[s], "search": st, "router": routers[s].changed,
                                 "s_per_search": round(S.stats["wall"] / max(1, S.stats["searches"]), 4)}
    done["cuda_max_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2 ** 20) if torch.cuda.is_available() else 0
    (out / "vn_done.json").write_text(json.dumps(done))
    print("VN_RUN_DONE", out, json.dumps(done)[:600], flush=True)


if __name__ == "__main__":
    main()
