"""flt gate (2026-12-09): (1) candidate vs FirstLight, (2) bsd2_gate.py's 10-deck mirror vs pre_v3.

  python flt_gate.py --cand CK --dir OUT --seed_lo LO --seed_hi HI --fl_seed0 S --fl_games N --mirror_base B
                     [--mirror_games 100 --decks 0,...,9 --fl general --par 6 --chunk 50]
                     [--reference | --ref ACCEPTED/gate.json]

(1) flt_run.py --mode greedy, learner seat 0 with Hog 2.6, FL seat 1 (Hog 2.6), seeds fl_seed0 .. +N-1 (same seeds for
    every candidate: paired).  Per game G = (own - enemy tower HP) / 1000 + 2 x crown difference (si_train.game_returns,
    the training return), score = win 1 / draw 1/2.  "score vs FL" = mean G.
(2) bsd2_gate.py --reference, run concurrently with (1) (same jobs, scoring and seeds layout as bsd2: deck k on seeds mirror_base + 200k, both seats).
Decision (not --reference): ACCEPT iff  mean G(cand) >= mean G(accepted) - fl_margin  AND  mirror mean >= mirror_floor
(default 0.50).  Prints GATE lines and GATE_DECISION ACCEPT|REJECT <reason>; writes OUT/gate.json.  Sub-runs that already
finished are skipped (resumable).  Exit 2 on a failed job.
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EPS = 1e-9


def fl_games(d):
    out = {}
    for line in open(Path(d) / "games.jsonl"):
        g = json.loads(line)
        if g.get("fault"):
            continue
        te = g["towers_end"]
        own = te["own_left_hp"] + te["own_right_hp"] + te["own_king_hp"]
        en = te["enemy_left_hp"] + te["enemy_right_hp"] + te["enemy_king_hp"]
        cd = g["crowns_for"] - g["crowns_against"]
        w = g["winner"]
        out[g["seed"]] = ((own - en) / 1000.0 + 2.0 * cd, 1.0 if w == 0 else (0.0 if w == 1 else 0.5), cd,
                          g["fl"]["leak"], g["fl"]["hog_share"], len(g["plays"]))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cand", required=True)
    p.add_argument("--dir", required=True)
    p.add_argument("--seed_lo", type=int, required=True)
    p.add_argument("--seed_hi", type=int, required=True)
    p.add_argument("--fl", default="general")
    p.add_argument("--fl_adapter", default="fl_seat2:FLSeat2")
    p.add_argument("--fl_fix", default="mult,pend,events,cards,phase")
    p.add_argument("--fl_seed0", type=int, required=True)
    p.add_argument("--fl_games", type=int, default=200)
    p.add_argument("--chunk", type=int, default=50)
    p.add_argument("--mirror_base", type=int, required=True)
    p.add_argument("--mirror_games", type=int, default=100)
    p.add_argument("--decks", default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--par", type=int, default=6)
    p.add_argument("--reference", action="store_true")
    p.add_argument("--ref", default="")
    p.add_argument("--fl_margin", type=float, default=0.0)
    p.add_argument("--mirror_floor", type=float, default=0.50)
    a = p.parse_args()
    nd = len(a.decks.split(","))
    assert a.seed_lo <= a.fl_seed0 and a.fl_seed0 + a.fl_games - 1 <= a.seed_hi, "fl gate seeds outside range"
    assert a.seed_lo <= a.mirror_base and a.mirror_base + 200 * (max(int(x) for x in a.decks.split(","))) + a.mirror_games - 1 <= a.seed_hi, \
        "mirror gate seeds outside range"
    assert a.mirror_games <= 200
    D = Path(a.dir)
    (D / "logs").mkdir(parents=True, exist_ok=True)
    jobs = []
    for c0 in range(0, a.fl_games, a.chunk):
        n = min(a.chunk, a.fl_games - c0)
        nm = "gfl%03d" % (c0 // a.chunk)
        cmd = [sys.executable, "-u", str(HERE / "flt_run.py"), "--name", nm, "--card", a.cand, "--fl", a.fl,
               "--fl_adapter", a.fl_adapter, "--fl_fix", a.fl_fix, "--deck0", "0", "--mode", "greedy", "--games", str(n),
               "--seed0", str(a.fl_seed0 + c0), "--seed_lo", str(a.seed_lo), "--seed_hi", str(a.seed_hi),
               "--envs", str(n), "--outdir", str(D / "fl")]
        jobs.append((cmd, D / "logs" / (nm + ".log")))

    def go(j):
        with open(j[1], "a") as f:
            return subprocess.run(j[0], stdout=f, stderr=subprocess.STDOUT, cwd=str(HERE)).returncode

    # the mirror part (bsd2_gate.py --reference) runs at the same time with the slots the fl chunks leave free
    mg = D / "mirror" / "gate.json"
    todo = [j for j in jobs if not (D / "fl" / (j[0][j[0].index("--name") + 1] + "__fl") / "flt_done.json").is_file()]
    n_fl = min(a.par - 1, len(todo)) if todo else 0
    mproc = None
    if not mg.is_file():
        mproc = subprocess.Popen([sys.executable, "-u", str(HERE / "bsd2_gate.py"), "--cand", a.cand, "--dir", str(D / "mirror"),
                                  "--decks", a.decks, "--games", str(a.mirror_games), "--seed_base", str(a.mirror_base),
                                  "--par", str(max(1, a.par - n_fl)), "--reference"], stdout=open(D / "logs" / "mirror.log", "a"),
                                 stderr=subprocess.STDOUT, cwd=str(HERE))
    with ThreadPoolExecutor(max(1, n_fl)) as ex:
        rcs = list(ex.map(go, jobs))
    mrc = mproc.wait() if mproc is not None else 0
    bad = [str(j[1].name) for j, rc in zip(jobs, rcs) if rc != 0]
    if bad:
        print("GATE_ERROR failed fl jobs", bad, flush=True)
        sys.exit(2)
    FG = {}
    for d in sorted((D / "fl").glob("gfl*__fl")):
        FG.update(fl_games(d))
    if not FG:
        print("GATE_ERROR no fl games", flush=True)
        sys.exit(2)
    # mirror part: bsd2_gate.py --reference (writes D/mirror/gate.json; its sub-runs skip when done)
    if mrc != 0 or not mg.is_file():
        print("GATE_ERROR mirror gate failed rc", mrc, flush=True)
        sys.exit(2)
    M = json.load(open(mg))
    seeds = sorted(FG)
    Gv = np.array([FG[s][0] for s in seeds])
    out = {"cand": a.cand, "fl": a.fl, "fl_seed0": a.fl_seed0, "fl_games": len(seeds),
           "fl_mean_G": round(float(Gv.mean()), 4), "fl_sd_G": round(float(Gv.std()), 4),
           "fl_score": round(float(np.mean([FG[s][1] for s in seeds])), 4),
           "fl_crown_diff": round(float(np.mean([FG[s][2] for s in seeds])), 4),
           "fl_leak": round(float(np.mean([FG[s][3] for s in seeds])), 3),
           "fl_hog_share": round(float(np.mean([FG[s][4] for s in seeds])), 4),
           "per_seed_G": {str(s): round(FG[s][0], 4) for s in seeds},
           "mirror_mean": M["mean"], "mirror_scores": {k: v["score"] for k, v in M["scores"].items()}}
    print("GATE", a.cand, "vs FL %s: n %d | mean G %.3f (sd %.3f) | score %.3f | crown diff %+.3f | FL leak %.2f | FL hog %.3f" % (
        a.fl, len(seeds), out["fl_mean_G"], out["fl_sd_G"], out["fl_score"], out["fl_crown_diff"], out["fl_leak"],
        out["fl_hog_share"]), flush=True)
    print("GATE", a.cand, "mirror vs pre_v3: mean %.4f |" % M["mean"],
          " ".join("%s:%.3f" % (k, v) for k, v in sorted(out["mirror_scores"].items(), key=lambda kv: int(kv[0]))), flush=True)
    if not a.reference:
        R = json.load(open(a.ref))
        common = [s for s in seeds if str(s) in R["per_seed_G"]]
        dG = np.array([FG[s][0] - R["per_seed_G"][str(s)] for s in common])
        se = float(dG.std(ddof=1) / np.sqrt(len(dG))) if len(dG) > 1 else float("nan")
        mean_ref = float(np.mean([R["per_seed_G"][str(s)] for s in common]))
        mean_c = float(np.mean([FG[s][0] for s in common]))
        ok_fl = mean_c >= mean_ref - a.fl_margin - EPS
        ok_m = M["mean"] >= a.mirror_floor - EPS
        why = []
        if not ok_fl:
            why.append("(fl) mean G %.3f < accepted %.3f - %.2f" % (mean_c, mean_ref, a.fl_margin))
        if not ok_m:
            why.append("(mirror) mean %.4f < %.2f" % (M["mean"], a.mirror_floor))
        dec = "REJECT" if why else "ACCEPT"
        reason = "; ".join(why) if why else "fl mean G %.3f >= %.3f, mirror %.4f >= %.2f" % (mean_c, mean_ref - a.fl_margin, M["mean"], a.mirror_floor)
        out.update({"ref": R["cand"], "paired_n": len(common), "paired_dG": round(float(dG.mean()), 4), "paired_se": round(se, 4),
                    "decision": dec, "reason": reason})
        print("GATE paired vs accepted %s: n %d | dG %+.3f +- %.3f (95%% CI %+.3f, %+.3f)" % (
            R["cand"], len(common), dG.mean(), se, dG.mean() - 1.96 * se, dG.mean() + 1.96 * se), flush=True)
        print("GATE_DECISION", dec, reason, flush=True)
    (D / "gate.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
