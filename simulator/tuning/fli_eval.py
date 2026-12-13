"""fli (2026-12-09): evaluation of one card checkpoint (NEW file; flt_run.py / fli_run.py / bsd2_gate.py are run as is).

  python fli_eval.py --cand CK --dir OUT --seed_lo LO --seed_hi HI --ev_seed0 S --mirror_base B
                     [--fl_seed0 236000 --fl_games 192 --fl_chunk 64 --fl_lo 236000 --fl_hi 236191]
                     [--ev_games 64 --ev_chunk 32 --mirror_games 100 --decks 0,...,9 --par 3] [--skip fl,ev,mirror]

(1) vs FirstLight General: flt_gate.py's FL part exactly (flt_run.py --mode greedy, learner seat 0 Hog 2.6, FL v1 seat 1
    Hog 2.6, chunks of fl_chunk on seeds fl_seed0 ..), by default the flt gate seeds 236000-236191, so the numbers are
    paired with flt's reference gate (bs_p0 = pre_v3 + a zero board path: mean G -4.731, score 0.016).
(2) vs Everlight: fli_run.py --mode vs --teacher everlight (learner greedy as in (1), Everlight seat 1, Hog 2.6 mirror,
    plain forms as in the dev40 exhibition), ev_games on ev_seed0 ..
(3) 10-deck mirror vs pre_v3: bsd2_gate.py --reference (deck k on mirror_base + 200k, both seats).
Per game G = (own - enemy tower HP) / 1000 + 2 x crown difference; score = win 1 / draw 1/2.  Finished sub-runs are skipped
(each tool's own done marker), so a rerun resumes.  Writes OUT/eval.json; prints EVAL lines.  Exit 2 on a failed job.
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def games_of(d, fl_key="fl"):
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
        out[g["seed"]] = ((own - en) / 1000.0 + 2.0 * cd, 1.0 if w == 0 else (0.0 if w == 1 else 0.5), cd)
    return out


def summ(G):
    s = sorted(G)
    v = np.array([G[k][0] for k in s])
    return {"n": len(s), "mean_G": round(float(v.mean()), 4), "sd_G": round(float(v.std()), 4),
            "score": round(float(np.mean([G[k][1] for k in s])), 4),
            "crown_diff": round(float(np.mean([G[k][2] for k in s])), 4),
            "per_seed_G": {str(k): round(G[k][0], 4) for k in s}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cand", required=True)
    p.add_argument("--dir", required=True)
    p.add_argument("--seed_lo", type=int, required=True)
    p.add_argument("--seed_hi", type=int, required=True)
    p.add_argument("--fl_seed0", type=int, default=236000)
    p.add_argument("--fl_games", type=int, default=192)
    p.add_argument("--fl_chunk", type=int, default=64)
    p.add_argument("--fl_lo", type=int, default=236000)
    p.add_argument("--fl_hi", type=int, default=236191)
    p.add_argument("--ev_seed0", type=int, required=True)
    p.add_argument("--ev_games", type=int, default=64)
    p.add_argument("--ev_chunk", type=int, default=32)
    p.add_argument("--mirror_base", type=int, required=True)
    p.add_argument("--mirror_games", type=int, default=100)
    p.add_argument("--decks", default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--par", type=int, default=3)
    p.add_argument("--skip", default="")
    a = p.parse_args()
    skip = set(x for x in a.skip.split(",") if x)
    assert a.fl_lo <= a.fl_seed0 and a.fl_seed0 + a.fl_games - 1 <= a.fl_hi, "FL-General eval seeds outside range"
    assert a.seed_lo <= a.ev_seed0 and a.ev_seed0 + a.ev_games - 1 <= a.seed_hi, "Everlight eval seeds outside range"
    md = max(int(x) for x in a.decks.split(","))
    assert a.seed_lo <= a.mirror_base and a.mirror_base + 200 * md + a.mirror_games - 1 <= a.seed_hi, "mirror seeds outside range"
    D = Path(a.dir)
    (D / "logs").mkdir(parents=True, exist_ok=True)
    jobs = []
    if "fl" not in skip:
        for c0 in range(0, a.fl_games, a.fl_chunk):
            n = min(a.fl_chunk, a.fl_games - c0)
            nm = "gfl%03d" % (c0 // a.fl_chunk)
            jobs.append(([sys.executable, "-u", str(HERE / "flt_run.py"), "--name", nm, "--card", a.cand, "--fl", "general",
                          "--fl_adapter", "fl_seat2:FLSeat2", "--fl_fix", "mult,pend,events,cards,phase", "--deck0", "0",
                          "--mode", "greedy", "--games", str(n), "--seed0", str(a.fl_seed0 + c0), "--seed_lo", str(a.fl_lo),
                          "--seed_hi", str(a.fl_hi), "--envs", str(n), "--outdir", str(D / "fl")],
                         D / "logs" / (nm + ".log"), D / "fl" / (nm + "__fl") / "flt_done.json"))
    if "ev" not in skip:
        for c0 in range(0, a.ev_games, a.ev_chunk):
            n = min(a.ev_chunk, a.ev_games - c0)
            nm = "gev%03d" % (c0 // a.ev_chunk)
            jobs.append(([sys.executable, "-u", str(HERE / "fli_run.py"), "--name", nm, "--mode", "vs", "--teacher", "everlight",
                          "--deck", "0", "--plain", "--card", a.cand, "--games", str(n), "--seed0", str(a.ev_seed0 + c0),
                          "--seed_lo", str(a.seed_lo), "--seed_hi", str(a.seed_hi), "--envs", str(n), "--threads", "1",
                          "--outdir", str(D / "ev")], D / "logs" / (nm + ".log"), D / "ev" / (nm + "__fli") / "fli_done.json"))

    def go(j):
        if j[2].is_file():
            return 0
        with open(j[1], "a") as f:
            return subprocess.run(j[0], stdout=f, stderr=subprocess.STDOUT, cwd=str(HERE)).returncode

    mg = D / "mirror" / "gate.json"
    todo = [j for j in jobs if not j[2].is_file()]
    run_m = "mirror" not in skip and not mg.is_file()
    n_j = max(1, min(a.par - (1 if run_m else 0), len(todo))) if todo else 1
    mproc = None
    if run_m:
        mproc = subprocess.Popen([sys.executable, "-u", str(HERE / "bsd2_gate.py"), "--cand", a.cand, "--dir", str(D / "mirror"),
                                  "--decks", a.decks, "--games", str(a.mirror_games), "--seed_base", str(a.mirror_base),
                                  "--par", str(max(1, a.par - n_j) if todo else a.par), "--reference"],
                                 stdout=open(D / "logs" / "mirror.log", "a"), stderr=subprocess.STDOUT, cwd=str(HERE))
    with ThreadPoolExecutor(n_j) as ex:
        rcs = list(ex.map(go, jobs))
    mrc = mproc.wait() if mproc is not None else 0
    bad = [str(j[1].name) for j, rc in zip(jobs, rcs) if rc != 0]
    if bad or mrc != 0:
        print("EVAL_ERROR failed jobs", bad, "mirror rc", mrc, flush=True)
        sys.exit(2)
    out = {"cand": a.cand}
    if "fl" not in skip:
        FG = {}
        for d in sorted((D / "fl").glob("gfl*__fl")):
            FG.update(games_of(d))
        out["fl_general"] = summ(FG)
        r = out["fl_general"]
        print("EVAL", a.cand, "vs FL General: n %d | mean G %.3f (sd %.3f) | score %.3f | crown diff %+.3f" % (
            r["n"], r["mean_G"], r["sd_G"], r["score"], r["crown_diff"]), flush=True)
    if "ev" not in skip:
        EG = {}
        for d in sorted((D / "ev").glob("gev*__fli")):
            EG.update(games_of(d))
        out["everlight"] = summ(EG)
        r = out["everlight"]
        print("EVAL", a.cand, "vs Everlight: n %d | mean G %.3f (sd %.3f) | score %.3f | crown diff %+.3f" % (
            r["n"], r["mean_G"], r["sd_G"], r["score"], r["crown_diff"]), flush=True)
    if "mirror" not in skip:
        M = json.load(open(mg))
        out["mirror_mean"] = M["mean"]
        out["mirror_scores"] = {k: v["score"] for k, v in M["scores"].items()}
        print("EVAL", a.cand, "mirror vs pre_v3: mean %.4f |" % M["mean"],
              " ".join("%s:%.3f" % (k, v) for k, v in sorted(out["mirror_scores"].items(), key=lambda kv: int(kv[0]))), flush=True)
    (D / "eval.json").write_text(json.dumps(out))
    print("EVAL_DONE", a.cand, flush=True)


if __name__ == "__main__":
    main()
