"""rs3 (2026-12-10): does the cheap clone (rs3_fast.clone_fast) reproduce the searches of the current one?  (NEW file)

  python rs3_fastchk.py [--n 24]   -> out/rs3/prof/fastchk.json, fastchk.txt

Re-runs the step-1 smoke T20 exactly (H20, fair, FL rollouts, 2 games, seeds 294205-294206, same searcher seed) with
rs3_search.clone_fl replaced by rs3_fast.clone_fast, stops after --n searches and compares them with the first --n
records of out/rs3/smoke/T20/searches.jsonl (made with the current clone): same candidates, same chosen action, same
candidate values (to 1e-6).  Also reports the search timing split (clone / FL / step / policy) of this run."""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rs3_run as RR            # noqa: E402
import rs3_search as R3         # noqa: E402
import rs3_fast as RF           # noqa: E402

OUT = HERE / "out" / "rs3" / "prof"
REF = HERE / "out" / "rs3" / "smoke" / "T20" / "searches.jsonl"
N = {"n": 24}


def finish(S):
    ref = [json.loads(x) for x in REF.read_text().splitlines()][:len(S.log)]
    same_c = sum(a["cands"] == b["cands"] for a, b in zip(S.log, ref))
    same_b = sum(a["best"] == b["best"] for a, b in zip(S.log, ref))
    same_v = sum(len(a["vals"]) == len(b["vals"]) and max(abs(x - y) for x, y in zip(a["vals"], b["vals"])) < 1e-6
                 for a, b in zip(S.log, ref))
    st = S.stats
    n = max(1, st["searches"])
    per = {k: round(st[k] / n, 3) for k in ("wall", "clone_s", "fl_s", "step_s", "pol_s", "fork_s") if k in st}
    tm = S.fl.timing()
    R = {"searches": len(S.log), "same_cands": same_c, "same_best": same_b, "same_vals": same_v, "per_search_s": per,
         "fl_roll": tm, "fl_err": st.get("fl_err", 0)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fastchk.json").write_text(json.dumps(R, indent=1))
    L = ["rs3 clone_fast check vs smoke T20 (current clone), first %d searches: same candidates %d, same chosen action %d, "
         "same values %d" % (len(S.log), same_c, same_b, same_v),
         "per search (s, this run, under the R20 load): %s; FL rollout %s; fl_err %s" % (per, tm, R["fl_err"])]
    (OUT / "fastchk.txt").write_text("\n".join(L) + "\n")
    print("RS3_FASTCHK_DONE\n" + "\n".join(L), flush=True)
    os._exit(0)


class ChkSearcher(R3.FLRollSearcher):
    def search(self, V, items):
        out = super().search(V, items)
        if len(self.log) >= N["n"]:
            finish(self)
        return out


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--n", type=int, default=24)
    a = p.parse_args()
    N["n"] = a.n
    R3.clone_fl = RF.clone_fast
    R3.FLRollSearcher = ChkSearcher
    sys.argv = ["rs3_run.py", "--name", "FCHK", "--mode", "fair", "--roll", "fl", "--H", "20", "--games", "2",
                "--seed0", "294205", "--outdir", str(OUT)]
    RR.main()
    print("games ended before --n searches", flush=True)


if __name__ == "__main__":
    main()
