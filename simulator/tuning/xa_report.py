"""xa (2026-12-09): paired report of flt_gate runs vs xi_r1's own gate games (same seeds).  NEW file.

  python xa_report.py --ref out/xi/full/gate/xi_r1 --runs NAME=DIR,NAME=DIR,... [--pick NAME,NAME,...] [--json OUT]

Mirror: unit = (deck, seed) mean learner score over both seats (xi_decide.mirror_units); paired d = cand - ref over the
common units, SE over units.  FL General: per-seed G (gate.json per_seed_G), paired dG over common seeds; score from the
gate's games.  Also per-deck mirror, bridge share and Hogs / game in the FL games (xi_decide.fl_stats).
--pick: prints "XA_PICK NAME": among the named runs whose FL dG >= -1.96 SE, the largest mirror paired d (if none
qualifies, the largest mirror d).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xi_decide as XD          # noqa: E402  (read-only use of its helpers)


def fl_scores(gdir):
    out = {}
    for f in sorted((Path(gdir) / "fl").glob("gfl*__fl/games.jsonl")):
        for line in open(f):
            g = json.loads(line)
            if g.get("fault"):
                continue
            out[int(g["seed"])] = XD.score_of(g, 0)
    return out


def paired(ref, cand):
    ks = sorted(set(ref) & set(cand))
    if len(ks) < 2:
        return {"n": len(ks), "d": None, "se": None}
    d = np.array([cand[k] - ref[k] for k in ks], dtype=np.float64)
    return {"n": len(ks), "d": round(float(d.mean()), 4), "se": round(float(d.std(ddof=1) / np.sqrt(len(d))), 4)}


def stats(gdir):
    units, decks = XD.mirror_units(gdir)
    G, st = XD.fl_stats(gdir)
    return units, decks, G, st, fl_scores(gdir)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", default=str(HERE / "out" / "xi" / "full" / "gate" / "xi_r1"))
    p.add_argument("--runs", required=True)
    p.add_argument("--pick", default="")
    p.add_argument("--json", default="")
    a = p.parse_args()
    ru, rd, rG, rst, rS = stats(a.ref)
    rows = {}
    print("| run | mirror vs pre_v3 (n units) | d vs xi_r1 (SE) | FL G (n) | dG vs xi_r1 (SE) | FL score | d score (SE) | bridge | Hogs/g | plays/g | per deck |")
    print("|---" * 11 + "|")
    for item in a.runs.split(","):
        nm, d = item.split("=", 1)
        if not (Path(d) / "gate.json").is_file():
            print("| %s | (no gate.json) |" % nm)
            continue
        u, dk, G, st, S = stats(d)
        dm = paired({k: v for k, v in ru.items()}, u)
        dG = paired(rG, G)
        dS = paired(rS, S)
        mm = float(np.mean(list(u.values()))) if u else float("nan")
        rows[nm] = {"dir": d, "mirror": round(mm, 4), "n_units": len(u), "d_mirror": dm, "fl_G": st["fl_mean_G"], "fl_n": len(G),
                    "dG": dG, "fl_score": st["fl_score"], "d_score": dS, "bridge": st.get("bridge_share"),
                    "hogs": st.get("hogs_per_game"), "plays": st.get("plays_per_game"), "per_deck": dk}
        f = lambda x: "-" if x["d"] is None else "%+.4f (%.4f)" % (x["d"], x["se"])
        print("| %s | %.4f (%d) | %s | %.3f (%d) | %s | %.3f | %s | %s | %s | %s | %s |" % (
            nm, mm, len(u), f(dm), st["fl_mean_G"], len(G), f(dG), st["fl_score"], f(dS), st.get("bridge_share"),
            st.get("hogs_per_game"), st.get("plays_per_game"), " ".join("%d:%.2f" % (k, v) for k, v in dk.items())), flush=True)
    # the reference restricted to each run's seeds is implicit in the paired d; print xi_r1's own full numbers too
    print("REF xi_r1 full gate: mirror %.4f (%d units) FL G %.3f score %.3f bridge %s Hogs/g %s per deck %s" % (
        float(np.mean(list(ru.values()))), len(ru), rst["fl_mean_G"], rst["fl_score"], rst.get("bridge_share"),
        rst.get("hogs_per_game"), " ".join("%d:%.2f" % (k, v) for k, v in rd.items())), flush=True)
    if a.pick:
        c = [n for n in a.pick.split(",") if n in rows and rows[n]["d_mirror"]["d"] is not None]
        ok = [n for n in c if rows[n]["dG"]["d"] is not None and rows[n]["dG"]["d"] >= -1.96 * rows[n]["dG"]["se"]]
        pool = ok or c
        if pool:
            best = max(pool, key=lambda n: rows[n]["d_mirror"]["d"])
            print("XA_PICK", best, "(FL-ok: %s)" % ",".join(ok), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
