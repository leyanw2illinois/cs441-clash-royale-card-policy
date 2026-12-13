"""fli (2026-12-09): one summary table over the evaluated checkpoints (NEW file).

  python fli_summary.py --evals OUT/eval  --cands pre_v3,fli_a,fli_b [--fl_ref out/flt/full/gate/bs_p0/gate.json]

Paired differences (same seeds): vs FL General against flt's reference gate (bs_p0 = pre_v3 with a zero board path, seeds
236000-236191) when --fl_ref is given and its seeds match, else against the pre_v3 row; vs Everlight against the pre_v3 row.
95 % CI = mean +- 1.96 SE over seeds.  Mirror = bsd2_gate mean over 10 decks vs pre_v3 (0.5 = equal).
"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def paired(a, b):
    k = sorted(set(a) & set(b))
    if len(k) < 2:
        return None
    d = np.array([a[s] - b[s] for s in k])
    se = d.std(ddof=1) / np.sqrt(len(d))
    return "%+.3f [%+.3f, %+.3f] n%d" % (d.mean(), d.mean() - 1.96 * se, d.mean() + 1.96 * se, len(d))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--evals", required=True)
    p.add_argument("--cands", required=True)
    p.add_argument("--fl_ref", default="")
    a = p.parse_args()
    E = {}
    for c in a.cands.split(","):
        f = Path(a.evals) / c / "eval.json"
        if f.is_file():
            E[c] = json.loads(f.read_text())
    flref = None
    if a.fl_ref and Path(a.fl_ref).is_file():
        R = json.loads(Path(a.fl_ref).read_text())
        flref = (R["cand"], {k: float(v) for k, v in R["per_seed_G"].items()}, R.get("fl_mean_G"), R.get("fl_score"))
    base = E.get("pre_v3", {})
    print("FLI_SUMMARY  (G = tower-HP diff / 1000 + 2 x crown diff, per game; score = win 1 / draw 1/2)")
    if flref:
        print("  flt reference gate %s vs FL General: mean G %.3f, score %.3f (seeds 236000-236191)" % (flref[0], flref[2], flref[3]))
    hdr = "| cand | FL-General mean G | score | dG vs %s [95%% CI] | Everlight mean G | score | dG vs pre_v3 [95%% CI] | mirror vs pre_v3 | FL val card / cell1 | human val card |" % (
        flref[0] if flref else "pre_v3")
    print(hdr)
    print("|" + "---|" * (hdr.count("|") - 1))
    for c, e in E.items():
        fg, ev = e.get("fl_general"), e.get("everlight")
        fl_s = ("%.3f" % fg["mean_G"], "%.3f" % fg["score"]) if fg else ("-", "-")
        if fg and flref:
            d1 = paired({k: float(v) for k, v in fg["per_seed_G"].items()}, flref[1])
        elif fg and base.get("fl_general") and c != "pre_v3":
            d1 = paired({k: float(v) for k, v in fg["per_seed_G"].items()},
                        {k: float(v) for k, v in base["fl_general"]["per_seed_G"].items()})
        else:
            d1 = None
        ev_s = ("%.3f" % ev["mean_G"], "%.3f" % ev["score"]) if ev else ("-", "-")
        d2 = None
        if ev and base.get("everlight") and c != "pre_v3":
            d2 = paired({k: float(v) for k, v in ev["per_seed_G"].items()},
                        {k: float(v) for k, v in base["everlight"]["per_seed_G"].items()})
        tj = HERE / "out" / "fli" / (c + "_train.json")
        tv = "-"
        hv = "-"
        if tj.is_file():
            cu = json.loads(tj.read_text())["curve"]
            tv = "%.3f / %.3f (pre %.3f / %.3f)" % (cu[-1]["fl_val"]["card"], cu[-1]["fl_val"]["cell1"],
                                                    cu[0]["fl_val"]["card"], cu[0]["fl_val"]["cell1"])
            hv = "%.3f (pre %.3f)" % (cu[-1]["human_val"]["card"], cu[0]["human_val"]["card"])
        mm = "%.4f" % e["mirror_mean"] if "mirror_mean" in e else ("0.5 (itself)" if c == "pre_v3" else "-")
        print("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (c, fl_s[0], fl_s[1], d1 or "-", ev_s[0], ev_s[1],
                                                                    d2 or "-", mm, tv, hv))


if __name__ == "__main__":
    main()
