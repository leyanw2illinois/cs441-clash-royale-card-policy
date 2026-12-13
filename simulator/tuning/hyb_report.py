"""hyb (2026-12-11): tables for the hybrid-controller experiment (NEW file). Reads out/hyb/runs/*/games.jsonl
(hyb_harness records, agent frame) -> out/hyb/hyb_summary.txt / .json.
Run names: <agent>_gen (FL General, 236000-236191, seat 0), <agent>_mir_s0 / _mir_s1 (xi_r1, 299500-299599, agent seat
0 / 1), A2_* (rule D2), c_<agent>_gen (confirmation, 8102200-8102399). G = (own - enemy tower HP) / 1000 + 2 x crown
difference (flt_gate / si_train.game_returns); score win 1 / draw 1/2. CIs: mean +- 1.96 sd / sqrt(n) (paired: of the
per-game differences on the same (seed, seat))."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE / "out" / "hyb" / "runs"
COST = {"hog-rider": 4, "musketeer": 4, "cannon": 3, "ice-golem": 2, "ice-spirit": 1, "skeletons": 1, "fireball": 4,
        "the-log": 2}
EN = ("enemy_left_hp", "enemy_right_hp", "enemy_king_hp")
OW = ("own_left_hp", "own_right_hp", "own_king_hp")


def load(name):
    """runs/NAME, or the chunks runs/NAME_c0, _c1, ... (all must be done)."""
    dirs = [R / name] if (R / name).is_dir() else sorted(R.glob(name + "_c[0-9]"))
    if not dirs or not all((d / "hyb_done.json").is_file() for d in dirs):
        return None
    out = {}
    for line in (l for d in dirs for l in open(d / "games.jsonl")):
        g = json.loads(line)
        if g.get("fault"):
            continue
        out[(g["seed"], g["agent_seat"])] = g
    return out


def per_game(g):
    te, tm = g["towers_end"], g["towers_max"]
    own = sum(max(0, te[k]) for k in OW)
    en = sum(max(0, te[k]) for k in EN)
    G = (own - en) / 1000.0 + 2.0 * (g["crowns_for"] - g["crowns_against"])
    dealt = sum(tm[k.replace("_hp", "_max_hp")] - max(0, te[k]) for k in EN)
    taken = sum(tm[k.replace("_hp", "_max_hp")] - max(0, te[k]) for k in OW)
    m = g["mode"]
    pl = g["plays"]
    nd = sum(1 for p in pl if p[5] == "D")
    ons = m["onsets"]
    pre = []
    for t0, el in ons:
        sp = [p for p in pl if p[5] == "A" and t0 - 2.0 <= p[0] < t0]
        pre.append(sum(COST.get(p[1], 3) for p in sp))
    hogs = g["hogs"]
    return {"G": G, "score": g["result"], "dealt": dealt / 1000.0, "taken": taken / 1000.0, "plays": len(pl),
            "plays_D": nd, "plays_fl": sum(1 for p in pl if p[4] == "fl"), "leak": g["leak"],
            "def_share": m["def_ticks"] / max(1, m["def_ticks"] + m["att_ticks"]),
            "hogs": len(hogs), "hogs_reach": sum(h[2] for h in hogs),
            "onsets": len(ons), "pre_n": sum(1 for x in pre if x > 0), "pre_el": float(sum(pre)),
            "el_onset": [o[1] for o in ons], "dropped": m["dropped"], "fl_sup": m["fl_sup"], "our_sup": m["our_sup"],
            "clash": m.get("clash", 0), "dec": m["dec"], "crowns_for": g["crowns_for"],
            "crowns_against": g["crowns_against"], "t_end": g["t_end"], "n_fl_err": g.get("n_fl_err", 0)}


def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()) if len(x) else float("nan"), float("nan")
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


def summarize(D, base=None):
    P = {k: per_game(g) for k, g in D.items()}
    v = list(P.values())
    S = {"n": len(v)}
    S["score"], S["score_ci"] = ci([p["score"] for p in v])
    S["G"], S["G_ci"] = ci([p["G"] for p in v])
    if base is not None:
        Pb = {k: per_game(g) for k, g in base.items()}
        ks = sorted(set(P) & set(Pb))
        S["dG"], S["dG_ci"] = ci([P[k]["G"] - Pb[k]["G"] for k in ks])
        S["dscore"], S["dscore_ci"] = ci([P[k]["score"] - Pb[k]["score"] for k in ks])
        S["n_pair"] = len(ks)
    for q in ("dealt", "taken", "plays", "leak", "hogs", "def_share", "dropped", "fl_sup", "our_sup", "clash",
              "crowns_for", "crowns_against", "n_fl_err"):
        S[q] = float(np.mean([p[q] for p in v]))
    nh = sum(p["hogs"] for p in v)
    S["hog_reach"] = sum(p["hogs_reach"] for p in v) / max(1, nh)
    npl = sum(p["plays"] for p in v)
    S["plays_D_share"] = sum(p["plays_D"] for p in v) / max(1, npl)
    S["plays_fl_share"] = sum(p["plays_fl"] for p in v) / max(1, npl)
    dec = {k: sum(p["dec"][k] for p in v) for k in ("ours_D", "ours_A", "fl_D", "fl_A")}
    S["dec"] = dec
    no = sum(p["onsets"] for p in v)
    S["onsets"] = no / max(1, len(v))
    S["pre_share"] = sum(p["pre_n"] for p in v) / max(1, no)
    S["pre_el"] = sum(p["pre_el"] for p in v) / max(1, no)
    eo = [e for p in v for e in p["el_onset"]]
    S["el_onset"] = float(np.mean(eo)) if eo else float("nan")
    S["el_onset_lt3"] = float(np.mean([e < 3 for e in eo])) if eo else float("nan")
    return S


def merge(*ds):
    out = {}
    for d in ds:
        if d is None:
            return None
        out.update(d)
    return out


def main():
    agents = ["X", "F", "A", "B", "A2"]
    gen = {a: load(a + "_gen") for a in agents}
    mir = {a: merge(load(a + "_mir_s0"), load(a + "_mir_s1")) for a in agents}
    conf = {a: load("c_" + a + "_gen") for a in ("X", "F", "A")}
    res = {"gen": {}, "mir": {}, "conf": {}}
    L = ["hyb results (hyb_report.py). Agents: X ours both modes, F FL spec2 both modes, A FL defends / ours attacks,",
         "B FL attacks / ours defends, A2 = A with rule D2 (sensitivity). Mode rule: out/hyb/mode_rule.txt.", ""]

    def table(title, DD, base):
        L.append(title)
        L.append("%-3s %4s %16s %16s %20s %6s %6s %5s %6s %6s %5s | %5s %5s %5s | %s" % (
            "ag", "n", "score [95% CI]", "mean G [CI]", "paired dG vs X [CI]", "dealt", "taken", "hogs", "reach",
            "plays", "leak", "defT", "playD", "plFL", "decisions ours_D/ours_A/fl_D/fl_A"))
        for a, D in DD.items():
            if D is None:
                continue
            S = summarize(D, base if (base is not None and a != "X") else None)
            res[title.split()[0]][a] = S
            L.append("%-3s %4d %7.3f +-%.3f %7.3f +-%.3f %20s %6.2f %6.2f %5.2f %6.3f %6.1f %5.2f | %5.2f %5.2f %5.2f | %s" % (
                a, S["n"], S["score"], S["score_ci"], S["G"], S["G_ci"],
                ("%+.3f +-%.3f" % (S["dG"], S["dG_ci"])) if "dG" in S else "-", S["dealt"], S["taken"], S["hogs"],
                S["hog_reach"], S["plays"], S["leak"], S["def_share"], S["plays_D_share"], S["plays_fl_share"],
                "/".join(str(S["dec"][k]) for k in ("ours_D", "ours_A", "fl_D", "fl_A"))))
        L.append("  conflicts per agent: onsets/game, share of onsets with an attack-mode play in the 2 s before, elixir spent")
        L.append("  there per onset, elixir at onset (mean, share < 3), dropped our commands/game, FL plays suppressed/game,")
        L.append("  our would-be plays suppressed/game, clashes")
        for a in DD:
            S = res[title.split()[0]].get(a)
            if S is None:
                continue
            L.append("  %-3s onsets %.1f pre %.3f pre_el %.2f el_onset %.2f (<3 %.3f) dropped %.2f fl_sup %.2f our_sup %.2f clash %.2f fl_err %.2f" % (
                a, S["onsets"], S["pre_share"], S["pre_el"], S["el_onset"], S["el_onset_lt3"], S["dropped"], S["fl_sup"],
                S["our_sup"], S["clash"], S["n_fl_err"]))
        L.append("")
    table("gen vs FL General, seeds 236000-236191, agent seat 0 (dealt / taken: tower HP / 1000)", gen, gen["X"])
    table("mir vs xi_r1 (Hog mirror), seeds 299500-299599, both seats (200 games / agent)", mir, mir["X"])
    if any(v is not None for v in conf.values()):
        table("conf CONFIRMATION vs FL General, seeds 8102200-8102399, seat 0", conf, conf["X"])
    # pre-registered dev rule for A
    g, m = res["gen"].get("A"), res["mir"].get("A")
    if g is not None and m is not None and "dG" in g:
        c1 = g["dG"] - g["dG_ci"] > 0
        c2 = m["score"] - m["score_ci"] > 0.5
        L.append("PRE-REGISTERED DEV RULE for A: paired dG(A-X) vs General %+.3f [%+.3f, %+.3f] CI excludes 0 above: %s;"
                 % (g["dG"], g["dG"] - g["dG_ci"], g["dG"] + g["dG_ci"], c1))
        L.append("  score vs xi_r1 %.3f [%.3f, %.3f] CI above 0.5: %s  ->  DEV %s"
                 % (m["score"], m["score"] - m["score_ci"], m["score"] + m["score_ci"], c2, "PASS" if (c1 and c2) else "FAIL"))
        res["dev_pass"] = bool(c1 and c2)
    c = res["conf"].get("A")
    if c is not None and "dG" in c:
        L.append("CONFIRMATION (primary): paired dG(A-X) vs General %+.3f [%+.3f, %+.3f] -> %s" % (
            c["dG"], c["dG"] - c["dG_ci"], c["dG"] + c["dG_ci"], "CONFIRMED" if c["dG"] - c["dG_ci"] > 0 else "NOT CONFIRMED"))
    txt = "\n".join(L) + "\n"
    (HERE / "out" / "hyb" / "hyb_summary.txt").write_text(txt)
    json.dump(res, open(HERE / "out" / "hyb" / "hyb_summary.json", "w"), indent=1)
    print(txt)


if __name__ == "__main__":
    main()
