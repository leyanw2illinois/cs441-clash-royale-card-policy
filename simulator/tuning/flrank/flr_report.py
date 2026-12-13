"""flrank (2026-12-11): table of the round-robin (NEW file).

  python flr_report.py [--dir OUT/flrank] [--runs rr_general_spec2,rr_general_everlight,rr_spec2_everlight]
Writes DIR/summary.txt and DIR/summary.json.  CI = mean +- 1.96 SE over games (normal approximation).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flr_common as C                         # noqa: E402


def ci(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return [float("nan")] * 3
    m = float(x.mean())
    se = float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")
    return [m, m - 1.96 * se, m + 1.96 * se]


def side_stats(G, pol):
    S = []
    for g in G:
        k = g["seat_A"] if pol == g["A"] else 1 - g["seat_A"]
        S.append((g, g["seat"][str(k)], k))
    hogs = [h for _, s, _ in S for h in s["hogs"]]
    fh = [s["first_hog"] for _, s, _ in S if s["first_hog"] is not None]
    return {
        "plays_per_game": float(np.mean([s["n_plays"] for _, s, _ in S])),
        "dead_games_no_play": int(sum(1 for _, s, _ in S if s["n_plays"] == 0)),
        "leak_per_game": float(np.mean([s["leak"] for _, s, _ in S])),
        "leak_median": float(np.median([s["leak"] for _, s, _ in S])),
        "hog_plays_per_game": float(np.mean([s["n_hog_plays"] for _, s, _ in S])),
        "hog_units_tracked": len(hogs),
        "hog_reach_share": float(np.mean([h[2] for h in hogs])) if hogs else float("nan"),
        "games_with_hog": len(fh),
        "first_hog_mean_s": float(np.mean(fh)) if fh else float("nan"),
        "first_hog_median_s": float(np.median(fh)) if fh else float("nan"),
        "refused_per_game": float(np.mean([s["refused"] for _, s, _ in S])),
        "requests_per_game": float(np.mean([s["worker"]["requests"] for _, s, _ in S])),
        "decisions_per_game": float(np.mean([s["worker"]["decisions"] for _, s, _ in S])),
        "adapter_errors": int(sum(s["worker"]["n_errors"] for _, s, _ in S)),
        "crowns_per_game": float(np.mean([g["crowns"][k] for g, _, k in S])),
    }


def pair(d):
    G = [json.loads(l_) for l_ in open(d / "games.jsonl") if l_.strip()]
    G = sorted({g["seed"]: g for g in G}.values(), key=lambda g: g["seed"])
    A, B = G[0]["A"], G[0]["B"]
    sc_ = [g["score_A"] for g in G]
    out = {"A": A, "B": B, "n": len(G), "seeds": [G[0]["seed"], G[-1]["seed"]],
           "faults": sum(g["fault"] for g in G), "truncated": sum(g["truncated"] for g in G),
           "wins_A": sum(1 for s in sc_ if s == 1.0), "draws": sum(1 for s in sc_ if s == 0.5),
           "wins_B": sum(1 for s in sc_ if s == 0.0),
           "score_A": ci(sc_), "G_A": ci([g["G_A"] for g in G]),
           "score_A_seat0": ci([g["score_A"] for g in G if g["seat_A"] == 0]),
           "score_A_seat1": ci([g["score_A"] for g in G if g["seat_A"] == 1]),
           "len_mean_s": float(np.mean([g["t_end"] for g in G])), "len_median_s": float(np.median([g["t_end"] for g in G])),
           "overtime_share": float(np.mean([g["t_end"] > 180.0 for g in G])),
           "side": {A: side_stats(G, A), B: side_stats(G, B)}}
    out["ci_contains_half"] = bool(out["score_A"][1] <= 0.5 <= out["score_A"][2])
    return out


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--dir", default=str(C.OUT))
    ap.add_argument("--runs", default="rr_general_spec2,rr_general_everlight,rr_spec2_everlight")
    a = ap.parse_args()
    D = Path(a.dir)
    R = {}
    L = ["FirstLight round-robin in crforge (Hog 2.6 mirror plain, level 11, 1.0 s play delay, mask v2, abilities off,",
         "argmax, policy A in seat g % 2).  CI = 95 % normal approximation over games.  G = own - enemy tower HP / 1000",
         "+ 2 x crown difference, from A's side.  Hog reach = Hog unit seen in the seat's own observation, enemy tower HP sum",
         "lower when it disappears than when it appeared (rs3_run rule); first Hog = command time of the first Hog play.", ""]
    for r in a.runs.split(","):
        d = D / r
        if not (d / "games.jsonl").exists():
            L.append("%s: no games" % r)
            continue
        P = pair(d)
        R[r] = P
        A, B = P["A"], P["B"]
        L.append("== %s vs %s  (%d games, seeds %d-%d, faults %d, truncated %d)%s" % (
            A, B, P["n"], P["seeds"][0], P["seeds"][1], P["faults"], P["truncated"],
            "" if (d / "flr_done.json").is_file() else "  [INCOMPLETE]"))
        L.append("  score %s: %.3f [%.3f, %.3f]  (W/D/L %d/%d/%d)%s" % (
            A, *P["score_A"], P["wins_A"], P["draws"], P["wins_B"],
            "  -> inside the 95 % interval of 0.5" if P["ci_contains_half"] else ""))
        L.append("  score %s by seat: seat 0 %.3f, seat 1 %.3f" % (A, P["score_A_seat0"][0], P["score_A_seat1"][0]))
        L.append("  mean G (%s side): %+.3f [%+.3f, %+.3f]" % (A, *P["G_A"]))
        L.append("  game length: mean %.1f s, median %.1f s, overtime %.0f %%" % (P["len_mean_s"], P["len_median_s"],
                                                                                 100 * P["overtime_share"]))
        L.append("  %-10s %7s %6s %6s %6s %7s %8s %6s %9s %9s %7s %6s %5s" % (
            "side", "crowns", "plays", "dead", "leak", "leakmed", "Hogs/g", "units", "reach", "1st Hog", "median",
            "w/Hog", "ref"))
        for p_ in (A, B):
            S = P["side"][p_]
            L.append("  %-10s %7.2f %6.1f %6d %6.2f %7.2f %8.2f %6d %9.3f %9.1f %7.1f %6d %5.2f" % (
                p_, S["crowns_per_game"], S["plays_per_game"], S["dead_games_no_play"], S["leak_per_game"],
                S["leak_median"], S["hog_plays_per_game"], S["hog_units_tracked"], S["hog_reach_share"],
                S["first_hog_mean_s"], S["first_hog_median_s"], S["games_with_hog"], S["refused_per_game"]))
        L.append("")
    (D / "summary.txt").write_text("\n".join(L) + "\n")
    json.dump(R, open(D / "summary.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
