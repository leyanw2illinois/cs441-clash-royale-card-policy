"""rs2 (2026-12-09): report.  python rs2_report.py [OUTDIR]
Arms are run-name prefixes in OUTDIR (runs <arm>.s0 / <arm>.s1 for mirror, <arm>.c0 / <arm>.c1 ... for fl chunks).
Learner perspective everywhere (seat-1 learner: score 1 - s, G sign flipped, rows y -> 31 - y).
G = (own - enemy tower HP) / 1000 + 2 x crown diff.  Paired differences over seeds (mirror unit = seed, mean of the two
seats), 95 % CI = d +- 1.96 SE.  Also s / searched decision, override rate (search changed the policy's play: other
card / cell or WAIT), WAIT rate, bridge share (non-spell plays at own rows 16-18), Hogs / game, median first-Hog time."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SPELLS = {"fireball", "the-log", "zap", "arrows", "poison", "rocket", "lightning", "earthquake", "giant-snowball",
          "barbarian-barrel", "tornado", "freeze", "rage", "graveyard", "goblin-barrel", "royal-delivery", "void",
          "goblin-curse", "vines", "clone", "mirror", "heal"}
D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "out" / "rs2"
ARMS = [("M1off", "mirror: xi_r1 vs xi_r1 (no search)"), ("M1", "mirror: xi_r1+search vs xi_r1"),
        ("M2off", "mirror: xi_r1 vs pre_v3 (no search)"), ("M2", "mirror: xi_r1+search vs pre_v3"),
        ("F1", "FL: xi_r1 (no search)"), ("F2", "FL: xi_r1+search, rollout opp xi_r1"),
        ("F3", "FL: xi_r1+search, rollout opp fli_ge"), ("F4", "FL: F3 with H20")]
CMP = [("M1", "M1off"), ("M2", "M2off"), ("F2", "F1"), ("F3", "F1"), ("F3", "F2"), ("F4", "F3")]


def arm(name):
    per = defaultdict(list)
    plays = nonspell = bridge = games = hogs = 0
    fh, ch, srch, wall = [], defaultdict(int), 0, 0.0
    for d in sorted(D.glob(name + ".*")):
        if not (d / "rs_done.json").is_file():
            continue
        J = json.load(open(d / "rs_done.json"))
        seat = J["learner_seat"]
        for k, v in J["router"].items():
            ch[k] += v
        if J.get("search", {}).get("searches"):
            srch += J["search"]["searches"]; wall += J["search"]["wall"]
        for line in open(d / "games.jsonl"):
            g = json.loads(line)
            if g.get("fault"):
                continue
            games += 1
            te = g["towers_end"]
            G = (te["own_left_hp"] + te["own_right_hp"] + te["own_king_hp"] - te["enemy_left_hp"] - te["enemy_right_hp"]
                 - te["enemy_king_hp"]) / 1000.0 + 2.0 * (g["crowns_for"] - g["crowns_against"])
            w = g["winner"]
            s = 1.0 if w == 0 else (0.0 if w == 1 else 0.5)
            if seat == 1:
                G, s = -G, 1.0 - s
            per[int(g["seed"])].append((s, G))
            pls = g["opp_plays"] if seat == 1 else g["plays"]
            plays += len(pls)
            ts = []
            for p in pls:
                y = 31 - p[3] if seat == 1 else p[3]
                if p[1] not in SPELLS:
                    nonspell += 1
                    bridge += 16 <= y <= 18
                if p[1] == "hog-rider":
                    ts.append(p[0])
            hogs += len(ts)
            if ts:
                fh.append(min(ts))
    if not games:
        return None
    U = {k: (float(np.mean([x[0] for x in v])), float(np.mean([x[1] for x in v]))) for k, v in per.items()}
    sr = max(1, ch.get("searched", 0))
    return {"games": games, "seeds": len(U), "score": float(np.mean([u[0] for u in U.values()])),
            "G": float(np.mean([u[1] for u in U.values()])), "U": U,
            "s_search": (wall / srch) if srch else None, "override": (ch.get("other_play", 0) + ch.get("wait", 0)) / sr if srch else None,
            "wait": ch.get("wait", 0) / sr if srch else None, "searched_per_game": ch.get("searched", 0) / games,
            "bridge": bridge / max(1, nonspell), "hogs": hogs / games, "first_hog": float(np.median(fh)) if fh else None,
            "plays": plays / games}


def paired(a, b, i):
    ks = sorted(set(a["U"]) & set(b["U"]))
    d = np.array([a["U"][k][i] - b["U"][k][i] for k in ks])
    if len(d) < 2:
        return "-"
    se = d.std(ddof=1) / np.sqrt(len(d))
    return "%+.3f [%+.3f, %+.3f] n%d" % (d.mean(), d.mean() - 1.96 * se, d.mean() + 1.96 * se, len(d))


def main():
    R = {a: arm(a) for a, _ in ARMS}
    f = lambda x, p="%.3f": "-" if x is None else p % x
    print("| arm | games | score | G | s/search | override | WAIT | searched/g | plays/g | bridge | Hogs/g | 1st Hog s |")
    print("|---" * 12 + "|")
    for a, desc in ARMS:
        r = R[a]
        if r is None:
            continue
        print("| %s %s | %d | %.3f | %.3f | %s | %s | %s | %.1f | %.1f | %.3f | %.2f | %s |" % (
            a, desc, r["games"], r["score"], r["G"], f(r["s_search"]), f(r["override"]), f(r["wait"]),
            r["searched_per_game"], r["plays"], r["bridge"], r["hogs"], f(r["first_hog"], "%.1f")), flush=True)
    for x, y in CMP:
        if R.get(x) and R.get(y):
            print("PAIRED %s - %s: score %s | G %s" % (x, y, paired(R[x], R[y], 0), paired(R[x], R[y], 1)), flush=True)
    (D / "report.json").write_text(json.dumps({a: {k: v for k, v in (R[a] or {}).items() if k != "U"} for a, _ in ARMS}, indent=1))


if __name__ == "__main__":
    main()
