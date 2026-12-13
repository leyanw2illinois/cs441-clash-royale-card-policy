"""xt (2026-12-09): report of the timing test.  python xt_report.py DIR ARM_REF ARM1[,ARM2...]

Per arm: 10-deck mirror vs pre_v3 (unit = (deck, seed) mean learner score over both seats), FL General (per-seed G =
(own - enemy tower HP) / 1000 + 2 x crown diff, as flt_gate; score), learner plays / game, WAIT rate (share of learner
looks with p_play < tau), first Hog time (Hog 2.6 games where the learner played a Hog; share without one),
bridge share (non-spell plays at own rows 16-18; seat-1 rows mirrored 31 - y).  Paired differences vs ARM_REF with SE
over units / seeds.  Writes DIR/report.json.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SPELLS = {"fireball", "the-log", "zap", "arrows", "poison", "rocket", "lightning", "earthquake", "giant-snowball",
          "barbarian-barrel", "tornado", "freeze", "rage", "graveyard", "goblin-barrel", "royal-delivery", "void",
          "goblin-curse", "vines", "clone", "mirror", "heal"}


def score_of(g, seat):
    w = g["winner"]
    s = 1.0 if w == 0 else (0.0 if w == 1 else 0.5)
    return 1.0 - s if seat == 1 else s


def G_of(g):
    te = g["towers_end"]
    own = te["own_left_hp"] + te["own_right_hp"] + te["own_king_hp"]
    en = te["enemy_left_hp"] + te["enemy_right_hp"] + te["enemy_king_hp"]
    return (own - en) / 1000.0 + 2.0 * (g["crowns_for"] - g["crowns_against"])


def runs(D, arm, kind):
    for r in (["m.s0", "m.s1"] if kind == "mirror" else ["fl"]):
        d = D / arm / r
        if (d / "xt_done.json").is_file():
            yield d, (1 if r == "m.s1" else 0)


def arm_stats(D, arm):
    R = {}
    for kind in ("mirror", "fl"):
        unit = defaultdict(list)
        G = {}
        plays = looks = above = games = bridge = nonspell = 0
        fh, nofh, hogs, hog_games = [], 0, 0, 0
        deck_sc = defaultdict(list)
        for d, seat in runs(D, arm, kind):
            st = json.load(open(d / "xt_stats.json"))
            for s, (lk, ab, pl) in st["per_game"].items():
                looks += lk; above += ab
            dk = {int(k): v for k, v in st["decks"].items()}
            for line in open(d / "games.jsonl"):
                g = json.loads(line)
                if g.get("fault"):
                    continue
                games += 1
                sd = g["seed"]
                if kind == "mirror":
                    unit[(dk[sd], sd)].append(score_of(g, seat))
                    deck_sc[dk[sd]].append(score_of(g, seat))
                else:
                    G[sd] = (G_of(g), score_of(g, 0))
                pls = g["opp_plays"] if seat == 1 else g["plays"]
                plays += len(pls)
                for pp in pls:
                    y = 31 - pp[3] if seat == 1 else pp[3]
                    if pp[1] not in SPELLS:
                        nonspell += 1
                        bridge += 16 <= y <= 18
                if dk[sd] == 0:
                    hog_games += 1
                    ts = [pp[0] for pp in pls if pp[1] == "hog-rider"]
                    hogs += len(ts)
                    if ts:
                        fh.append(min(ts))
                    else:
                        nofh += 1
        if not games:
            continue
        R[kind] = {"games": games, "plays_per_game": round(plays / games, 2), "wait_rate": round(1 - above / max(1, looks), 4),
                   "looks_per_game": round(looks / games, 1), "bridge_share": round(bridge / max(1, nonspell), 4),
                   "hogs_per_hog_game": round(hogs / max(1, hog_games), 2),
                   "first_hog_t_mean": round(float(np.mean(fh)), 2) if fh else None,
                   "first_hog_t_median": round(float(np.median(fh)), 2) if fh else None, "no_hog_games": nofh,
                   "_unit": {"%d:%d" % k: float(np.mean(v)) for k, v in unit.items()}, "_G": {str(k): v for k, v in G.items()}}
        if kind == "mirror":
            R[kind]["score"] = round(float(np.mean(list(R[kind]["_unit"].values()))), 4)
            R[kind]["per_deck"] = {k: round(float(np.mean(v)), 3) for k, v in sorted(deck_sc.items())}
        else:
            R[kind]["G"] = round(float(np.mean([v[0] for v in G.values()])), 4)
            R[kind]["score"] = round(float(np.mean([v[1] for v in G.values()])), 4)
    return R


def paired(a, b):
    ks = sorted(set(a) & set(b))
    if not ks:
        return None
    d = np.array([b[k] - a[k] for k in ks], dtype=np.float64)
    return {"n": len(ks), "d": round(float(d.mean()), 4), "se": round(float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan"), 4)}


def main():
    D = Path(sys.argv[1])
    ref = sys.argv[2]
    arms = [ref] + sys.argv[3].split(",")
    S = {a: arm_stats(D, a) for a in arms}
    out = {}
    hdr = "| arm | mirror score | d vs ref (SE) | FL G | dG vs ref (SE) | FL score | d score (SE) | plays/g m / fl | WAIT rate m / fl | first Hog s m / fl | bridge m / fl | Hogs/g m / fl |"
    print(hdr)
    print("|---" * 12 + "|")
    for a in arms:
        m, f = S[a].get("mirror", {}), S[a].get("fl", {})
        dm = paired(S[ref].get("mirror", {}).get("_unit", {}), m.get("_unit", {})) if a != ref else None
        gref = {k: v[0] for k, v in S[ref].get("fl", {}).get("_G", {}).items()}
        sref = {k: v[1] for k, v in S[ref].get("fl", {}).get("_G", {}).items()}
        dG = paired(gref, {k: v[0] for k, v in f.get("_G", {}).items()}) if a != ref else None
        dS = paired(sref, {k: v[1] for k, v in f.get("_G", {}).items()}) if a != ref else None
        fmt = lambda x: "-" if not x else "%+.4f (%.4f, n %d)" % (x["d"], x["se"], x["n"])
        print("| %s | %s | %s | %s | %s | %s | %s | %s / %s | %s / %s | %s / %s | %s / %s | %s / %s |" % (
            a, m.get("score"), fmt(dm), f.get("G"), fmt(dG), f.get("score"), fmt(dS), m.get("plays_per_game"),
            f.get("plays_per_game"), m.get("wait_rate"), f.get("wait_rate"), m.get("first_hog_t_median"),
            f.get("first_hog_t_median"), m.get("bridge_share"), f.get("bridge_share"), m.get("hogs_per_hog_game"),
            f.get("hogs_per_hog_game")), flush=True)
        out[a] = {"mirror": {k: v for k, v in m.items() if not k.startswith("_")},
                  "fl": {k: v for k, v in f.items() if not k.startswith("_")}, "d_mirror": dm, "dG_fl": dG, "dscore_fl": dS}
    for a in arms:
        print("PER_DECK %s %s" % (a, S[a].get("mirror", {}).get("per_deck")), flush=True)
    (D / "report.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
