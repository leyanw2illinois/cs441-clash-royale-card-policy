"""vn (2026-12-10) stage B report (NEW file): out/vn/b/<arm>.c<k>/ -> out/vn/summary_b.txt + vn_report_b.json.

FL arms (seat 0 = learner, seeds 296000-296063): F0 plain xi_r1, Fold old-leaf search, Fv V-leaf search, Fmix 0.5/0.5.
Mirror arms (seeds 296100-296149): Mv0 = V leaf on seat 0 vs old leaf on seat 1, Mv1 = seats swapped; V side G and
score per game, paired by seed (mean over the two seat games of a seed).  95 % CI = mean +- 1.96 SE over seeds."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
B = HERE / "out" / "vn" / "b"


def games(prefix):
    out = {}
    for d in sorted(B.glob(prefix + ".c*")):
        if not (d / "vn_done.json").is_file():
            continue
        for line in open(d / "games.jsonl"):
            g = json.loads(line)
            if g.get("fault"):
                continue
            te = g["towers_end"]
            G = (te["own_left_hp"] + te["own_right_hp"] + te["own_king_hp"] - te["enemy_left_hp"] - te["enemy_right_hp"]
                 - te["enemy_king_hp"]) / 1000.0 + 2.0 * (g["crowns_for"] - g["crowns_against"])
            w = g["winner"]
            out[int(g["seed"])] = (G, 1.0 if w == 0 else (0.0 if w == 1 else 0.5))
    return out


def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return "n/a"
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    return "%+.3f [%+.3f, %+.3f] n=%d" % (m, m - 1.96 * se, m + 1.96 * se, len(x))


def stats(prefix):
    rows = []
    for d in sorted(B.glob(prefix + ".c*")):
        f = d / "vn_done.json"
        if f.is_file():
            rows.append(json.loads(f.read_text()))
    s = {}
    for r in rows:
        for seat, q in r["seats"].items():
            st = q["search"]
            for k in ("searches", "wall", "v_rows", "v_fallback", "v_terminal"):
                s[k] = s.get(k, 0) + st.get(k, 0)
            for k, v in q["router"].items():
                s["r_" + k] = s.get("r_" + k, 0) + v
    if s.get("searches"):
        s["s_per_search"] = round(s["wall"] / s["searches"], 3)
    return s


def main():
    L, rep = [], {}
    A = {k: games(k) for k in ("F0", "Fold", "Fv", "Fmix")}
    L.append("vn stage B  (xi_r1 base, K6 H10 fair, tau 0.055, rollout opp fli_ge)  vs FirstLight General, seeds 296000-296063")
    for k, g in A.items():
        if g:
            G = np.array([v[0] for v in g.values()]); S = np.array([v[1] for v in g.values()])
            st = stats(k)
            L.append("%-5s n=%d  mean G %+.3f  score %.4f  | s/search %s  override %s  wait %s  V fallback %s" % (
                k, len(g), G.mean(), S.mean(), st.get("s_per_search"),
                st.get("r_other_play"), st.get("r_wait"), st.get("v_fallback")))
            rep[k] = {"n": len(g), "G": float(G.mean()), "score": float(S.mean()), "stats": st}
    for x, y in (("Fv", "Fold"), ("Fv", "F0"), ("Fold", "F0"), ("Fmix", "Fold"), ("Fmix", "F0")):
        com = sorted(set(A[x]) & set(A[y]))
        if len(com) > 1:
            dG = [A[x][s][0] - A[y][s][0] for s in com]; dS = [A[x][s][1] - A[y][s][1] for s in com]
            L.append("paired %s - %s: dG %s | dscore %s" % (x, y, ci(dG), ci(dS)))
            rep["%s-%s" % (x, y)] = {"dG": ci(dG), "dscore": ci(dS)}
    M0, M1 = games("Mv0"), games("Mv1")
    if M0 or M1:
        L.append("")
        L.append("mirror head to head (xi_r1 both seats, 10 decks): V-leaf search vs old-leaf search, seeds 296100-296149")
        per = {}
        for s, (G, sc) in M0.items():
            per.setdefault(s, []).append((G, sc))
        for s, (G, sc) in M1.items():
            per.setdefault(s, []).append((-G, 1.0 - sc))
        allg = [v for vs in per.values() for v in vs]
        both = [s for s, vs in per.items() if len(vs) == 2]
        L.append("V side: games %d  mean G %+.3f  score %.4f (seat0 games %d, seat1 games %d)" % (
            len(allg), np.mean([v[0] for v in allg]), np.mean([v[1] for v in allg]), len(M0), len(M1)))
        L.append("by seed (both seats): G %s | score - 0.5 %s" % (
            ci([np.mean([v[0] for v in per[s]]) for s in both]), ci([np.mean([v[1] for v in per[s]]) - 0.5 for s in both])))
        rep["mirror"] = {"games": len(allg), "G": float(np.mean([v[0] for v in allg])), "score": float(np.mean([v[1] for v in allg]))}
        for k in ("Mv0", "Mv1"):
            st = stats(k)
            L.append("%s s/search %s searches %s V fallback %s" % (k, st.get("s_per_search"), st.get("searches"), st.get("v_fallback")))
    (HERE / "out" / "vn" / "summary_b.txt").write_text("\n".join(L) + "\n")
    (HERE / "out" / "vn" / "vn_report_b.json").write_text(json.dumps(rep, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
