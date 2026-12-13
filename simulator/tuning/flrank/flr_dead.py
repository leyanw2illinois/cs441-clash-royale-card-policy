"""flrank (2026-12-11): dead games (a side that never plays) and the score without them (NEW file).
python flr_dead.py -> out/flrank/dead_games.txt"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flr_common as C  # noqa: E402

L = []
for r in ("rr_general_spec2", "rr_general_everlight", "rr_spec2_everlight"):
    f = C.OUT / r / "games.jsonl"
    if not f.exists():
        continue
    G = [json.loads(l_) for l_ in open(f)]
    A, B = G[0]["A"], G[0]["B"]
    side = lambda g, p: g["seat"][str(g["seat_A"] if p == A else 1 - g["seat_A"])]
    dA = [g for g in G if side(g, A)["n_plays"] == 0]
    dB = [g for g in G if side(g, B)["n_plays"] == 0]
    alive = [g for g in G if side(g, A)["n_plays"] > 0 and side(g, B)["n_plays"] > 0]
    L.append("== %s vs %s (%d games)" % (A, B, len(G)))
    for p, d in ((A, dA), (B, dB)):
        if d:
            L.append("  %s never plays in %d games (requests %s); score %s in them %.3f; by %s seat: seat0 %d, seat1 %d; end s %.1f-%.1f" % (
                p, len(d), sorted(set(side(g, p)["worker"]["requests"] for g in d)), A, np.mean([g["score_A"] for g in d]),
                p, sum(1 for g in d if (g["seat_A"] if p == A else 1 - g["seat_A"]) == 0),
                sum(1 for g in d if (g["seat_A"] if p == A else 1 - g["seat_A"]) == 1),
                min(g["t_end"] for g in d), max(g["t_end"] for g in d)))
        else:
            L.append("  %s plays in every game" % p)
    if alive:
        s = np.array([g["score_A"] for g in alive]); Gs = np.array([g["G_A"] for g in alive])
        se = s.std(ddof=1) / np.sqrt(len(s)) if len(s) > 1 else float("nan")
        L.append("  games where both sides play: %d; score %s %.3f [%.3f, %.3f] (W/L %d/%d); mean G %+.3f; crowns %s:%s %.2f:%.2f" % (
            len(alive), A, s.mean(), s.mean() - 1.96 * se, s.mean() + 1.96 * se, int((s == 1).sum()), int((s == 0).sum()), Gs.mean(), A, B,
            np.mean([g["crowns"][g["seat_A"]] for g in alive]), np.mean([g["crowns"][1 - g["seat_A"]] for g in alive])))
(C.OUT / "dead_games.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))
