"""Does ft2a_e2 answer a building-targeter on our half with Cannon as often as the pro?  (rows only, no detector)

Situation = eval row flag building_targeter_on_our_half (enemy Hog / Ram / Giant / ... unit at y >= 15 in the
perception frame) and Cannon in hand.  Variant: add log-boost b to the Cannon slot only in that situation.
Usage: counter_unit_check.py --royale-hist H.json NAME
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ens_decode_study import is_fh, load_rows  # noqa: E402
from poe_cv_study import ENEMY_HALF, MIN_OWN_Y, decode_cell, make_priors  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--royale-hist", required=True)
p.add_argument("--card", default="cannon")
p.add_argument("name")
args = p.parse_args()
royale = {c: np.array(h, float) for c, h in json.load(open(args.royale_hist))["cards"].items()}
P = make_priors({}, royale, 0.5)
dcfg = {"mode": "poe", "src": "royale", "beta": 2.0, "window": False, "legal": True}
rows = [r for r in load_rows(args.name).values() if r["stride"] == 3 and is_fh(r["episode"])]
plays = [r for r in rows if r["kind"] == "play"]
sit = np.array([bool(r.get("building_targeter_on_our_half")) and args.card in r["hand"][1:5] for r in plays])
pick = lambda r, b: r["hand"][int(np.argmax(np.log(np.asarray(r["p_sel"]) + 1e-9) + b * np.array([c == args.card for c in r["hand"][1:5]]))) + 1]
out = {"plays": len(plays), "situation_plays": int(sit.sum())}
S = [r for r, s in zip(plays, sit) if s]
out["pro_plays_card"] = round(float(np.mean([r["expert_card"] == args.card for r in S])), 3)
out["model_plays_card"] = round(float(np.mean([pick(r, 0) == args.card for r in S])), 3)
out["model_mean_p_card"] = round(float(np.mean([np.asarray(r["p_sel"])[r["hand"][1:5].index(args.card)] for r in S])), 3)
out["pro_card_mix"] = Counter(r["expert_card"] for r in S).most_common(5)
out["model_card_mix"] = Counter(pick(r, 0) for r in S).most_common(5)
eps = sorted({r["episode"] for r in plays}); ep_ix = np.array([eps.index(r["episode"]) for r in plays])


def score(b):
  f = []
  for r, s in zip(plays, sit):
    card = pick(r, b if s else 0)
    x, y = decode_cell(np.asarray(r["p_y"], float), np.asarray(r["p_x"], float), card, dcfg, P)
    ok = card == r["expert_card"]
    f.append((ok, ok and max(abs(x - r["expert_x"]), abs(y - r["expert_y"])) <= 1 and (y >= MIN_OWN_Y or card in ENEMY_HALF)))
  return np.array(f, float)


F = {b: score(b) for b in (0, 0.5, 1.0, 1.5, 2.0, 3.0)}
out["variants"] = {str(b): {"card": round(v[:, 0].mean(), 4), "cw1_live": round(v[:, 1].mean(), 4),
                            "sit_card": round(v[sit, 0].mean(), 3), "sit_cw1_live": round(v[sit, 1].mean(), 3)}
                   for b, v in F.items()}
cv, cvb, picks = [], [], Counter()
for s in range(50):
  perm = np.random.default_rng(100 + s).permutation(len(eps))
  half = np.zeros(len(eps), bool); half[perm[: len(eps) // 2]] = True
  for fold in (half, ~half):
    tr, te = fold[ep_ix], ~fold[ep_ix]
    best = max([b for b in F if b], key=lambda b: F[b][tr, 1].mean() + 1e-3 * F[b][tr, 0].mean())
    picks[best] += 1
    cv.append(F[best][te].mean(0)); cvb.append(F[0][te].mean(0))
out["cv"] = {"card": round(float(np.mean(cv, 0)[0]), 4), "cw1_live": round(float(np.mean(cv, 0)[1]), 4),
             "base_card": round(float(np.mean(cvb, 0)[0]), 4), "base_cw1_live": round(float(np.mean(cvb, 0)[1]), 4),
             "picked": picks.most_common(3)}
print(json.dumps(out))
