"""Card-conditioned placement decode, cross-validated over held-out episodes (no model is run).

The policy's y / x heads are card-blind marginals.  "PoE" decodes the cell as
    argmax_{y,x}  p_y(y) * p_x(x) * prior(y, x | card the model picked) ** beta
optionally with the within-1 window (3x3 sum) and the live own-half rule (every card but Fireball must
land on rows y >= 17, else the live gate rejects the play).  Priors (both lanes, additive smoothing):
  video   expert placements in the TRAINING split (fast_hog episodes, perception labels)
  royale  scraped RoyaleAPI top-ladder Hog 2.6 plays (exact positions; royale_placement_hist.py)
  mix     average of the two
Metric that matters live: cw1_live = right card AND within one tile AND not rejected by the own-half gate.
Baselines: argmax (upstream) and win1_legal (the existing live opt-in --position-decode window1_legal).
Honest estimate: repeated 2-fold CV over episodes -- pick the best PoE config on one half, score it on the
other.  Usage: poe_cv_study.py --royale data/royale_hog26_placement_hist.json --out OUT.json NAME [NAME ...]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ens_decode_study import base, is_fh, load_rows  # noqa: E402

MIN_OWN_Y = 17
ENEMY_HALF = {"fireball"}


def video_counts(cache_dir):
  H = {}
  for f in sorted(Path(cache_dir).glob("*.npz")):
    if not is_fh(f.name):
      continue
    e = np.load(f)
    for i in np.where(e["act_sel"] != 0)[0]:
      if not e["act_has_xy"][i]:
        continue
      card = base(e["cards"][i][e["act_sel"][i]])
      x, y = (int(v) for v in e["act_xy"][i])
      h = H.setdefault(card, np.zeros((32, 18)))
      h[y, x] += 1
      h[y, 17 - x] += 1
  return H


def make_priors(video, royale, alpha):
  norm = lambda h: (h + alpha) / (h + alpha).sum()
  P = {}
  for c in set(video) | set(royale):
    pv, pr = norm(video.get(c, np.zeros((32, 18)))), norm(royale.get(c, np.zeros((32, 18))))
    P[("video", c)], P[("royale", c)], P[("mix", c)] = pv, pr, (pv + pr) / 2
  return P


def decode_cell(py, px, card, cfg, P):
  troop = card not in ENEMY_HALF
  if cfg["mode"] == "argmax":
    return int(px.argmax()), int(py.argmax())
  if cfg["mode"] == "win1_legal":
    wy = np.convolve(py, np.ones(3), "same") + 1e-6 * py
    wx = np.convolve(px, np.ones(3), "same") + 1e-6 * px
    if troop:
      wy[:MIN_OWN_Y] = -np.inf
    return int(wx.argmax()), int(wy.argmax())
  J = np.outer(py, px)
  if (cfg["src"], card) in P:
    J = J * P[(cfg["src"], card)] ** cfg["beta"]
  if cfg["window"]:
    Q = np.pad(J, 1)
    J = sum(Q[dy:dy + 32, dx:dx + 18] for dy in range(3) for dx in range(3))
  if cfg["legal"] and troop:
    J = J.copy()
    J[:MIN_OWN_Y] = -np.inf
  y, x = np.unravel_index(int(np.argmax(J)), J.shape)
  return int(x), int(y)


def configs():
  out = [{"name": "argmax", "mode": "argmax"}, {"name": "win1_legal", "mode": "win1_legal"}]
  for src in ("video", "royale", "mix"):
    for beta in (0.5, 1.0, 1.5, 2.0, 3.0):
      for window in (False, True):
        out.append({"name": f"poe_{src}_b{beta}_{'win' if window else 'arg'}_legal", "mode": "poe", "src": src,
                    "beta": beta, "window": window, "legal": True})
  out.append({"name": "poe_video_b1.0_arg_free", "mode": "poe", "src": "video", "beta": 1.0, "window": False,
              "legal": False})
  return out


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--train-cache", default=str(Path.home() / "katacr-reproduction/data/compact_n50"))
  p.add_argument("--royale", required=True)
  p.add_argument("--alpha", type=float, default=0.5)
  p.add_argument("--stride", type=int, default=3)
  p.add_argument("--group", default="fast_hog", choices=("fast_hog", "other", "all"))
  p.add_argument("--splits", type=int, default=50)
  p.add_argument("--out", required=True)
  p.add_argument("names", nargs="+")
  args = p.parse_args()
  royale = {c: np.array(h, float) for c, h in json.load(open(args.royale))["cards"].items()}
  P = make_priors(video_counts(args.train_cache), royale, args.alpha)
  C = configs()
  keep = {"fast_hog": is_fh, "other": lambda e: not is_fh(e), "all": lambda e: True}[args.group]
  report = {}
  for name in args.names:
    rows = [r for r in load_rows(name).values()
            if r["kind"] == "play" and r["stride"] == args.stride and keep(r["episode"])]
    eps = sorted({r["episode"] for r in rows})
    ep_ix = np.array([eps.index(r["episode"]) for r in rows])
    F = {}
    for cfg in C:
      f = []
      for r in rows:
        card = r["hand"][int(np.argmax(r["p_sel"])) + 1]
        x, y = decode_cell(np.asarray(r["p_y"], float), np.asarray(r["p_x"], float), card, cfg, P)
        ok_card = card == r["expert_card"]
        w1 = max(abs(x - r["expert_x"]), abs(y - r["expert_y"])) <= 1
        legal = y >= MIN_OWN_Y or card in ENEMY_HALF
        f.append((ok_card, w1, legal, ok_card and w1, ok_card and w1 and legal))
      F[cfg["name"]] = np.array(f, float)
    base_live = F["win1_legal"][:, 4]
    res = {"n_play": len(rows), "episodes": len(eps), "configs": {}}
    rng = np.random.default_rng(0)
    for cfg in C:
      v = F[cfg["name"]]
      d = v[:, 4] - base_live
      sums = np.bincount(ep_ix, d, len(eps)); cnt = np.bincount(ep_ix, None, len(eps))
      boots = [sums[ix].sum() / cnt[ix].sum() for ix in (rng.integers(0, len(eps), len(eps)) for _ in range(400))]
      res["configs"][cfg["name"]] = {"card": round(v[:, 0].mean(), 4), "w1": round(v[:, 1].mean(), 4),
                                     "legal": round(v[:, 2].mean(), 4), "cw1": round(v[:, 3].mean(), 4),
                                     "cw1_live": round(v[:, 4].mean(), 4), "d_vs_win1_legal": round(d.mean(), 4),
                                     "se": round(float(np.std(boots)), 4)}
    # repeated 2-fold CV over episodes: choose the PoE config on one half, score it on the other
    poe = [c["name"] for c in C if c["mode"] == "poe"]
    cv, cv_base, picks = [], [], {}
    for s in range(args.splits):
      perm = np.random.default_rng(100 + s).permutation(len(eps))
      half = np.zeros(len(eps), bool); half[perm[: len(eps) // 2]] = True
      for fold in (half, ~half):
        tr, te = fold[ep_ix], ~fold[ep_ix]
        best = max(poe, key=lambda n: F[n][tr, 4].mean())
        picks[best] = picks.get(best, 0) + 1
        cv.append(F[best][te, 4].mean()); cv_base.append(F["win1_legal"][te, 4].mean())
    res["cv"] = {"poe_selected_cw1_live": round(float(np.mean(cv)), 4),
                 "win1_legal_cw1_live": round(float(np.mean(cv_base)), 4),
                 "gain": round(float(np.mean(cv) - np.mean(cv_base)), 4),
                 "picked": dict(sorted(picks.items(), key=lambda kv: -kv[1])[:5])}
    report[name] = res
    top = sorted(res["configs"].items(), key=lambda kv: -kv[1]["cw1_live"])[:4]
    print(json.dumps({"model": name, "n": len(rows), "argmax": res["configs"]["argmax"],
                      "win1_legal": res["configs"]["win1_legal"], "cv": res["cv"],
                      "top": [(k, v["cw1_live"], v["w1"], v["se"]) for k, v in top]}), flush=True)
  Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
  main()
