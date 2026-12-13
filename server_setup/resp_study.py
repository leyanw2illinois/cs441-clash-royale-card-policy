"""Counter-play ("response") prior from RoyaleAPI replays, combined offline with the policy's card choice.

Question: top players answer the opponent's last card (Hog -> Cannon, Barrel -> Log ...).  The RoyaleAPI
JSON has both sides' plays (card, time, exact cell) but no board state, so it cannot train the StARformer.
Instead a small softmax model (plays_ceiling.featurize: elixir both sides, phase, time since own / opponent
plays, opponent's last two plays with lane / depth / age, own last play, revealed opponent cards) is fitted on
the JSON decisions and multiplied into the policy's hand-slot probabilities:
    score(slot) = log p_sel(slot) + w * log p_resp(card in slot)      (only when an opponent play is <= G s old)
Held-out test = the same s3 fast_hog play rows as poe_cv_study (OYASSU / lan77 games).  Opponent plays there
come from the live detector (opp_features.OppPlayDetector on the perception units), so detector noise is
included exactly as it would be live.  Placement decode for cw1_live: royale prior, beta 2, own-half rule
(= live --position-decode card_prior_legal).  Config chosen by repeated 2-fold episode CV.
Usage: resp_study.py --json FILE.json [...] --royale-hist H.json --out OUT.json [--json-only] NAME
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plays_ceiling as pc  # noqa: E402
import opp_features as of  # noqa: E402

FPS = 5.0
JD = lambda o, **k: json.dumps(o, default=lambda v: v.item() if hasattr(v, "item") else str(v), **k)
PHASE = slice(24, 28)            # phase one-hot inside plays_ceiling.featurize
# detector card names (KataCR unit -> card) that RoyaleAPI spells differently
ALIAS = {"spear-goblin": "spear-goblins", "goblin-barrel-goblin": "goblin-barrel", "minion-horde": "minions",
         "royal-giant-evolution": "royal-giant"}


def json_decisions(files):
  battles = {}
  for f in files:
    for b in json.load(open(f)):
      battles[b["battle_tag"]] = b
  D = []
  for b in battles.values():
    for side in pc.battle_sides(b):
      D += pc.decisions(b, side, b["team_tag"] if side == "team" else b["opponent_tag"])
  return len(battles), D


def phase_oh(gt):
  k = 0 if gt < 60 else 1 if gt < 120 else 2 if gt < 180 else 3
  return [1.0 if j == k else 0.0 for j in range(4)]


def resp_probs(W, bv, f, mask):
  z = np.where(mask, f @ W + bv, -1e9)
  z = z - z.max()
  p = np.exp(z)
  return p / p.sum()


def fit_json(files, report, no_opp=False):
  nb, D = json_decisions(files)
  if no_opp:
    for d in D:
      d["opp_last"], d["opp_seen"] = [], []
  V = pc.build_vocab(D)
  X = np.stack([pc.featurize(d, V) for d in D]); Y = np.array([pc.DI[d["card"]] for d in D])
  M = np.array([[c in d["hand"] for c in pc.DECK] for d in D])
  games = sorted({d["battle"] for d in D})
  fold = {g: k for g, k in zip(games, np.random.default_rng(0).permutation(len(games)) % 5)}
  te = np.array([fold[d["battle"]] == 0 for d in D])
  W, bv = pc.train_softmax(X[~te], Y[~te], M[~te])
  report["json"] = {"battles": nb, "decisions": len(D), "vocab": len(V),
                    "card_acc_game_heldout": round(pc.acc(W, bv, X[te], Y[te], M[te]), 4)}
  print(JD(report["json"]), flush=True)
  W, bv = pc.train_softmax(X, Y, M)            # final model on all JSON decisions
  return V, W, bv


def episode_context(e, unit_names, version=1):
  """Detected opponent plays (emit frame, t0, card, cell), opponent elixir estimate, own plays."""
  n = len(e["cards"]); off = e["u_off"]; gt = e["time"].astype(float)
  det = of.make_detector(unit_names, version)
  opp = []
  for i in range(n):
    lo, hi = off[i], off[i + 1]
    cls = e["u_cls"][lo:hi].astype(np.int64)
    bel = (e["u_bel"][lo:hi] == 1).astype(np.int64)
    xy = np.stack([e["u_x"][lo:hi], e["u_y"][lo:hi]], -1).astype(np.float32) if hi > lo else np.zeros((0, 2), np.float32)
    for _, t0, card in det.update(i / FPS, cls, bel, xy):
      p = next((tr["xy"] for tr in det.tracks if abs(tr["t0"] - t0) < 1e-9 and of.card_of(unit_names[tr["cls"]]) == card),
               None)
      cell = (int(np.clip(p[0], 0, 17)), int(np.clip(p[1], 0, 31))) if p is not None else (9, 8)
      opp.append((i, t0, ALIAS.get(card, card), cell))
  el = np.zeros(n); x = 5.0; by_i = Counter()
  for i, _, c, _ in opp:
    by_i[i] += of.cost_of(c)
  for i in range(n):
    x = min(10.0, x + of.elixir_rate(gt[i]) / FPS)
    x = max(0.0, x - by_i.get(i, 0.0))
    el[i] = x
  return opp, el


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--json", nargs="+", required=True)
  p.add_argument("--val-cache", default=str(Path.home() / "katacr-reproduction/data/compact_val_n50"))
  p.add_argument("--katacr", default=str(Path.home() / "katacr-reproduction/KataCR"))
  p.add_argument("--royale-hist")
  p.add_argument("--beta", type=float, default=2.0)
  p.add_argument("--stride", type=int, default=3)
  p.add_argument("--splits", type=int, default=50)
  p.add_argument("--json-only", action="store_true")
  p.add_argument("--detector-version", type=int, default=1)
  p.add_argument("--no-opp", action="store_true", help="ablation: drop all opponent-play features (JSON and video)")
  p.add_argument("--out", required=True)
  p.add_argument("names", nargs="*")
  args = p.parse_args()
  report = {}
  V, W, bv = fit_json(args.json, report, args.no_opp)
  if args.json_only:
    Path(args.out).write_text(JD(report, indent=1)); return

  sys.path.insert(0, args.katacr)
  from katacr.constants.label_list import unit_list
  from ens_decode_study import base, is_fh, load_rows
  from poe_cv_study import ENEMY_HALF, MIN_OWN_Y, decode_cell, make_priors
  royale = {c: np.array(h, float) for c, h in json.load(open(args.royale_hist))["cards"].items()}
  P = make_priors({}, royale, 0.5)
  dcfg = {"mode": "poe", "src": "royale", "beta": args.beta, "window": False, "legal": True}

  files = sorted(Path(args.val_cache).glob("*.npz"))
  lens = [np.load(f)["cards"].shape[0] for f in files]
  frame_off = dict(zip([f.name for f in files], np.cumsum([0] + lens)[:-1]))
  for name in args.names:
    rows = [r for r in load_rows(name).values()
            if r["kind"] == "play" and r["stride"] == args.stride and is_fh(r["episode"])]
    ctx, bad, vocab_hit, n_ev = {}, 0, 0, 0
    feats = []
    for r in rows:
      ep = r["episode"]
      if ep not in ctx:
        e = dict(np.load(Path(args.val_cache) / ep))
        opp, el = episode_context(e, unit_list, args.detector_version)
        n_ev += len(opp); vocab_hit += sum(c in V for _, _, c, _ in opp)
        own = [(i, base(e["cards"][i][e["act_sel"][i]]), (int(e["act_xy"][i][0]), int(e["act_xy"][i][1])))
               for i in range(len(e["cards"])) if e["act_sel"][i]]
        ctx[ep] = (e, opp, el, own)
      e, opp, el, own = ctx[ep]
      a = r["anchor"] - frame_off[ep]
      if not (0 <= a < len(e["cards"])) or not e["act_sel"][a] or base(e["cards"][a][e["act_sel"][a]]) != r["expert_card"]:
        bad += 1; feats.append(None); continue
      own_prev = [o for o in own if o[0] < a and o[1] in pc.DI]
      seen = [o for o in opp if o[0] <= a]
      hand = r["hand"][1:5]
      if not own_prev:
        feats.append(None); continue
      e_own = float(e["elixir"][a]) if e["elixir"][a] >= 0 else 5.0
      d = {"t": a / FPS, "hand": hand, "e_own": e_own, "e_opp": float(el[a]),
           "own_last": (own_prev[-1][0] / FPS, own_prev[-1][1], own_prev[-1][2]),
           "opp_last": [(t0, c, cell) for _, t0, c, cell in seen[-2:]],
           "opp_seen": sorted({c for _, _, c, _ in seen})}
      if args.no_opp:
        d["opp_last"], d["opp_seen"] = [], []
      f = pc.featurize(d, V); f[PHASE] = phase_oh(float(e["time"][a]))
      mask = np.array([c in hand for c in pc.DECK])
      pr = resp_probs(W, bv, f, mask)
      p_slot = np.array([pr[pc.DI[c]] if c in pc.DI else 0.0 for c in hand])
      age = a / FPS - seen[-1][1] if seen else 1e9
      feats.append((p_slot, age))
    if bad > 0.01 * len(rows):
      raise SystemExit(f"{name}: {bad}/{len(rows)} rows do not match the val cache -- anchor mapping is wrong")
    unk = Counter(c for _, (_, opp, _, _) in ctx.items() for _, _, c, _ in opp if c not in V)
    eps = sorted({r["episode"] for r in rows}); ep_ix = np.array([eps.index(r["episode"]) for r in rows])

    def score(w, G):
      out = []
      for r, fa in zip(rows, feats):
        ls = np.log(np.asarray(r["p_sel"], float) + 1e-9)
        if fa is not None and fa[1] <= G and w != 0:
          ls = (ls if w != "only" else 0) + (1.0 if w == "only" else w) * np.log(fa[0] + 1e-6)
        card = r["hand"][int(np.argmax(ls)) + 1]
        x, y = decode_cell(np.asarray(r["p_y"], float), np.asarray(r["p_x"], float), card, dcfg, P)
        ok = card == r["expert_card"]
        w1 = max(abs(x - r["expert_x"]), abs(y - r["expert_y"])) <= 1
        out.append((ok, ok and w1 and (y >= MIN_OWN_Y or card in ENEMY_HALF)))
      return np.array(out, float)

    C = {"base": (0, 1e9), "resp_only": ("only", 1e9)}
    for G in (3.0, 6.0, 1e9):
      for w in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
        C[f"w{w}_G{'all' if G > 1e8 else int(G)}"] = (w, G)
    F = {k: score(*v) for k, v in C.items()}
    rng = np.random.default_rng(0)
    res = {"n_play": len(rows), "episodes": len(eps), "rows_with_context": sum(f is not None for f in feats),
           "rows_opp_play_within3s": sum(f is not None and f[1] <= 3 for f in feats),
           "detected_opp_plays": n_ev, "detected_in_json_vocab": round(vocab_hit / max(1, n_ev), 3),
           "detected_not_in_vocab_top": unk.most_common(12), "configs": {}}
    for k, v in F.items():
      dd = v - F["base"]
      sums = [np.bincount(ep_ix, dd[:, j], len(eps)) for j in (0, 1)]; cnt = np.bincount(ep_ix, None, len(eps))
      boots = [[s[ix].sum() / cnt[ix].sum() for s in sums] for ix in (rng.integers(0, len(eps), len(eps)) for _ in range(400))]
      res["configs"][k] = {"card": round(v[:, 0].mean(), 4), "cw1_live": round(v[:, 1].mean(), 4),
                           "d_card": round(dd[:, 0].mean(), 4), "se_card": round(float(np.std([b[0] for b in boots])), 4),
                           "d_cw1_live": round(dd[:, 1].mean(), 4), "se_cw1": round(float(np.std([b[1] for b in boots])), 4)}
    react = np.array([f is not None and f[1] <= 3 for f in feats])
    cand = [k for k in C if k.startswith("w")]
    for target, j in (("card", 0), ("cw1_live", 1)):
      cv, cvb, picks = [], [], Counter()
      for s in range(args.splits):
        perm = np.random.default_rng(100 + s).permutation(len(eps))
        half = np.zeros(len(eps), bool); half[perm[: len(eps) // 2]] = True
        for fold in (half, ~half):
          tr, te = fold[ep_ix], ~fold[ep_ix]
          best = max(cand, key=lambda k: F[k][tr, j].mean())
          picks[best] += 1
          cv.append([F[best][te, 0].mean(), F[best][te, 1].mean()]); cvb.append([F["base"][te, 0].mean(), F["base"][te, 1].mean()])
      cv, cvb = np.array(cv), np.array(cvb)
      res[f"cv_select_by_{target}"] = {"card": round(cv[:, 0].mean(), 4), "cw1_live": round(cv[:, 1].mean(), 4),
                                       "base_card": round(cvb[:, 0].mean(), 4), "base_cw1_live": round(cvb[:, 1].mean(), 4),
                                       "picked": picks.most_common(4)}
    top = max(cand, key=lambda k: F[k][:, 0].mean())
    res["reactive_rows"] = {"n": int(react.sum()), "base_card": round(F["base"][react, 0].mean(), 4),
                            "resp_only_card": round(F["resp_only"][react, 0].mean(), 4),
                            f"{top}_card": round(F[top][react, 0].mean(), 4)}
    report[name] = res
    print(JD({"model": name, **{k: v for k, v in res.items() if k != "configs"}}), flush=True)
    best4 = sorted(res["configs"].items(), key=lambda kv: -kv[1]["card"])[:5]
    print(JD({"base": res["configs"]["base"], "resp_only": res["configs"]["resp_only"],
                      "top_by_card": best4}), flush=True)
  Path(args.out).write_text(JD(report, indent=1))


if __name__ == "__main__":
  main()
