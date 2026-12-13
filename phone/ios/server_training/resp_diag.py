"""Why the counter-play prior did not help on the held-out video plays -- diagnostics + targeted variants.

1. Opponent-play detection on video vs RoyaleAPI truth statistics: plays per minute, card mix, threats.
2. Classic counter situations (threat played <= 3 s ago, its counter in hand): how often the pro, ft2a_e2 and
   the JSON response model pick the counter.  JSON reference: the pro picks it ~46 %.
3. Variants (card / cw1_live on all plays and on the counter subset):
   * resp_x  : response model with opponent card x age / depth crosses, applied <= 3 s after an opponent play
   * pairs   : the same, but applied only in classic counter situations
   * pairs+pl: pairs + response placement prior P(cell | counter card, threat lane) from the JSON for the counter
Usage: resp_diag.py --json F.json [...] --royale-hist H.json --out OUT.json NAME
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
from resp_study import FPS, JD, PHASE, episode_context, json_decisions, phase_oh, resp_probs  # noqa: E402

PAIRS = {"hog-rider": "cannon", "battle-ram": "cannon", "ram-rider": "cannon", "giant": "cannon",
         "royal-giant": "cannon", "goblin-barrel": "the-log", "goblin-gang": "the-log", "balloon": "musketeer"}
REACT_S = 3.0


def cross(d, V):
  nv = len(V) + 1
  f = np.zeros(nv * 6, np.float32)
  if d["opp_last"]:
    t0, c, (x, y) = d["opp_last"][-1]
    ci, age = V.get(c, len(V)), d["t"] - t0
    f[ci * 3 + (0 if age <= 2 else 1 if age <= 5 else 2)] = 1
    f[nv * 3 + ci * 3 + ["their", "bridge", "ours"].index(pc.depth(y))] = 1
  return f


def feat(d, V, game_t=None):
  f = pc.featurize(d, V)
  if game_t is not None:
    f[PHASE] = phase_oh(game_t)
  return np.concatenate([f, cross(d, V)])


def counter_of(d):
  if d["opp_last"] and d["t"] - d["opp_last"][-1][0] <= REACT_S:
    c = PAIRS.get(d["opp_last"][-1][1])
    if c and c in d["hand"]:
      return c, pc.lane(d["opp_last"][-1][2][0])
  return None


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--json", nargs="+", required=True)
  p.add_argument("--val-cache", default=str(Path.home() / "katacr-reproduction/data/compact_val_n50"))
  p.add_argument("--katacr", default=str(Path.home() / "katacr-reproduction/KataCR"))
  p.add_argument("--royale-hist", required=True)
  p.add_argument("--splits", type=int, default=50)
  p.add_argument("--detector-version", type=int, default=1)
  p.add_argument("--out", required=True)
  p.add_argument("name")
  args = p.parse_args()
  rep = {}
  # ---------------- JSON side
  battles = {}
  for f in args.json:
    for b in json.load(open(f)):
      battles[b["battle_tag"]] = b
  _, D = json_decisions(args.json)
  V = pc.build_vocab(D)
  X = np.stack([feat(d, V) for d in D]); Y = np.array([pc.DI[d["card"]] for d in D])
  M = np.array([[c in d["hand"] for c in pc.DECK] for d in D])
  W, bv = pc.train_softmax(X, Y, M)
  opp_cnt, minutes = Counter(), 0.0
  for b in battles.values():
    if len([e for e in b["events"] if e.get("t_tick") is not None]) < 10:
      continue
    for side in pc.battle_sides(b):
      ev = [e for e in b["events"] if e.get("card") and not e.get("is_ability") and e["side"] != side]
      opp_cnt.update(pc.base(e["card"]) for e in ev)
      minutes += max(e["t_tick"] for e in b["events"] if e.get("t_tick") is not None) / 20 / 60
  # response placement prior: counter card placements by threat lane (both mirrors)
  PL = {}
  for d in D:
    k = counter_of(d)
    if k and d["card"] == k[0]:
      x, y = d["cell"]
      for xx, ln in ((x, k[1]), (17 - x, {"L": "R", "R": "L", "C": "C"}[k[1]])):
        PL.setdefault((k[0], ln), np.zeros((32, 18)))[y, xx] += 1
  PL = {k: (h + 0.5) / (h + 0.5).sum() for k, h in PL.items()}
  sub = [d for d in D if counter_of(d)]
  rep["json"] = {"opp_plays_per_min": round(sum(opp_cnt.values()) / minutes, 2),
                 "opp_card_share_top": [(c, round(n / sum(opp_cnt.values()), 3)) for c, n in opp_cnt.most_common(15)],
                 "threat_share": {c: round(opp_cnt[c] / sum(opp_cnt.values()), 4) for c in PAIRS},
                 "counter_situations": len(sub), "counter_situation_share": round(len(sub) / len(D), 3),
                 "pro_picks_counter": round(float(np.mean([d["card"] == counter_of(d)[0] for d in sub])), 3)}
  print(JD(rep["json"]), flush=True)
  # ---------------- video side
  sys.path.insert(0, args.katacr)
  from katacr.constants.label_list import unit_list
  from ens_decode_study import base, is_fh, load_rows
  from poe_cv_study import ENEMY_HALF, MIN_OWN_Y, decode_cell, make_priors
  royale = {c: np.array(h, float) for c, h in json.load(open(args.royale_hist))["cards"].items()}
  P = make_priors({}, royale, 0.5)
  dcfg = {"mode": "poe", "src": "royale", "beta": 2.0, "window": False, "legal": True}
  files = sorted(Path(args.val_cache).glob("*.npz"))
  lens = [np.load(f)["cards"].shape[0] for f in files]
  frame_off = dict(zip([f.name for f in files], np.cumsum([0] + lens)[:-1]))
  rows = [r for r in load_rows(args.name).values() if r["kind"] == "play" and r["stride"] == 3 and is_fh(r["episode"])]
  ctx, det_cnt, vid_min = {}, Counter(), 0.0
  info = []
  for r in rows:
    ep = r["episode"]
    if ep not in ctx:
      e = dict(np.load(Path(args.val_cache) / ep))
      opp, el = episode_context(e, unit_list, args.detector_version)
      det_cnt.update(c for _, _, c, _ in opp); vid_min += len(e["cards"]) / FPS / 60
      own = [(i, base(e["cards"][i][e["act_sel"][i]]), (int(e["act_xy"][i][0]), int(e["act_xy"][i][1])))
             for i in range(len(e["cards"])) if e["act_sel"][i]]
      ctx[ep] = (e, opp, el, own)
    e, opp, el, own = ctx[ep]
    a = r["anchor"] - frame_off[ep]
    own_prev = [o for o in own if o[0] < a and o[1] in pc.DI]
    seen = [o for o in opp if o[0] <= a]
    hand = r["hand"][1:5]
    if not own_prev:
      info.append(None); continue
    d = {"t": a / FPS, "hand": hand, "e_own": float(e["elixir"][a]) if e["elixir"][a] >= 0 else 5.0,
         "e_opp": float(el[a]), "own_last": (own_prev[-1][0] / FPS, own_prev[-1][1], own_prev[-1][2]),
         "opp_last": [(t0, c, cell) for _, t0, c, cell in seen[-2:]], "opp_seen": sorted({c for _, _, c, _ in seen})}
    pr = resp_probs(W, bv, feat(d, V, float(e["time"][a])), np.array([c in hand for c in pc.DECK]))
    p_slot = np.array([pr[pc.DI[c]] if c in pc.DI else 0.0 for c in hand])
    react = bool(seen) and d["t"] - seen[-1][1] <= REACT_S
    info.append({"p": p_slot, "react": react, "counter": counter_of(d)})
  tot = sum(det_cnt.values())
  rep["video"] = {"detected_opp_plays_per_min": round(tot / vid_min, 2),
                  "detected_card_share_top": [(c, round(n / tot, 3)) for c, n in det_cnt.most_common(15)],
                  "threat_share": {c: round(det_cnt[c] / tot, 4) for c in PAIRS}}
  cs = [(r, i) for r, i in zip(rows, info) if i and i["counter"]]
  pick = lambda r: r["hand"][int(np.argmax(r["p_sel"])) + 1]
  rep["video"]["counter_situations"] = len(cs)
  rep["video"]["pro_picks_counter"] = round(float(np.mean([r["expert_card"] == i["counter"][0] for r, i in cs])), 3) if cs else None
  rep["video"]["ft2a_picks_counter"] = round(float(np.mean([pick(r) == i["counter"][0] for r, i in cs])), 3) if cs else None
  rep["video"]["resp_picks_counter"] = round(float(np.mean([r["hand"][int(np.argmax(i["p"])) + 1] == i["counter"][0] for r, i in cs])), 3) if cs else None
  rep["video"]["pro_picks_counter_given_ft2a_does"] = round(float(np.mean([r["expert_card"] == i["counter"][0] for r, i in cs if pick(r) == i["counter"][0]] or [0])), 3)
  print(JD(rep["video"]), flush=True)

  def score(w, mode, placement):
    out = []
    for r, i in zip(rows, info):
      ls = np.log(np.asarray(r["p_sel"], float) + 1e-9)
      on = i is not None and w and ((mode == "react" and i["react"]) or (mode == "pairs" and i["counter"]))
      if on:
        ls = ls + w * np.log(i["p"] + 1e-6)
      card = r["hand"][int(np.argmax(ls)) + 1]
      py, px = np.asarray(r["p_y"], float), np.asarray(r["p_x"], float)
      if placement and i and i["counter"] and card == i["counter"][0] and (card, i["counter"][1]) in PL:
        J = np.outer(py, px) * PL[(card, i["counter"][1])] ** 2.0
        if card not in ENEMY_HALF:
          J[:MIN_OWN_Y] = -np.inf
        y, x = np.unravel_index(int(np.argmax(J)), J.shape)
      else:
        x, y = decode_cell(py, px, card, dcfg, P)
      ok = card == r["expert_card"]
      live = ok and max(abs(x - r["expert_x"]), abs(y - r["expert_y"])) <= 1 and (y >= MIN_OWN_Y or card in ENEMY_HALF)
      out.append((ok, live))
    return np.array(out, float)

  C = {"base": (0, "react", False), "base+pl": (0, "react", True)}
  for w in (0.25, 0.5, 1.0, 2.0):
    C[f"react_x_w{w}"] = (w, "react", False)
    C[f"pairs_w{w}"] = (w, "pairs", False)
    C[f"pairs_w{w}+pl"] = (w, "pairs", True)
  F = {k: score(*v) for k, v in C.items()}
  csm = np.array([bool(i and i["counter"]) for i in info])
  eps = sorted({r["episode"] for r in rows}); ep_ix = np.array([eps.index(r["episode"]) for r in rows])
  rng = np.random.default_rng(0)
  rep["variants"] = {}
  for k, v in F.items():
    dd = v[:, 1] - F["base"][:, 1]
    sums = np.bincount(ep_ix, dd, len(eps)); cnt = np.bincount(ep_ix, None, len(eps))
    se = float(np.std([sums[ix].sum() / cnt[ix].sum() for ix in (rng.integers(0, len(eps), len(eps)) for _ in range(400))]))
    rep["variants"][k] = {"card": round(v[:, 0].mean(), 4), "cw1_live": round(v[:, 1].mean(), 4),
                          "d_cw1_live": round(dd.mean(), 4), "se": round(se, 4),
                          "counter_card": round(v[csm, 0].mean(), 3) if csm.any() else None,
                          "counter_cw1_live": round(v[csm, 1].mean(), 3) if csm.any() else None}
  cand = [k for k in C if k != "base"]
  cv, cvb, picks = [], [], Counter()
  for s in range(args.splits):
    perm = np.random.default_rng(100 + s).permutation(len(eps))
    half = np.zeros(len(eps), bool); half[perm[: len(eps) // 2]] = True
    for fold in (half, ~half):
      tr, te = fold[ep_ix], ~fold[ep_ix]
      best = max(cand, key=lambda k: F[k][tr, 1].mean() + 1e-3 * F[k][tr, 0].mean())
      picks[best] += 1
      cv.append(F[best][te].mean(0)); cvb.append(F["base"][te].mean(0))
  rep["cv"] = {"card": round(float(np.mean(cv, 0)[0]), 4), "cw1_live": round(float(np.mean(cv, 0)[1]), 4),
               "base_card": round(float(np.mean(cvb, 0)[0]), 4), "base_cw1_live": round(float(np.mean(cvb, 0)[1]), 4),
               "picked": picks.most_common(4)}
  rep["counter_rows"] = int(csm.sum())
  print(JD({k: v for k, v in rep.items() if k in ("cv", "counter_rows")}), flush=True)
  Path(args.out).write_text(JD(rep, indent=1))


if __name__ == "__main__":
  main()
