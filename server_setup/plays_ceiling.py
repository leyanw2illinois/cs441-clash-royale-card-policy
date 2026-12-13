"""How predictable are top Hog 2.6 players from the play sequence alone?  (ceiling study)

Input: RoyaleAPI replay exports (hog26_top_partNN.json from the Chrome scraper):
both sides' plays with card, tick (1/20 s) and position (1/1000 tile).

For every Hog 2.6 side and every own play after the first four, the hand is
known exactly (Clash Royale cycle: hand = deck minus the last four cards
played), so the decision is "which of these 4 cards, where".  Context
features: elixir estimates (both sides, simulated from plays), game phase,
time since own / opponent last play, opponent's last two plays (card, lane,
depth, age), own last play, revealed opponent cards.

Reported (card choice among the 4 cards in hand):
* uniform 25%; prior (deck frequencies);
* softmax regression evaluated (a) on held-out GAMES of players seen in
  training and (b) on held-out PLAYERS (leave-players-out) -> the gap is the
  player-style part, (b) is what any single imitation policy can expect;
* per-situation agreement: for frequent coarse situations (opp last card +
  lane + depth, elixir bucket) the share of the modal response across
  players = a direct "do top players agree?" number.
Placement: within-1 agreement with the per-(card, situation) modal cell.

Pure numpy (runs on the Mac).  Usage: plays_ceiling.py OUT.json FILE.json [...]
"""
import os
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from opp_features import cost_of, elixir_rate  # noqa: E402

DECK = ["cannon", "fireball", "hog-rider", "ice-golem", "ice-spirit", "musketeer", "skeletons", "the-log"]
DI = {c: i for i, c in enumerate(DECK)}
SPELLS = {"fireball", "the-log", "zap", "arrows", "poison", "rocket", "lightning", "earthquake", "giant-snowball",
          "barbarian-barrel", "tornado", "freeze", "rage", "graveyard", "goblin-barrel", "royal-delivery", "void",
          "goblin-curse", "vines", "clone", "mirror"}


def base(card):
  for suf in ("-ev1", "-ev2", "-hero"):
    if card and card.endswith(suf):
      return card[: -len(suf)]
  return card


def is_hog_deck(deck):
  c = [base(x) for x in deck if not x.startswith("tower-") and x not in ("cannoneer", "dagger-duchess", "royal-chef")]
  return len(c) == 8 and set(c) == set(DECK)


def battle_sides(b):
  out = []
  for side, deck, flag in (("team", b["team_deck"], b.get("team_hog")), ("opponent", b["opp_deck"], b.get("opp_hog"))):
    if flag or is_hog_deck(deck):
      out.append(side)
  return out


def decisions(b, side, player):
  ev = sorted([e for e in b["events"] if e.get("card") and not e.get("is_ability") and e.get("x") is not None],
              key=lambda e: e["t_tick"])
  own = [e for e in ev if e["side"] == side]
  opp = [e for e in ev if e["side"] != side]
  troops = [e["y"] for e in own if base(e["card"]) not in SPELLS]
  if len(own) < 6 or not troops:
    return []
  flip = np.median(troops) < 16000          # own troops at low y -> rotate so own side is high y (KataCR frame)
  cell = lambda e: ((17 - e["x"] // 1000, 31 - e["y"] // 1000) if flip else (e["x"] // 1000, e["y"] // 1000))
  # elixir simulation (both sides) over the merged timeline
  el = {"own": 5.0, "opp": 5.0}; t_prev = 0.0
  seq = []
  for e in ev:
    t = e["t_tick"] / 20.0
    for k in el:
      el[k] = min(10.0, el[k] + (t - t_prev) * elixir_rate(t))
    t_prev = t
    who = "own" if e["side"] == side else "opp"
    seq.append((e, who, el["own"], el["opp"]))
    el[who] = max(0.0, el[who] - cost_of(base(e["card"])))
  out = []
  own_hist, opp_hist = [], []
  for e, who, e_own, e_opp in seq:
    t = e["t_tick"] / 20.0
    if who == "opp":
      opp_hist.append((t, base(e["card"]), cell(e)))
      continue
    card = base(e["card"])
    if card not in DI:
      return []                                # mirror/odd data
    if len(own_hist) >= 4:
      recent = {c for _, c, _ in own_hist[-4:]}
      hand = [c for c in DECK if c not in recent]
      if len(hand) == 4 and card in hand:
        out.append({"player": player, "battle": b["battle_tag"], "t": t, "hand": hand, "card": card,
                    "cell": cell(e), "e_own": e_own, "e_opp": e_opp,
                    "own_last": own_hist[-1], "opp_last": opp_hist[-2:], "opp_seen": sorted({c for _, c, _ in opp_hist})})
    own_hist.append((t, card, cell(e)))
  return out


def lane(x):
  return "L" if x <= 7 else ("R" if x >= 10 else "C")


def depth(y):  # own-perspective arena y: 0 enemy king .. 31 own king; river ~15-16
  return "their" if y <= 13 else ("bridge" if y <= 18 else "ours")


def situation(d):
  if d["opp_last"] and d["t"] - d["opp_last"][-1][0] <= 6.0:
    t0, c, (x, y) = d["opp_last"][-1]
    return f"react:{c}:{lane(x)}:{depth(y)}"
  return f"free:e{min(int(d['e_own'] // 3), 3)}"


# ---------------------------------------------------------------- features
def build_vocab(D):
  cnt = Counter(c for d in D for _, c, _ in d["opp_last"])
  return {c: i for i, (c, n) in enumerate(cnt.most_common()) if n >= 5}


def featurize(d, V):
  nv = len(V) + 1
  f = []
  oh = lambda i, n: [1.0 if k == i else 0.0 for k in range(n)]
  f += oh(min(int(round(d["e_own"])), 10), 11) + [d["e_own"] / 10]
  f += oh(min(int(round(d["e_opp"])), 10), 11) + [d["e_opp"] / 10]
  f += oh(0 if d["t"] < 60 else 1 if d["t"] < 120 else 2 if d["t"] < 180 else 3, 4)
  dt_own = d["t"] - d["own_last"][0]
  f += oh(min(int(dt_own // 2), 5), 6)
  f += oh(DI[d["own_last"][1]], 8)
  for k in (1, 2):
    if len(d["opp_last"]) >= k:
      t0, c, (x, y) = d["opp_last"][-k]
      age = d["t"] - t0
      f += oh(V.get(c, len(V)), nv) + oh("LCR".index(lane(x)), 3) + oh(["their", "bridge", "ours"].index(depth(y)), 3)
      f += oh(min(int(age // 2), 5), 6)
    else:
      f += [0.0] * (nv + 3 + 3 + 6)
  seen = [0.0] * nv
  for c in d["opp_seen"]:
    seen[V.get(c, len(V))] = 1.0
  f += seen
  return np.asarray(f, np.float32)


def train_softmax(X, Y, M, epochs=60, lr=0.05, l2=1e-3, seed=0):
  """Per-card linear scores (8 cards), softmax restricted to the hand mask M (n, 8)."""
  rng = np.random.default_rng(seed)
  n, f = X.shape
  W = np.zeros((f, 8), np.float32); bvec = np.zeros(8, np.float32)
  mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(bvec); vb = np.zeros_like(bvec)
  step = 0
  for _ in range(epochs):
    for idx in np.array_split(rng.permutation(n), max(1, n // 256)):
      z = X[idx] @ W + bvec
      z = np.where(M[idx], z, -1e9)
      z -= z.max(1, keepdims=True)
      p = np.exp(z); p /= p.sum(1, keepdims=True)
      p[np.arange(len(idx)), Y[idx]] -= 1
      gW = X[idx].T @ p / len(idx) + l2 * W; gb = p.mean(0)
      step += 1
      for g, m, v, par in ((gW, mW, vW, W), (gb, mb, vb, bvec)):
        m *= 0.9; m += 0.1 * g; v *= 0.999; v += 0.001 * g * g
        par -= lr * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
  return W, bvec


def acc(W, bvec, X, Y, M):
  z = np.where(M, X @ W + bvec, -1e9)
  return float((z.argmax(1) == Y).mean())


def main():
  out_path, files = sys.argv[1], sys.argv[2:]
  battles = {}
  for f in files:
    for b in json.load(open(f)):
      battles[b["battle_tag"]] = b
  D = []
  for b in battles.values():
    for side in battle_sides(b):
      player = b["team_tag"] if side == "team" else b["opponent_tag"]
      D += decisions(b, side, player)
  only = {t.strip().lstrip("#") for t in os.environ.get("ONLY_PLAYERS", "").split(",") if t.strip()}
  if only:
    D = [d for d in D if d["player"].lstrip("#") in only]
  players = Counter(d["player"] for d in D)
  rep = {"battles": len(battles), "decisions": len(D), "players": len(players),
         "games": len({(d["battle"], d["player"]) for d in D})}
  if len(D) < 200:
    print(json.dumps(rep)); return
  V = build_vocab(D)
  X = np.stack([featurize(d, V) for d in D]); Y = np.array([DI[d["card"]] for d in D])
  M = np.array([[c in d["hand"] for c in DECK] for d in D])
  prior = Counter(d["card"] for d in D)
  rep["uniform"] = 0.25
  rep["prior_in_hand"] = float(np.mean([max(d["hand"], key=lambda c: prior[c]) == d["card"] for d in D]))
  rng = np.random.default_rng(0)
  # (a) game-held-out (players overlap) vs (b) player-held-out, 5 folds each
  games = sorted({(d["battle"], d["player"]) for d in D}); plist = sorted(players)
  gfold = {games[k]: v for k, v in zip(range(len(games)), rng.permutation(len(games)) % 5)}
  pfold = {p: v for p, v in zip(plist, rng.permutation(len(plist)) % 5)}
  for name, fold in (("game_heldout", lambda d: gfold[(d["battle"], d["player"])]),
                     ("player_heldout", lambda d: pfold[d["player"]])):
    F = np.array([fold(d) for d in D]); accs = []; tr_accs = []
    for k in range(5):
      tr, te = F != k, F == k
      if te.sum() == 0:
        continue
      W, bv = train_softmax(X[tr], Y[tr], M[tr])
      accs.append((acc(W, bv, X[te], Y[te], M[te]), int(te.sum())))
      tr_accs.append(acc(W, bv, X[tr], Y[tr], M[tr]))
    rep[f"card_acc_{name}"] = round(sum(a * n for a, n in accs) / sum(n for _, n in accs), 4)
    rep[f"card_acc_{name}_train"] = round(float(np.mean(tr_accs)), 4)
  # per-situation agreement across players (situations with >= 30 decisions and >= 5 players)
  sit = defaultdict(list)
  for d in D:
    sit[(situation(d), tuple(d["hand"]))].append(d)
  agree, n_tot, rows = 0, 0, []
  for k, L in sit.items():
    if len(L) >= 15 and len({d["player"] for d in L}) >= 4:
      c = Counter(d["card"] for d in L).most_common()
      agree += c[0][1]; n_tot += len(L)
      rows.append((len(L), k[0], "/".join(k[1]), c[:3]))
  rep["situation_modal_agreement"] = round(agree / n_tot, 4) if n_tot else None
  rep["situation_coverage"] = round(n_tot / len(D), 4)
  rep["top_situations"] = [list(r) for r in sorted(rows, reverse=True)[:15]]
  # placement: modal cell per (card, situation) estimated on other players -> within-1 rate
  wi, nn = 0, 0
  for d in D:
    L = [e for e in sit[(situation(d), tuple(d["hand"]))] if e["card"] == d["card"] and e["player"] != d["player"]]
    if len(L) < 5:
      L = [e for e in D if e["card"] == d["card"] and situation(e) == situation(d) and e["player"] != d["player"]][:400]
    if len(L) < 5:
      continue
    mode = Counter(e["cell"] for e in L).most_common(1)[0][0]
    wi += max(abs(mode[0] - d["cell"][0]), abs(mode[1] - d["cell"][1])) <= 1; nn += 1
  rep["placement_within1_modal_other_players"] = round(wi / nn, 4) if nn else None
  rep["placement_n"] = nn
  rep["card_share"] = {c: round(n / len(D), 3) for c, n in prior.most_common()}
  Path(out_path).write_text(json.dumps(rep, indent=1))
  print(json.dumps({k: v for k, v in rep.items() if k != "top_situations"}))


if __name__ == "__main__":
  main()
