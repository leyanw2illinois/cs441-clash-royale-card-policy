"""Replay events -> decision dataset (pure numpy).

Source: self-scraped RoyaleAPI replay exports (data/raw/*.json).  One battle =
both players' plays: card, tick (1/20 s), position (1/1000 tile on an 18 x 32
arena).  Nothing else is recorded (no unit positions / HP / elixir).

A *decision* is one play of the side we look at, from play #5 on, where the
hand is known exactly from the card cycle (hand = deck minus the last four
cards played; next card = the oldest of those four).  The model input is
everything that player could know at that moment:

* context: match time, estimated own / opponent elixir (simulated from the
  plays), time since the last own / opponent play, crowns are NOT available;
* hand (4 cards) + next card;
* history: the last K plays of both sides (who, card, variant, age, cell).

All coordinates are rotated into the KataCR frame: own king tower at y = 31,
x = 0 left.  Left-right mirroring is exposed as an augmentation.
"""
from __future__ import annotations

import glob
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HOG26 = ["cannon", "fireball", "hog-rider", "ice-golem", "ice-spirit", "musketeer", "skeletons", "the-log"]
TOWER_CARDS = {"tower-princess", "cannoneer", "dagger-duchess", "royal-chef"}
SPELLS = {"fireball", "the-log", "zap", "arrows", "poison", "rocket", "lightning", "earthquake", "giant-snowball",
          "barbarian-barrel", "tornado", "freeze", "rage", "graveyard", "goblin-barrel", "royal-delivery", "void",
          "goblin-curse", "vines", "clone", "mirror"}
COST = {
  "archer-queen": 5, "archers": 3, "arrows": 3, "baby-dragon": 4, "balloon": 5, "bandit": 3, "barbarian-barrel": 2,
  "barbarian-hut": 6, "barbarians": 5, "bats": 2, "battle-healer": 4, "battle-ram": 4, "berserker": 2,
  "bomb-tower": 4, "bomber": 2, "boss-bandit": 6, "bowler": 5, "cannon": 3, "cannon-cart": 5, "clone": 3,
  "dark-prince": 4, "dart-goblin": 3, "earthquake": 3, "electro-dragon": 5, "electro-giant": 7, "electro-spirit": 1,
  "electro-wizard": 4, "elite-barbarians": 6, "elixir-collector": 6, "elixir-golem": 3, "executioner": 5,
  "fire-spirit": 1, "fireball": 4, "firecracker": 3, "fisherman": 3, "flying-machine": 4, "freeze": 4, "furnace": 4,
  "giant": 5, "giant-skeleton": 6, "giant-snowball": 2, "goblin-barrel": 3, "goblin-cage": 4, "goblin-curse": 2,
  "goblin-demolisher": 4, "goblin-drill": 4, "goblin-gang": 3, "goblin-giant": 6, "goblin-hut": 4,
  "goblin-machine": 5, "goblins": 2, "goblinstein": 5, "golden-knight": 4, "golem": 8, "graveyard": 5, "guards": 3,
  "heal-spirit": 1, "hog-rider": 4, "hunter": 4, "ice-golem": 2, "ice-spirit": 1, "ice-wizard": 3,
  "inferno-dragon": 4, "inferno-tower": 5, "knight": 3, "lava-hound": 7, "lightning": 6, "little-prince": 3,
  "lumberjack": 4, "magic-archer": 4, "mega-knight": 7, "mega-minion": 3, "mighty-miner": 4, "miner": 3,
  "mini-pekka": 4, "minion-horde": 5, "minions": 3, "mirror": 3, "monk": 5, "mortar": 4, "mother-witch": 4,
  "musketeer": 4, "night-witch": 4, "pekka": 7, "phoenix": 4, "poison": 4, "prince": 5, "princess": 3, "rage": 2,
  "ram-rider": 5, "rascals": 5, "rocket": 6, "royal-delivery": 3, "royal-ghost": 3, "royal-giant": 6,
  "royal-hogs": 5, "royal-recruits": 7, "skeleton-army": 3, "skeleton-barrel": 3, "skeleton-dragons": 4,
  "skeleton-king": 4, "skeletons": 1, "sparky": 6, "spear-goblins": 2, "suspicious-bush": 2, "tesla": 4,
  "the-log": 2, "three-musketeers": 9, "tombstone": 3, "tornado": 3, "valkyrie": 4, "void": 3, "wall-breakers": 2,
  "witch": 5, "wizard": 5, "x-bow": 6, "zap": 2, "zappies": 4,
}
# accounts believed to be the same person (OYASSU alts) -> one player group for player-held-out splits
ALT_GROUPS = {"OYASSU": {"QUYRRCYC0", "QP9JUC8Q2", "CUYPL80CR", "UPR2P0UCR", "GU8QRUYJ", "QUJYQVRGR", "9VC82RPR9",
                         "QJR8CRR89", "8L92C0CGG", "UGCVY999J", "CPJ0YCQ2G", "G2YJGQVU", "V20RG2ULC", "UPVGPVJCU"}}
K_HIST = 40
W, H = 18, 32


def split_card(card):
  """'musketeer-ev1' -> ('musketeer', 1); '-hero' -> 2; plain -> 0."""
  for suf, v in (("-ev1", 1), ("-ev2", 1), ("-hero", 2)):
    if card.endswith(suf):
      return card[: -len(suf)], v
  return card, 0


def cost_of(card):
  return float(COST.get(card, 3))


def elixir_rate(t):
  return (1 if t < 120 else 2 if t < 240 else 3) / 2.8


def player_group(tag):
  tag = tag.lstrip("#")
  for g, tags in ALT_GROUPS.items():
    if tag in tags:
      return g
  return tag


def load_battles(pattern=None):
  pattern = pattern or str(HERE / "data" / "raw" / "*.json")
  battles = {}
  for f in sorted(glob.glob(pattern)):
    d = json.load(open(f))
    for b in (d["battles"] if isinstance(d, dict) else d):
      if b.get("events"):
        battles.setdefault(b["battle_tag"], b)
  return battles


def side_view(b, side):
  """Events of one battle from ``side``'s point of view.  Returns None for unusable battles."""
  deck_key, opp_key = ("team_deck", "opp_deck") if side == "team" else ("opp_deck", "team_deck")
  if opp_key not in b and "opponent_deck" in b:      # older export schema
    deck_key, opp_key = ("team_deck", "opponent_deck") if side == "team" else ("opponent_deck", "team_deck")
  deck = [split_card(c) for c in b[deck_key] if split_card(c)[0] not in TOWER_CARDS]
  if len(deck) != 8 or len({c for c, _ in deck}) != 8:
    return None
  ev = [e for e in b["events"] if e.get("card") and not e.get("is_ability") and e.get("x") is not None]
  ev.sort(key=lambda e: e["t_tick"])
  team_troop_y = [e["y"] for e in ev if e["side"] == "team" and split_card(e["card"])[0] not in SPELLS]
  if len(team_troop_y) < 3:
    return None
  team_low = float(np.median(team_troop_y)) < 16000      # team's troops at low y in replay coords
  flip = team_low if side == "team" else not team_low     # rotate so that OUR side ends up at high y
  out = []
  for e in ev:
    card, var = split_card(e["card"])
    x, y = int(e["x"]) // 1000, int(e["y"]) // 1000
    if flip:
      x, y = W - 1 - x, H - 1 - y
    out.append((e["t_tick"] / 20.0, 0 if e["side"] == side else 1, card, var, min(max(x, 0), W - 1), min(max(y, 0), H - 1)))
  tag = (b.get("team_tag") or b.get("player_tag") or "team") if side == "team" else (b.get("opponent_tag") or "opponent")
  return {"battle": b["battle_tag"], "side": side, "player": player_group(tag), "deck": dict(deck),
          "events": out, "time_unix": b.get("battle_time_unix", 0),
          "is_hog26": {c for c, _ in deck} == set(HOG26)}


def decisions_of(view, k_hist=K_HIST):
  """List of decision dicts for one side view (see module docstring)."""
  deck = view["deck"]
  el = [5.0, 5.0]
  t_prev = 0.0
  own_plays, hist, out = [], [], []
  last_t = [0.0, 0.0]
  for (t, who, card, var, x, y) in view["events"]:
    for k in (0, 1):
      el[k] = min(10.0, el[k] + (t - t_prev) * elixir_rate(t))
    t_prev = t
    if who == 0:
      if card not in deck:                 # mirror etc.: the cycle is no longer certain
        own_plays.append(None)
      else:
        recent = own_plays[-4:]
        if len(own_plays) >= 4 and None not in recent and len(set(recent)) == 4 and card not in recent:
          hand = [c for c in deck if c not in recent]
          out.append({
            "battle": view["battle"], "side": view["side"], "player": view["player"], "is_hog26": view["is_hog26"],
            "t": t, "e_own": el[0], "e_opp": el[1], "dt_own": t - last_t[0], "dt_opp": t - last_t[1],
            "hand": hand, "hand_var": [deck[c] for c in hand], "next": recent[0], "label": hand.index(card),
            "card": card, "cell": (x, y), "hist": hist[-k_hist:], "n_own": len(own_plays),
            "n_opp": sum(1 for h in hist if h[1] == 1),
          })
        own_plays.append(card)
    el[who] = max(0.0, el[who] - cost_of(card))
    last_t[who] = t
    hist.append((t, who, card, var, x, y))
  return out


def build_decisions(battles, hog_only=False):
  D = []
  for b in battles.values():
    for side in ("team", "opponent"):
      v = side_view(b, side)
      if v is None or (hog_only and not v["is_hog26"]):
        continue
      D += decisions_of(v)
  return D


class Vocab:
  def __init__(self, D=(), min_count=3, cards=None):
    if cards is not None:                    # restore a saved vocabulary
      self.cards = list(cards)
      self.idx = {c: i for i, c in enumerate(self.cards)}
      return
    cnt = Counter()
    for d in D:
      cnt.update(d["hand"])
      cnt.update(h[2] for h in d["hist"])
    self.cards = ["<pad>", "<unk>"] + sorted(c for c, n in cnt.items() if n >= min_count)
    self.idx = {c: i for i, c in enumerate(self.cards)}

  def __call__(self, card):
    return self.idx.get(card, 1)

  def __len__(self):
    return len(self.cards)


AGE_EDGES = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6.5, 8, 10, 13, 16, 20, 25, 32, 45, 60, 90])


def tensorize(D, vocab, k_hist=K_HIST):
  """Arrays for the transformer.  History is right-aligned (most recent last); pad card = 0."""
  n = len(D)
  A = {
    "h_card": np.zeros((n, k_hist), np.int64), "h_who": np.zeros((n, k_hist), np.int64),
    "h_var": np.zeros((n, k_hist), np.int64), "h_age": np.zeros((n, k_hist), np.int64),
    "h_x": np.zeros((n, k_hist), np.int64), "h_y": np.zeros((n, k_hist), np.int64),
    "h_rank": np.zeros((n, k_hist), np.int64), "h_agef": np.zeros((n, k_hist), np.float32),
    "hand": np.zeros((n, 4), np.int64), "hand_var": np.zeros((n, 4), np.int64), "next": np.zeros(n, np.int64),
    "ctx": np.zeros((n, 12), np.float32), "label": np.zeros(n, np.int64),
    "x": np.zeros(n, np.int64), "y": np.zeros(n, np.int64), "hog": np.zeros(n, bool),
  }
  for i, d in enumerate(D):
    hist = d["hist"]
    off = k_hist - len(hist)
    rank = [0, 0]
    ranks = []
    for h in reversed(hist):                # rank among the same side's plays, 1 = most recent
      rank[h[1]] += 1
      ranks.append(min(rank[h[1]], 12))
    ranks.reverse()
    for j, (t, who, card, var, x, y) in enumerate(hist):
      k = off + j
      age = d["t"] - t
      A["h_card"][i, k] = vocab(card); A["h_who"][i, k] = who + 1; A["h_var"][i, k] = var
      A["h_age"][i, k] = 1 + int(np.searchsorted(AGE_EDGES, age)); A["h_agef"][i, k] = min(age, 60.0) / 60.0
      A["h_x"][i, k] = x + 1; A["h_y"][i, k] = y + 1; A["h_rank"][i, k] = ranks[j]
    A["hand"][i] = [vocab(c) for c in d["hand"]]; A["hand_var"][i] = d["hand_var"]; A["next"][i] = vocab(d["next"])
    t = d["t"]
    A["ctx"][i] = [t / 300.0, t < 120, 120 <= t < 180, 180 <= t < 240, t >= 240, d["e_own"] / 10.0, d["e_opp"] / 10.0,
                   min(d["dt_own"], 30) / 30.0, min(d["dt_opp"], 30) / 30.0, min(d["n_own"], 80) / 80.0,
                   min(d["n_opp"], 80) / 80.0, 1.0]
    A["label"][i] = d["label"]; A["x"][i], A["y"][i] = d["cell"]; A["hog"][i] = d["is_hog26"]
  return A


def fold_of(D, k=5, by="battle", seed=0):
  """Deterministic group folds: all decisions of one battle (or one player group) share a fold."""
  keys = sorted({d[by] for d in D})
  rng = np.random.default_rng(seed)
  perm = rng.permutation(len(keys))
  if by == "player":                        # balance folds by decision count (a few players dominate)
    cnt = Counter(d[by] for d in D)
    order = sorted(keys, key=lambda p: -cnt[p])
    load = [0] * k
    assign = {}
    for p in order:
      j = int(np.argmin(load)); assign[p] = j; load[j] += cnt[p]
  else:
    assign = {keys[i]: int(perm[i] % k) for i in range(len(keys))}
  return np.array([assign[d[by]] for d in D])


if __name__ == "__main__":
  B = load_battles()
  D = build_decisions(B)
  hog = [d for d in D if d["is_hog26"]]
  print(json.dumps({"battles": len(B), "decisions_all": len(D), "decisions_hog26": len(hog),
                    "players_hog26": len({d["player"] for d in hog}),
                    "games_hog26": len({(d["battle"], d["side"]) for d in hog}),
                    "card_share_hog26": {c: round(n / len(hog), 3) for c, n in Counter(d["card"] for d in hog).most_common()}}))


# ---------------------------------------------------------------- opponent-stream corruption (for robustness training)
DETECTABLE_SPELLS = {"barbarian-barrel", "graveyard", "poison", "goblin-barrel"}


def corrupt_opp(view, rng, p_miss=0.5, p_miss_spell=0.95, fp_per_truth=0.35, lag=(0.2, 1.2), pos_sigma=1.0,
                fp_cards=None):
  """Copy of ``view`` whose OPPONENT plays look like the output of our vision detector (measured on our own
  recorded games: precision ~0.58, recall ~0.48): plays are missed (spells almost always), seen late, slightly
  misplaced, and spurious plays of random cards are inserted.  Own plays are untouched."""
  ev = view["events"]
  opp = [e for e in ev if e[1] == 1]
  out = [e for e in ev if e[1] == 0]
  t_end = ev[-1][0] if ev else 0.0
  for (t, who, card, var, x, y) in opp:
    pm = p_miss_spell if (card in SPELLS and card not in DETECTABLE_SPELLS) else p_miss
    if rng.random() < pm:
      continue
    out.append((t + rng.uniform(*lag), 1, card, 0, int(np.clip(round(x + rng.normal(0, pos_sigma)), 0, W - 1)),
                int(np.clip(round(y + rng.normal(0, pos_sigma)), 0, H - 1))))
  n_fp = rng.poisson(fp_per_truth * len(opp))
  for _ in range(n_fp):
    card = fp_cards[rng.integers(len(fp_cards))] if fp_cards else "skeletons"
    out.append((rng.uniform(0, t_end), 1, card, 0, int(rng.integers(0, W)), int(rng.integers(0, 20))))
  out.sort(key=lambda e: e[0])
  return {**view, "events": out}


def build_noisy_decisions(battles, seed=0, **kw):
  rng = np.random.default_rng(seed)
  views = [v for b in battles.values() for side in ("team", "opponent") for v in [side_view(b, side)] if v is not None]
  fp_cards = [e[2] for v in views for e in v["events"] if e[1] == 1 and e[2] not in SPELLS]
  D = []
  for v in views:
    D += decisions_of(corrupt_opp(v, rng, fp_cards=fp_cards, **kw))
  return D


# ---------------------------------------------------------------- external corpus (training only)
def load_compact(path, exclude_tags=()):
  """Battles converted from the public HF corpus Cochon123/clash-royale-replays (convert_hf.py on the server):
  one JSON per line, events = [side(0 team / 1 opp), card, t_tick, x, y].  Decks are not recorded there, so a
  side's deck is the set of cards it played (usable as a decision side only when that is exactly 8 cards).
  ``exclude_tags``: battle tags of our own scrape, so the self-collected evaluation data never leaks into training."""
  import gzip
  exclude = set(exclude_tags)
  battles = {}
  with gzip.open(path, "rt") as f:
    for line in f:
      r = json.loads(line)
      tag = r["battle_tag"]
      if not tag or tag in exclude or tag in battles:
        continue
      battles[tag] = compact_to_battle(r)
  return battles


def compact_to_battle(r):
  return {
    "battle_tag": r["battle_tag"], "battle_time_unix": 0, "team_tag": r.get("team_tag") or "team",
    "opponent_tag": r.get("opponent_tag") or "opponent", "team_deck": r["team_cards"], "opp_deck": r["opp_cards"],
    "events": [{"side": "team" if s == 0 else "opponent", "card": c, "is_ability": False, "t_tick": t, "x": x, "y": y}
               for s, c, t, x, y in r["events"]],
  }


# compact dtypes: millions of decisions must fit in RAM / on the GPU
DTYPES = {"h_card": np.int16, "h_who": np.int8, "h_var": np.int8, "h_age": np.int8, "h_x": np.int8, "h_y": np.int8,
          "h_rank": np.int8, "h_agef": np.float16, "hand": np.int16, "hand_var": np.int8, "next": np.int16,
          "ctx": np.float32, "label": np.int8, "x": np.int8, "y": np.int8, "hog": np.bool_}


def shrink(A):
  return {k: v.astype(DTYPES[k]) for k, v in A.items()}
