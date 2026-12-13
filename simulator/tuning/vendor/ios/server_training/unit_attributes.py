"""Static, coarse Clash Royale attributes for KataCR's 155 unit labels.

Purpose: give the policy shared facts about rarely seen opponent units (a
Giant only hits buildings, a Balloon flies, a Valkyrie splashes ...) so
behaviour learnt against common units can transfer.  Tiers are deliberately
coarse (level-independent); exact stats are not needed and change with
balance patches.

Columns (ATTR_NAMES): kind one-hot (ui, tower, troop, building, spell),
flying, targets (ground-only, air+ground, buildings-only, none), ranged,
splash, elixir cost / 10, hitpoint tier / 2 (0 low, 1 mid, 2 tank),
speed tier / 3 (0 none, 1 slow, 2 medium, 3 fast/very fast).
Sub-units carry their card's cost (golemite 8, lava pup 7, ...).
Row ``len(unit_list)`` (index -1 after wrapping) is all zeros: the author's
encoding for "no class".
"""

ATTR_NAMES = ("ui", "tower", "troop", "building", "spell", "flying", "tgt_ground", "tgt_air_ground",
              "tgt_buildings", "no_attack", "ranged", "splash", "cost", "hp_tier", "speed_tier")

# name: (kind, flying, target, ranged, splash, cost, hp_tier, speed_tier)
# kind: u=ui t=tower r=troop b=building s=spell ; target: g, a (air+ground), b (buildings), n (none)
U = {
  "king-tower": ("t", 0, "a", 1, 0, 0, 2, 0), "queen-tower": ("t", 0, "a", 1, 0, 0, 2, 0),
  "cannoneer-tower": ("t", 0, "g", 1, 0, 0, 2, 0), "dagger-duchess-tower": ("t", 0, "a", 1, 0, 0, 2, 0),
  "skeleton": ("r", 0, "g", 0, 0, 1, 0, 3), "skeleton-evolution": ("r", 0, "g", 0, 0, 1, 0, 3),
  "electro-spirit": ("r", 0, "a", 1, 1, 1, 0, 3), "fire-spirit": ("r", 0, "a", 1, 1, 1, 0, 3),
  "ice-spirit": ("r", 0, "a", 1, 1, 1, 0, 3), "ice-spirit-evolution": ("r", 0, "a", 1, 1, 1, 0, 3),
  "heal-spirit": ("r", 0, "a", 1, 1, 1, 0, 3),
  "goblin": ("r", 0, "g", 0, 0, 2, 0, 3), "spear-goblin": ("r", 0, "a", 1, 0, 2, 0, 3),
  "bomber": ("r", 0, "g", 1, 1, 2, 0, 2), "bomber-evolution": ("r", 0, "g", 1, 1, 2, 0, 2),
  "bat": ("r", 1, "a", 0, 0, 2, 0, 3), "bat-evolution": ("r", 1, "a", 0, 0, 2, 0, 3),
  "zap": ("s", 0, "a", 0, 1, 2, 0, 0), "zap-evolution": ("s", 0, "a", 0, 1, 2, 0, 0),
  "giant-snowball": ("s", 0, "a", 0, 1, 2, 0, 0),
  "ice-golem": ("r", 0, "b", 0, 0, 2, 1, 1),
  "barbarian-barrel": ("s", 0, "g", 0, 1, 2, 0, 0),
  "barbarian": ("r", 0, "g", 0, 0, 5, 1, 2), "barbarian-evolution": ("r", 0, "g", 0, 0, 5, 1, 2),
  "wall-breaker": ("r", 0, "b", 0, 1, 2, 0, 3), "wall-breaker-evolution": ("r", 0, "b", 0, 1, 2, 0, 3),
  "rage": ("s", 0, "n", 0, 0, 2, 0, 0), "the-log": ("s", 0, "g", 0, 1, 2, 0, 0),
  "archer": ("r", 0, "a", 1, 0, 3, 0, 2), "archer-evolution": ("r", 0, "a", 1, 0, 3, 0, 2),
  "arrows": ("s", 0, "a", 0, 1, 3, 0, 0),
  "knight": ("r", 0, "g", 0, 0, 3, 1, 2), "knight-evolution": ("r", 0, "g", 0, 0, 3, 1, 2),
  "minion": ("r", 1, "a", 1, 0, 3, 0, 3), "cannon": ("b", 0, "g", 1, 0, 3, 1, 0),
  "skeleton-barrel": ("r", 1, "b", 0, 1, 3, 0, 2),
  "firecracker": ("r", 0, "a", 1, 1, 3, 0, 3), "firecracker-evolution": ("r", 0, "a", 1, 1, 3, 0, 3),
  "royal-delivery": ("s", 0, "g", 0, 1, 3, 0, 0),
  "royal-recruit": ("r", 0, "g", 0, 0, 7, 1, 2), "royal-recruit-evolution": ("r", 0, "g", 0, 0, 7, 1, 2),
  "tombstone": ("b", 0, "n", 0, 0, 3, 1, 0), "mega-minion": ("r", 1, "a", 1, 0, 3, 1, 2),
  "dart-goblin": ("r", 0, "a", 1, 0, 3, 0, 3), "earthquake": ("s", 0, "g", 0, 1, 3, 0, 0),
  "elixir-golem-big": ("r", 0, "b", 0, 0, 3, 2, 1), "elixir-golem-mid": ("r", 0, "b", 0, 0, 3, 1, 2),
  "elixir-golem-small": ("r", 0, "b", 0, 0, 3, 0, 3),
  "goblin-barrel": ("s", 0, "g", 0, 0, 3, 0, 0), "guard": ("r", 0, "g", 0, 0, 3, 0, 3),
  "clone": ("s", 0, "n", 0, 0, 3, 0, 0), "tornado": ("s", 0, "a", 0, 1, 3, 0, 0),
  "miner": ("r", 0, "g", 0, 0, 3, 1, 3), "princess": ("r", 0, "a", 1, 1, 3, 0, 2),
  "ice-wizard": ("r", 0, "a", 1, 1, 3, 1, 2), "royal-ghost": ("r", 0, "g", 0, 1, 3, 1, 3),
  "bandit": ("r", 0, "g", 0, 0, 3, 1, 3), "fisherman": ("r", 0, "g", 0, 0, 3, 1, 2),
  "skeleton-dragon": ("r", 1, "a", 1, 1, 4, 0, 3),
  "mortar": ("b", 0, "g", 1, 1, 4, 1, 0), "mortar-evolution": ("b", 0, "g", 1, 1, 4, 1, 0),
  "tesla": ("b", 0, "a", 1, 0, 4, 1, 0), "tesla-evolution": ("b", 0, "a", 1, 0, 4, 1, 0),
  "tesla-evolution-shock": ("s", 0, "a", 0, 1, 4, 0, 0),
  "fireball": ("s", 0, "a", 0, 1, 4, 0, 0), "mini-pekka": ("r", 0, "g", 0, 0, 4, 1, 3),
  "musketeer": ("r", 0, "a", 1, 0, 4, 1, 2), "goblin-cage": ("b", 0, "n", 0, 0, 4, 1, 0),
  "goblin-brawler": ("r", 0, "g", 0, 0, 4, 1, 3),
  "valkyrie": ("r", 0, "g", 0, 1, 4, 1, 2), "valkyrie-evolution": ("r", 0, "g", 0, 1, 4, 1, 2),
  "battle-ram": ("r", 0, "b", 0, 0, 4, 1, 2), "battle-ram-evolution": ("r", 0, "b", 0, 0, 4, 1, 2),
  "bomb-tower": ("b", 0, "g", 1, 1, 4, 1, 0), "bomb": ("s", 0, "g", 0, 1, 4, 0, 0),
  "flying-machine": ("r", 1, "a", 1, 0, 4, 1, 3), "hog-rider": ("r", 0, "b", 0, 0, 4, 1, 3),
  "battle-healer": ("r", 0, "g", 0, 0, 4, 1, 2), "furnace": ("b", 0, "n", 0, 0, 4, 1, 0),
  "zappy": ("r", 0, "a", 1, 0, 4, 0, 2), "baby-dragon": ("r", 1, "a", 1, 1, 4, 1, 3),
  "dark-prince": ("r", 0, "g", 0, 1, 4, 1, 2), "freeze": ("s", 0, "a", 0, 1, 4, 0, 0),
  "poison": ("s", 0, "a", 0, 1, 4, 0, 0), "hunter": ("r", 0, "a", 1, 1, 4, 1, 2),
  "goblin-drill": ("b", 0, "n", 0, 1, 4, 1, 0), "electro-wizard": ("r", 0, "a", 1, 1, 4, 1, 3),
  "inferno-dragon": ("r", 1, "a", 1, 0, 4, 1, 2),
  "phoenix-big": ("r", 1, "a", 0, 1, 4, 1, 3), "phoenix-egg": ("b", 0, "n", 0, 0, 4, 0, 0),
  "phoenix-small": ("r", 1, "a", 0, 1, 4, 0, 3),
  "magic-archer": ("r", 0, "a", 1, 1, 4, 0, 2), "lumberjack": ("r", 0, "g", 0, 0, 4, 1, 3),
  "night-witch": ("r", 0, "g", 0, 0, 4, 1, 2), "mother-witch": ("r", 0, "a", 1, 0, 4, 0, 2),
  "hog": ("r", 0, "b", 0, 0, 4, 0, 3), "golden-knight": ("r", 0, "g", 0, 0, 4, 1, 2),
  "skeleton-king": ("r", 0, "g", 0, 1, 4, 2, 2), "skeleton-king-skill": ("s", 0, "n", 0, 0, 4, 0, 0),
  "mighty-miner": ("r", 0, "g", 0, 0, 4, 1, 2),
  "rascal-boy": ("r", 0, "g", 0, 0, 5, 1, 2), "rascal-girl": ("r", 0, "a", 1, 0, 5, 0, 2),
  "giant": ("r", 0, "b", 0, 0, 5, 2, 1), "goblin-hut": ("b", 0, "n", 0, 0, 5, 1, 0),
  "inferno-tower": ("b", 0, "a", 1, 0, 5, 1, 0), "wizard": ("r", 0, "a", 1, 1, 5, 1, 2),
  "royal-hog": ("r", 0, "b", 0, 0, 5, 0, 3), "witch": ("r", 0, "a", 1, 1, 5, 1, 2),
  "balloon": ("r", 1, "b", 0, 1, 5, 1, 2), "prince": ("r", 0, "g", 0, 0, 5, 1, 2),
  "electro-dragon": ("r", 1, "a", 1, 1, 5, 1, 2), "bowler": ("r", 0, "g", 1, 1, 5, 2, 1),
  "executioner": ("r", 0, "a", 1, 1, 5, 1, 2), "axe": ("s", 0, "a", 0, 1, 5, 0, 0),
  "cannon-cart": ("r", 0, "g", 1, 0, 5, 1, 3), "ram-rider": ("r", 0, "b", 0, 0, 5, 1, 2),
  "graveyard": ("s", 0, "n", 0, 0, 5, 0, 0), "archer-queen": ("r", 0, "a", 1, 0, 5, 1, 2),
  "monk": ("r", 0, "g", 0, 1, 5, 1, 2),
  "royal-giant": ("r", 0, "b", 1, 0, 6, 2, 1), "royal-giant-evolution": ("r", 0, "b", 1, 0, 6, 2, 1),
  "elite-barbarian": ("r", 0, "g", 0, 0, 6, 1, 3), "rocket": ("s", 0, "a", 0, 1, 6, 0, 0),
  "barbarian-hut": ("b", 0, "n", 0, 0, 6, 1, 0), "elixir-collector": ("b", 0, "n", 0, 0, 6, 1, 0),
  "giant-skeleton": ("r", 0, "g", 0, 1, 6, 2, 2), "lightning": ("s", 0, "a", 0, 1, 6, 0, 0),
  "goblin-giant": ("r", 0, "b", 0, 0, 6, 2, 2), "x-bow": ("b", 0, "g", 1, 0, 6, 1, 0),
  "sparky": ("r", 0, "g", 1, 1, 6, 2, 1), "pekka": ("r", 0, "g", 0, 0, 7, 2, 1),
  "electro-giant": ("r", 0, "b", 0, 1, 7, 2, 1), "mega-knight": ("r", 0, "g", 0, 1, 7, 2, 2),
  "lava-hound": ("r", 1, "b", 0, 0, 7, 2, 1), "lava-pup": ("r", 1, "a", 1, 0, 7, 0, 2),
  "golem": ("r", 0, "b", 0, 1, 8, 2, 1), "golemite": ("r", 0, "b", 0, 1, 8, 1, 1),
  "little-prince": ("r", 0, "a", 1, 0, 3, 1, 2), "royal-guardian": ("r", 0, "g", 0, 0, 3, 1, 2),
  "mirror": ("s", 0, "n", 0, 0, 1, 0, 0), "goblin-ball": ("s", 0, "g", 0, 1, 3, 0, 0),
  "dirt": ("u", 0, "n", 0, 0, 0, 0, 0),
}
CARD_TO_UNIT = {"cannon": "cannon", "fireball": "fireball", "hog-rider": "hog-rider", "ice-golem": "ice-golem",
                "ice-spirit": "ice-spirit", "ice-spirit-evolution": "ice-spirit-evolution", "musketeer": "musketeer",
                "skeletons": "skeleton", "skeletons-evolution": "skeleton-evolution", "the-log": "the-log"}
KINDS = "utrbs"
TARGETS = "gabn"


def row(entry):
  kind, flying, target, ranged, splash, cost, hp, speed = entry
  v = [0.0] * len(ATTR_NAMES)
  v[KINDS.index(kind)] = 1.0
  v[5] = float(flying)
  v[6 + TARGETS.index(target)] = 1.0
  v[10], v[11] = float(ranged), float(splash)
  v[12], v[13], v[14] = cost / 10.0, hp / 2.0, speed / 3.0
  return v


def unit_table(unit_list):
  """(len(unit_list) + 1, D); UI labels get only the 'ui' flag, last row zeros."""
  import numpy as np
  rows = []
  for name in unit_list:
    entry = U.get(name)
    if entry is None:
      v = [0.0] * len(ATTR_NAMES); v[0] = 1.0           # bars, clock, emote, text, ...
    else:
      v = row(entry)
    rows.append(v)
  rows.append([0.0] * len(ATTR_NAMES))
  return np.asarray(rows, np.float32)


def card_table(idx2card):
  """Hand cards (classifier vocabulary incl. 'empty') -> attribute rows."""
  import numpy as np
  n = max(int(k) for k in idx2card) + 1
  t = np.zeros((n, len(ATTR_NAMES)), np.float32)
  for k, name in idx2card.items():
    u = CARD_TO_UNIT.get(name)
    if u is not None:
      t[int(k)] = row(U[u])
  return t
