"""Card / unit name tables for the ladder-deck pool (step 6) and deck helpers.  Pure Python.

KEBAB2CF: KataCR / RoyaleAPI kebab card name -> crforge card row name (tables 16.635.8).  build_names.py checks every
entry against the tables on the server and writes decks/card_names.json (with the list of cards that do not map).
UNIT_EXTRA: crforge entity row names that are not a card's own unit (sub-units, spawns, death spawns) -> KataCR unit
class (None = known, deliberately not a unit for the shield)."""
from __future__ import annotations

import hashlib
import re
from typing import Dict, List, Optional, Sequence, Tuple

KEBAB2CF: Dict[str, str] = {
  # our deck + the trainer deck
  "hog-rider": "HogRider", "musketeer": "Musketeer", "cannon": "Cannon", "ice-golem": "IceGolemite",
  "ice-spirit": "IceSpirits", "skeletons": "Skeletons", "fireball": "Fireball", "the-log": "Log",
  "giant": "Giant", "balloon": "Balloon", "night-witch": "DarkWitch", "dark-prince": "DarkPrince",
  "firecracker": "Firecracker", "electro-wizard": "ElectroWizard", "bats": "Bats", "arrows": "Arrows",
  # troops
  "archer-queen": "ArcherQueen", "archers": "Archer", "baby-dragon": "BabyDragon", "bandit": "Assassin",
  "barbarians": "Barbarians", "battle-healer": "BattleHealer", "battle-ram": "BattleRam", "berserker": "Berserker",
  "bomber": "Bomber", "boss-bandit": "BossBandit", "bowler": "Bowler", "cannon-cart": "MovingCannon",
  "dart-goblin": "BlowdartGoblin", "electro-dragon": "ElectroDragon", "electro-giant": "ElectroGiant",
  "electro-spirit": "ElectroSpirit", "elite-barbarians": "AngryBarbarians", "elixir-golem": "ElixirGolem",
  "executioner": "AxeMan", "fire-spirit": "FireSpirits", "fisherman": "Fisherman", "flying-machine": "DartBarrell",
  "giant-skeleton": "GiantSkeleton", "goblin-demolisher": "GoblinDemolisher", "goblin-gang": "GoblinGang",
  "goblin-giant": "GoblinGiant", "goblin-machine": "GoblinMachine", "goblins": "Goblins", "goblinstein": "Goblinstein",
  "golden-knight": "GoldenKnight", "golem": "Golem", "guards": "SkeletonWarriors", "heal-spirit": "Heal",
  "hunter": "Hunter", "ice-wizard": "IceWizard", "inferno-dragon": "InfernoDragon", "knight": "Knight",
  "lava-hound": "LavaHound", "little-prince": "LittlePrince", "lumberjack": "RageBarbarian",
  "magic-archer": "EliteArcher", "mega-knight": "MegaKnight", "mega-minion": "MegaMinion",
  "mighty-miner": "MightyMiner", "miner": "Miner", "mini-pekka": "MiniPekka", "minion-giant": "MinionGiant",
  "minion-horde": "MinionHorde", "minions": "Minions", "monk": "Monk", "mother-witch": "WitchMother",
  "pekka": "Pekka", "phoenix": "Phoenix", "prince": "Prince", "princess": "Princess", "ram-rider": "RamRider",
  "rascals": "Rascals", "ronin": "Ronin", "royal-ghost": "Ghost", "royal-giant": "RoyalGiant",
  "royal-hogs": "RoyalHogs", "royal-recruits": "RoyalRecruits", "rune-giant": "GiantBuffer",
  "skeleton-army": "SkeletonArmy", "skeleton-barrel": "SkeletonBalloon", "skeleton-dragons": "SkeletonDragons",
  "skeleton-king": "SkeletonKing", "sparky": "ZapMachine", "spear-goblins": "SpearGoblins",
  "spirit-empress": "MergeMaiden", "suspicious-bush": "SuspiciousBush", "three-musketeers": "ThreeMusketeers",
  "valkyrie": "Valkyrie", "wall-breakers": "Wallbreakers", "witch": "Witch", "wizard": "Wizard",
  "zappies": "MiniSparkys",
  # buildings
  "barbarian-hut": "BarbarianHut", "bomb-tower": "BombTower", "elixir-collector": "Elixir Collector",
  "furnace": "FirespiritHut", "goblin-cage": "GoblinCage", "goblin-drill": "GoblinDrill", "goblin-hut": "GoblinHut",
  "inferno-tower": "InfernoTower", "mortar": "Mortar", "tesla": "Tesla", "tombstone": "Tombstone", "x-bow": "Xbow",
  # spells
  "barbarian-barrel": "BarbLog", "clone": "Clone", "earthquake": "Earthquake", "freeze": "Freeze",
  "giant-snowball": "Snowball", "goblin-barrel": "GoblinBarrel", "goblin-curse": "GoblinCurse",
  "graveyard": "Graveyard", "lightning": "Lightning", "mirror": "Mirror", "poison": "Poison", "rage": "Rage",
  "rocket": "Rocket", "royal-delivery": "RoyalDelivery", "tornado": "Tornado", "vines": "Vines", "void": "DarkMagic",
  "zap": "Zap",
}
CF2KEBAB = {v: k for k, v in KEBAB2CF.items()}

# card -> the KataCR unit class its units carry when it differs from the card name (threat_shield._CARD_TO_UNIT)
CARD_UNIT = {"skeletons": "skeleton", "goblins": "goblin", "bats": "bat", "barbarians": "barbarian",
             "wall-breakers": "wall-breaker", "archers": "archer", "minions": "minion", "rascals": "rascal-boy",
             "elixir-golem": "elixir-golem-big", "phoenix": "phoenix-big", "guards": "guard",
             "elite-barbarians": "elite-barbarian", "royal-recruits": "royal-recruit", "royal-hogs": "royal-hog",
             "spear-goblins": "spear-goblin", "minion-horde": "minion", "skeleton-army": "skeleton",
             "three-musketeers": "musketeer", "skeleton-dragons": "skeleton-dragon", "goblin-gang": "goblin"}
# crforge entity rows that are not "<card row>" themselves (filled / extended from what build_names.py finds in play)
UNIT_EXTRA: Dict[str, Optional[str]] = {
  "BalloonBomb": "bomb", "GiantSkeletonBomb": "bomb", "BombTowerBomb": "bomb", "SkeletonBalloonBomb": "bomb",
  "Skeleton": "skeleton", "Bat": "bat", "Goblin": "goblin", "SpearGoblin": "spear-goblin", "Barbarian": "barbarian",
  "Minion": "minion", "Archer": "archer", "Golemite": "golemite", "LavaPups": "lava-pup", "RoyalHog": "royal-hog",
  "RoyalRecruit": "royal-recruit", "AngryBarbarian": "elite-barbarian", "Wallbreaker": "wall-breaker",
  "SkeletonWarrior": "guard", "RascalBoy": "rascal-boy", "RascalGirl": "rascal-girl", "FireSpirits": "fire-spirit",
  "IceSpirits": "ice-spirit", "ElixirGolem1": "elixir-golem-big", "ElixirGolem2": "elixir-golem-mid",
  "ElixirGolem4": "elixir-golem-small", "SkeletonDragon": "skeleton-dragon", "MiniSparky": "zappies",
  # seen in play with the ladder pool (probe_units.py, tables 16.635.8)
  "BalloonHero_Bomb": "bomb", "BarbLogBarbarianHero": "barbarian", "BarrelGoblin": "goblin", "BrokenCannon": "cannon-cart",
  "BushGoblin": "goblin", "DeliveryRecruit": "royal-recruit", "ElixirCollector": "elixir-collector",
  "Furnace_rework": "furnace", "GoblinCage_EV1_TEMPNAME": "goblin-cage", "GoblinCurseGoblin": "goblin",
  "GoblinDemolisher_kamikaze_form": "goblin-demolisher", "GoblinDummy": None, "GoblinHero": "goblin",
  "GoblinHero_Flag_Building": None, "GoblinHut_Rework": "goblin-hut", "Goblin_Stab": "goblin",
  "Graveyard_rework_Skeleton": "skeleton", "IceWizardHeroFloatingCube": None, "MergeMaiden_Normal": "spirit-empress",
  "MergeMaiden_Mounted": "spirit-empress", "MiniZapMachine": "zappies", "PhoenixNoRespawn": "phoenix-big",
  "RageBarbarianBottle": None, "RageBottle": None, "Ram": "ram-rider", "SkeletonContainerNew": "skeleton-barrel",
  "SpearGoblinGiant": "spear-goblin", "SpearGoblin_Dummy": None, "TombstoneHeroSkeleton": "skeleton",
  "TombstoneHero_Monster_Passive": None, "TombstoneHero_broken_visual_dummy": None, "TombstoneHero_visual_dummy": None,
  "VoodooHog": "hog", "Wallbreaker_mini": "wall-breaker", "Witch_EV1_Healing_Skeleton": "skeleton",
  "Witch_EV1_Skeleton_Interval": "skeleton", "electro_dragon_ev1": "electro-dragon", "goblinstein": "goblinstein",
  "goblinstein_doctor": "goblinstein", "xbow_projectile_crazy_3": None,
  "HealSpirit": "heal-spirit", "PhoenixEgg": "phoenix-egg", "PhoenixFireball": None, "BattleRamBarbarian": "barbarian", "GoblinBrawler": "goblin-brawler",
}


def kebab_of_cf(name: str) -> str:
  """Fallback kebab form of a crforge CamelCase row name ('GoblinBrawler' -> 'goblin-brawler')."""
  return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "-", name.replace(" ", "")).lower()


def split_variant(card: str) -> Tuple[str, int]:
  """'musketeer-ev1' -> ('musketeer', 1); '-hero' -> 2; plain -> 0 (as event_policy/data.split_card)."""
  for suf, v in (("-ev1", 1), ("-ev2", 1), ("-hero", 2)):
    if card.endswith(suf):
      return card[: -len(suf)], v
  return card, 0


def deck_key(cards: Sequence[str]) -> str:
  """Identity of a deck ignoring variants: the sorted base cards joined by ','."""
  return ",".join(sorted(split_variant(c)[0] for c in cards))


def split_of(cards: Sequence[str], tune_share: float = 0.7) -> str:
  """Deterministic tune / heldout split by a hash of the sorted base cards."""
  h = int(hashlib.sha256(deck_key(cards).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
  return "tune" if h < tune_share else "heldout"


ARCHETYPES = ("hog", "beatdown", "rg_egiant", "bait", "siege", "bridge_spam", "other")


def archetype(cards: Sequence[str]) -> str:
  """Win-condition group (first match in this order)."""
  b = {split_variant(c)[0] for c in cards}
  if b & {"x-bow", "mortar"}:
    return "siege"
  if b & {"golem", "lava-hound", "giant", "goblin-giant", "elixir-golem", "rune-giant"}:
    return "beatdown"
  if b & {"royal-giant", "electro-giant"}:
    return "rg_egiant"
  if "hog-rider" in b:
    return "hog"
  if b & {"goblin-barrel", "goblin-drill", "graveyard"}:
    return "bait"
  if b & {"bandit", "battle-ram", "ram-rider", "pekka", "mega-knight", "boss-bandit", "royal-ghost"}:
    return "bridge_spam"
  return "other"
