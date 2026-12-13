"""Map the Roboflow InkGamesArrow 'Clash royale' v27 export (297 classes, CC BY 4.0,
https://universe.roboflow.com/inkgamesarrow/clash-royale-ddiwe) onto KataCR's 155 unit classes.

Rule: E/Enemy/e prefix = enemy, O/Own/o = own; EV / EE<caps> = evolution, Hero = hero.
An evolution goes to KataCR's '<base>-evolution' class when KataCR has one, otherwise to the base class
(the event policy only uses base card names).  Heroes go to the base class.  Cards KataCR does not know
(added after 2024) map to None and are reported as 'new'.  Entries marked review=True are guesses.

Usage: python roboflow_classmap.py COUNTS.json KATACR_ROOT OUT.json   (COUNTS.json from rf_count.py)
"""
import json, re, sys

BASE = {  # Roboflow base name -> KataCR base class (None = not in KataCR)
  "Archer": "archer", "ArcherQueen": "archer-queen", "ArcherRascal": "rascal-girl", "BAT": "bat", "Bat": "bat",
  "BRam": "battle-ram", "BabyDrag": "baby-dragon", "Balloon": "balloon", "Bandit": "bandit", "Barb": "barbarian",
  "BarbHut": "barbarian-hut", "Beseker": None, "Beserker": None, "BigPekka": "pekka", "BigRascal": "rascal-boy",
  "Bomber": "bomber", "bomber": "bomber", "EBomber": "bomber", "Bombertower": "bomb-tower", "BossBandit": None,
  "Bowler": "bowler", "Brawler": "goblin-brawler", "Bush": None, "BushGoblins": "goblin", "Can": "cannon",
  "can": "cannon", "CannonCart": "cannon-cart", "CannoneerTower": "cannoneer-tower", "DagTower": "dagger-duchess-tower",
  "DarkPrince": "dark-prince", "DartGoblin": "dart-goblin", "Doctor": None, "EX": "executioner", "Ex": "executioner",
  "Efurnace": "furnace", "Furnace": "furnace", "ElectroDrag": "electro-dragon", "EletrcoDrag": "electro-dragon",
  "ElectroGiant": "electro-giant", "ElectroSpirit": "electro-spirit", "ElectroWizard": "electro-wizard",
  "EliteBarb": "elite-barbarian", "ElixGolem": "elixir-golem-big", "ElixerGolem": "elixir-golem-big",
  "ElixMini": "elixir-golem-mid", "ElixMiniGolem": "elixir-golem-mid", "MiniGolem": "elixir-golem-mid",
  "ElixMite": "elixir-golem-small", "FireSpirit": "fire-spirit", "Firespirit": "fire-spirit", "FireWizard": None,
  "Fireball": "fireball", "fireball": "fireball", "Firecrack": "firecracker", "Fisherman": "fisherman",
  "FlyingMachine": "flying-machine", "Ghost": "royal-ghost", "RoyalGhost": "royal-ghost", "Giant": "giant",
  "GiantMinion": "mega-minion", "GiantSkeleton": "giant-skeleton", "Goblin": "goblin", "GoblinBarrel": "goblin-barrel",
  "GoblinCage": "goblin-cage", "GoblinDem": None, "Goblindem": None, "GoblinDrill": "goblin-drill",
  "GoblinGiant": "goblin-giant", "GoblinHut": "goblin-hut", "GoblinMachine": None, "GoldenKnight": "golden-knight",
  "Golem": "golem", "Guard": "guard", "HealSpirit": "heal-spirit", "Healer": "battle-healer", "Hog": "hog",
  "HogRider": "hog-rider", "Hunter": "hunter", "hunter": "hunter", "IceGolem": "ice-golem", "IceSpirit": "ice-spirit",
  "IceWiz": "ice-wizard", "IceWizard": "ice-wizard", "InfernoDrag": "inferno-dragon", "InferoDrag": "inferno-dragon",
  "InfernoTower": "inferno-tower", "KingTower": "king-tower", "Knight": "knight", "Larry": "skeleton",
  "LavaHound": "lava-hound", "LavaPups": "lava-pup", "LittlePrince": "little-prince", "LittlePrinceSide": "royal-guardian",
  "Lumber": "lumberjack", "LumberJack": "lumberjack", "Lumberjack": "lumberjack", "MagicArcher": "magic-archer",
  "MegaKnight": "mega-knight", "MegaM": "mega-minion", "Megam": "mega-minion", "MightyMiner": "mighty-miner",
  "Miner": "miner", "MiniPek": "mini-pekka", "MiniPeka": "mini-pekka", "MiniPekka": "mini-pekka", "Minion": "minion",
  "minion": "minion", "Monk": "monk", "Monster": None, "Mortar": "mortar", "Morter": "mortar",
  "MotherWitch": "mother-witch", "Mummy": None, "Musk": "musketeer", "MuskNew": "musketeer", "MuskTurret": None,
  "NightWitch": "night-witch", "PanTower": None, "Phenix": "phoenix-big", "Prince": "prince", "Princess": "princess",
  "PrincessTower": "queen-tower", "Pump": "elixir-collector", "RamRider": "ram-rider", "Ramrider": "ram-rider",
  "Rocket": "rocket", "Ronin": None, "RoyalG": "royal-giant", "RoyaleG": "royal-giant", "RoyalGuard": "royal-recruit",
  "RoyalHog": "royal-hog", "RoyalKnight": None, "RoyalR": "royal-recruit", "RuneGiant": None, "SkelBarrel": "skeleton-barrel",
  "SkelDrag": "skeleton-dragon", "SkelKing": "skeleton-king", "SnowBall": "giant-snowball", "Sparky": "sparky",
  "SpearGoblin": "spear-goblin", "SpiritEmp": None, "SpritEmpWalk": None, "Tesla": "tesla", "Tomb": "tombstone",
  "TowerDown": None, "Valk": "valkyrie", "alk": "valkyrie", "WallBreak": "wall-breaker", "Witch": "witch",
  "Wizard": "wizard", "Xbow": "x-bow", "Zappy": "zappy",
}
REVIEW = {"Larry", "Hog", "RoyalGuard", "RoyalKnight", "GiantMinion", "LittlePrinceSide", "BushGoblins", "Phenix",
          "MuskNew", "Doctor", "Monster", "PanTower", "FireWizard", "RoyaleG", "BAT", "EBomber", "Efurnace"}


def parse(name):
  m = re.match(r"^(Enemy|Own|E|O|e|o)(.*)$", name)
  if m is None:                                  # 'TowerDown' has no side prefix
    return None, "normal", name
  side ={"E": "enemy", "Enemy": "enemy", "e": "enemy", "O": "own", "Own": "own", "o": "own"}[m.group(1)]
  rest, variant = m.group(2), "normal"
  if rest.startswith("EV"):
    rest, variant = rest[2:], "evolution"
  elif rest.startswith("Hero"):
    rest, variant = rest[4:], "hero"
  elif re.match(r"^E[A-Z]", rest) and rest[1:] in BASE and rest not in BASE:   # EEBAT, EEBomber
    rest, variant = rest[1:], "evolution"
  return side, variant, rest


def main():
  counts, kroot, out = sys.argv[1], sys.argv[2], sys.argv[3]
  sys.path.insert(0, kroot)
  from katacr.constants.label_list import unit_list
  units = set(unit_list)
  rows, missing = [], []
  for r in json.load(open(counts))["classes"]:
    side, variant, base_name = parse(r["name"])
    if base_name not in BASE:
      missing.append(r["name"]); continue
    base = BASE[base_name]
    assert base is None or base in units, (r["name"], base)
    target = base
    if base and variant == "evolution" and f"{base}-evolution" in units:
      target = f"{base}-evolution"
    rows.append({"roboflow": r["name"], "id": r["id"], "side": side, "variant": variant, "base": base,
                 "katacr": target, "new_card": base is None and base_name != "TowerDown",
                 "review": base_name in REVIEW, "objects": r["boxes"], "polygons": r["polygons"], "images": r["images"]})
  assert not missing, f"unmapped names: {missing}"
  json.dump(rows, open(out, "w"), indent=1)
  tot = sum(x["objects"] for x in rows)
  mapped = sum(x["objects"] for x in rows if x["katacr"])
  print(f"classes {len(rows)}  objects {tot}  mapped to KataCR {mapped} ({mapped / tot:.0%})")
  for v in ("evolution", "hero"):
    for s in ("enemy", "own"):
      sel = [x for x in rows if x["variant"] == v and x["side"] == s]
      print(f"{s:5s} {v:9s}: classes {len(sel):2d}  objects {sum(x['objects'] for x in sel):4d}  "
            f"-> own KataCR evo class {sum(x['objects'] for x in sel if x['katacr'] and x['katacr'].endswith('-evolution'))}  "
            f"-> base class {sum(x['objects'] for x in sel if x['katacr'] and not x['katacr'].endswith('-evolution'))}  "
            f"-> new card {sum(x['objects'] for x in sel if x['new_card'])}")
  print("new cards (not in KataCR):", sorted({x["roboflow"] for x in rows if x["new_card"]}))
  print("needs review:", sorted({x["roboflow"] for x in rows if x["review"]}))


if __name__ == "__main__":
  main()
