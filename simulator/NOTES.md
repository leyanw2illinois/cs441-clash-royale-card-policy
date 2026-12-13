# crforge on the NCSA server (installed 2026-11-15/16 UTC)

## What / where (all under ~/katacr-reproduction/sim, ~774 MB total)
- jdk21/        Eclipse Temurin 21.0.13+9 linux-x64 (GitHub adoptium/temurin21-binaries, sha256 verified), 346 MB
- crforge/      git clone of github.com/voonhous/crforge @ a8faf6fec9aa53911a974589b86631fcba1bdc32 (commit date 2026-11-14), 72 MB incl. build outputs
- gradle-home/  GRADLE_USER_HOME (Gradle 9.8.2 wrapper distribution + Maven Central deps), 225 MB
- crforge-cache/ crforge.cache: game files fetched from the asset CDN (452 files, 6.3 MB under assets/) and built tables/16.635.8 (5.9 MB)
- venv/         Python 3.11.17 venv (base: envs/policy python3.11 via envs/evt), jpype1 1.7.1, numpy 2.4.6, gymnasium 1.4.0, pettingzoo 1.27.0, crforge-env 0.1.0 (editable), 98 MB
- pip-cache/    pip cache for this venv (21 MB, deletable)
- smoke/        smoke tests (*.py) and their outputs (*.out, *.json)
- env.sh        exports JAVA_HOME, PATH, GRADLE_USER_HOME, CRFORGE_CACHE, CRFORGE_INSTALL
- build.sh / build.log  the build command and its log

Data version 16.635.8 (lock default; lock also lists compatible 16.635.3, not built), content sha 062a11e0500c03cc041f123413b1ef1846b539a4.

## Install commands that worked
    curl -sSL -o dl/jdk.tar.gz .../jdk-21.0.13%2B9/OpenJDK21U-jdk_x64_linux_hotspot_21.0.13_9.tar.gz ; tar -xzf ... -C jdk21 --strip-components=1
    git -c safe.directory=* clone https://github.com/voonhous/crforge crforge
    source env.sh; cd crforge
    ./gradlew --no-daemon --console=plain :env:installDist :tables:dataVersionTables -Pcrforge.assetSource=cdn \
       -Pcrforge.cache=$CRFORGE_CACHE -Porg.gradle.java.installations.auto-download=false -Porg.gradle.java.installations.paths=$JAVA_HOME
    (2 min 33 s; gradle.properties sets toolchain auto-download=true via foojay - disabled on the command line so no JDK is fetched)
    ../envs/evt/bin/python -m venv venv
    PIP_CACHE_DIR=$SIM/pip-cache venv/bin/pip install "jpype1<2" numpy gymnasium pettingzoo
    PIP_CACHE_DIR=$SIM/pip-cache venv/bin/pip install -e crforge/python     (build backend hatchling fetched by pip build isolation)
uv was not needed. No env var is read by crforge itself; every entry point takes install= and tables=. JAVA_HOME must point at jdk21 (smoke/common.py sets it).

## Python usage (see smoke/minimal.py)
    from crforge_env import VectorBattle, SideSetup, LadderConfig
    v = VectorBattle(n, threads, install=SIM+'/crforge/env/build/install/env', tables=SIM+'/crforge-cache/tables/16.635.8')
    v.reset(seeds, deck0, deck1, slots0=None, slots1=None, setup0=SideSetup(king_level=15, tower_level=15, card_levels=[...8, deck order]), setup1=...)
    v.actions[:] = ...  # (n,2) int32; 0 wait, 1+slot*576+row*18+col play at tile centre in the seat's frame, 2305/2306 champion ability
    v.step(); v.observations (n,2,7024) int32, v.masks (n,2,2307) uint8, v.rewards, v.dones, v.infos (n,12)
    s = v.schema; s.field(obs,'elixir'); s.columns(obs)['x'|'y'|'hp'|'row'|'side'|...]; s.play(slot,col,row); s.decode(a)
    names: v.vocabulary[row_id]; v.card_id('HogRider'); v.seat_info(i,seat) (last_refusal, fault...); v.info(i)
    autoreset is ON by default (set_autoreset(False) for single-episode scripts). Evolution slot: slots0=[s.slot_evolution,0,...].
Card names are the tables' internal row names: HogRider Musketeer Cannon IceGolemite IceSpirits Skeletons Fireball Log;
Giant Balloon DarkWitch(night witch) DarkPrince Firecracker ElectroWizard Bats Arrows; MiniSparkys(zappies) BlowdartGoblin(dart goblin)
EliteArcher(magic archer) RageBarbarian(lumberjack) Assassin(bandit) AngryBarbarians(elite barbs) BarbLog(barbarian barrel) Xbow
ElectroGiant AxeMan(=executioner, 5 elixir epic) ... full list in smoke/cards.txt.

## Observation conventions (checked in smoke/d_observation.out)
- Each seat sees its own king at the bottom. Units 1000 per tile, arena 18000 x 32000. seat1 coords = (18000-x, 32000-y) of seat0 coords (half turn).
- entity 'side' is relative: 0 = own, 1 = enemy. Tower header own_/enemy_ left/right as that player sees them.
- elixir scaled x10000 (88900 = 8.89). time: 20 ticks/s, decision = 5 ticks.
- A play runs 20 ticks after the decision; the unit is in the next observation 25 ticks after the play decision, then 'deploying' ~1 s.
- Mask closes unaffordable / not-yet-allowed plays; default mask_version 2 opens only tiles where the card lands without being moved.

## Results
- 5a Hog2.6 vs beatdown random-legal: battle ends normally (3158 ticks, beatdown 3-0), no fault/illegal/not_modelled.
- 5b all 61 listed cards: plays accepted, 0 refusals, 0 NOT_MODELLED, 0 faults (smoke/b_coverage.json).
- Evolution forms seen at play (hand_form per X play, 1=evolved): hog-rider:0000 musketeer:00100 cannon:00100 ice-golem:00000 ice-spirit:001 skeletons:001 fireball:00000 the-log:00000 giant:01 balloon:0000 night-witch:00000 dark-prince:0000 firecracker:00100 electro-wizard:00000 bats:00100 arrows:00000 zappies:00000 zap:00100 minions:00000 mega-knight:01 mortar:00100 goblin-gang:00000 dart-goblin:00100 magic-archer:00000 miner:00000 valkyrie:0010 knight:00100 archers:00100 baby-dragon:00100 lumberjack:0010 golem:00 royal-giant:010 pekka:01 goblin-barrel:00100 princess:0010 tornado:00000 witch:01010 wizard:01010 prince:000 skeleton-army:001 inferno-tower:00000 tesla:00100 x-bow:00000 royal-hogs:001 electro-giant:010 lava-hound:000 graveyard:00000 poison:00000 rocket:00000 lightning:00000 earthquake:00000 barbarian-barrel:00000 goblins:00000 spear-goblins:00000 minion-horde:0101 mini-pekka:0000 bandit:00000 ram-rider:0000 battle-ram:0010 elite-barbarians:01 royal-recruits:01
- 5c levels: Musketeer L16 max_hp 1153 (L11 721), Hog L15 2466 (1697), Cannon L14 1091 (824), IceGolem L13 1483 (1228), IceSpirit L13 259 (215), Skeleton L13 98 (81), Princess L15 4424, King L15 7032.
- 5e n=64 Hog vs beatdown random legal (12-CPU cgroup): 1 thr 6.5 battles/s (9.8 ms step), 8 thr 26.1 (2.2 ms), 16 thr 34.2 (1.6 ms); policy sampling ~0.9 ms/step; single env 0.18 ms/decision incl Python. 0 faults in ~1.3k battles.
- random-vs-random: beatdown deck beats Hog 2.6 ~100% from either seat (deck effect, not seat bias); mirrors ~50/50.
- 5f lone Giant (L11): crosses river ~7 s after play, takes princess tower 3052 -> 0 in ~18 s (253 per hit / 1.5 s). With Cannon at seat-1 tile (10,10): Giant retargets to Cannon (pull) both when placed before the river and when placed after the Giant crossed (not attacking yet).

## Gotchas
- JS/terminal: the Chrome JS tool result is ~1000 chars; long jobs via nohup.
- The hand is a cycle: scripts that only play one card stall (the card never returns) - cycle others.
- The evolution flag is accepted for every card (tables have *_EV1 rows for all); whether an evolved form is actually produced depends on the card.
- Do not run gradlew without -Porg.gradle.java.installations.auto-download=false (foojay toolchain download).
