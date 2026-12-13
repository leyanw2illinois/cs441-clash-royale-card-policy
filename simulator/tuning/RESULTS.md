# Results of the 2026-11-15/16 runs (crforge a8faf6f, tables 16.635.8)

Exact numbers: `out/summary.txt` (trainer arms), `out/summary_v1.txt` (first validation run, trainer v1),
`out/pool_summary.txt` (ladder pool + sanity checks), `out/deck_validation_summary.json`, `out/verify_frame.json`,
`out/diag_rejects_{a,d}.txt`.  Everything else (games.jsonl of every run, summary.json / pool_summary.json, the three
logged example games `out/arm_{a,d,h}/example_game_0.json`, `decks/deck_validation.json`) is on the server under
`~/katacr-reproduction/sim/tuning/` (also packed there as `out/results.tar.xz` and `out/examples.tar.xz`); they were
not copied to the Mac because the only channel back is ~1 kB per browser call.

No parameter was tuned.  The only change made after seeing results was trainer v1 -> v2 (deploy statistics only).

## 1. Checks

- `check_policy.py`: batched decide vs `EventPolicyLive.decide` on 200 random states: same card / cell / play flag,
  max probability difference 7.7e-7.  GPU time 8.9 ms (1 row), 27.7 ms (64 rows).
- `verify_frame.py`: opponent Giant on its right flank (its tile (14, 12)) appears at our (3.5, 12.5), only
  `own_left_hp` drops (3052 -> 0); on its left flank only `own_right_hp`.  Our Hog at cell x = 3 damages only
  `enemy_left_hp` (2219), at x = 14 only `enemy_right_hp`.  Both checks pass.
- Weights on the server: sha256 7c38de5d... / 8eb728f6... = the frozen files.  torch 2.15 (A100 MIG slice) + jpype +
  crforge_env import together under the evt interpreter (numpy 2.4.6).

## 2. Scripted trainer: deploy statistics (400 games, arm a)

| Statistic | Phone (90 games) | Sim v1 | Sim v2 (used) |
|---|---|---|---|
| first troop (command time; unit +1 s), median [IQR] | 26-28 s | 26.0 [15.5, 27.5] | 27.5 [26.5, 28.0] |
| first push >= 8 elixir: start / reaches 8 | ~30 s | 27.5 / 29.0 | 27.5 / 28.5 |
| pushes >= 8 elixir, median [IQR] | ~13 | 11 [9, 12] | 11 [9, 12] |
| all episodes >= 3 elixir, median [IQR] | 8 [8, 17] | 8 [4, 11] | 9 [4, 11] |
| elixir / min in single elixir: whole 0-120 s / from its first play | >= 23.5 | 20.0 / 24.3 | 19.5 / 25.4 |
| first push in our right lane | 68 % | 70.5 % | 67.5 % |
| RRRR / LLLL (first four pushes) | 24 % / 10 % | 33.5 % / 9.8 % | 32 % / 13 % |
| per game: Giant / Balloon / Night Witch / Dark Prince / E-Wiz / Firecracker | 2 / 1 / 2 / 2.5 / 1 / 2 | 2.2 / 1.1 / 2.4 / 2.7 / 2.3 / 3.0 | 2.3 / 1.3 / 2.5 / 2.8 / 2.0 / 3.0 |
| Bats / Arrows per game | unknown cards | 3.1 / 0.3 | 3.1 / 0.3 |
| first seen (our y, 0 = its king): Night Witch / Balloon / E-Wiz / Giant | back / bridge / bridge / front | 2 / 13 / 13 / 11 | 3 / 13 / 13 / 11 |

An "episode" here is a run of plays with gaps <= 5 s (my definition; the phone figure's definition is not known).
Still off in v2: pushes are smaller at the top end (no 13-17 elixir episodes), E-Wiz twice and Firecracker 1.5 x the
observed counts (with an 8-card cycle and all elixir spent the six named cards cannot all be at the observed counts
unless the two unknown cards take ~6 plays a game), same-lane persistence a little high.  Plays by kind per game:
opening 4.5, support 10.1, defence 2.6.

## 3. Validation: sim baseline (arm a) vs the phone

| | Phone, 90 games | Sim v1 trainer | Sim v2 trainer |
|---|---|---|---|
| lost | 89 / 90 | 86.3 % | 83.3 % |
| lost 0-3 | 89 / 90 | 15.5 % | 7.3 % |
| crowns for / against | ~0 / ~3 | 1.08 / 2.55 | 1.23 / 2.48 |
| first own princess tower lost, median [IQR] (never: v1 3 %, v2 4 %) | 56 s [46, 80] | 74 [50, 102] | 83 [52, 117] |
| game length, median [IQR] (10-90 %) | ~110-170 s | 162 [129, 181] | 166 [134, 184] (102-192) |
| damage to opponent princess towers, mean (median) | 2,600-2,800 | 5,265 (4,471) | 5,683 (4,471) |
| own plays per minute | 8.5 | 8.59 | 8.69 |
| locked share of game time | 57 % | 59 % | 59 % |
| elixir spent / available | 81 % | 74 % | 74 % |
| elixir leaked at the cap per game (share of time at cap) | "~0.44" | 9.3 | 10.0 (10.7 %) |
| decisions with p_play < tau | 73.5 % | 81.2 % | 80.8 % |

The sim bot does much better than the phone bot: it takes a tower in most games (4.2 Hog Riders a game, about one
crown a game) and wins 14-17 %.  Tempo figures (plays per minute, lock share) match; the first-tower time is in the
phone's range but later.  Likely reasons, most likely first:

1. The scripted trainer barely defends (2.6 defensive plays a game, chosen with probability 0.3-0.6 per threat) — the
   real trainer's defence was not part of the observed statistics, and the phone bot's Hog did only ~2,700 damage.
2. Perception on the phone fails in ways the noise model does not have (wrong / missed hand cards, failed taps,
   stops), so the phone bot executes fewer of its intended plays well.
3. The sim bot sits at 10 elixir 11 % of the time (10 elixir leaked per game); if the phone's 0.44 is elixir per game
   the two differ by a factor of 20 — the unit of the phone figure should be checked.
4. Trainer pushes are smaller at the top end than observed (median 11 vs 13), and its 7th / 8th cards are guesses.

## 4. Arms vs the scripted trainer v2 (400 games each, seeds 1000-1399, paired)

Levels as on the phone.  cens = share of games with no own princess tower lost; rej = plays per game moved by the
crforge mask to a neighbouring cell.

| Arm | win | cr for | cr against | 1st own tower lost, median [IQR] | cens | own HP lost | opp. princess dmg | game length (median) | plays / min | spent | leak / game | locked | p < tau | rej |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a baseline | 16.8 % | 1.23 | 2.48 | 83 [52, 117] | 4 % | 14,089 | 5,683 | 166 | 8.7 | 74 % | 10.0 | 59 % | 81 % | 6.3 |
| b tau 0.08 | 30.2 % | 1.51 | 2.20 | 88 [54, 130] | 9 % | 12,928 | 6,282 | 163 | 9.3 | 79 % | 6.0 | 63 % | 77 % | 6.2 |
| c shield | 10.7 % | 0.71 | 2.17 | 123 [86, 154] | 10 % | 12,747 | 4,965 | 184 | 10.2 | 82 % | 8.0 | 69 % | 82 % | 4.6 |
| d shield + tau 0.08 | 14.5 % | 0.95 | 2.20 | 122 [86, 152] | 9 % | 12,745 | 5,558 | 184 | 10.4 | 84 % | 6.0 | 71 % | 78 % | 4.8 |
| e = d, lock 3.3 | 30.5 % | 1.05 | 1.70 | 143 [94, 178] | 22 % | 10,678 | 5,822 | 184 | 11.5 | 89 % | 2.5 | 65 % | 80 % | 5.0 |
| f = d, lock 2.0 | 46.5 % | 1.00 | 1.17 | 166 [106, never] | 40 % | 8,098 | 5,781 | 184 | 13.2 | 93 % | 0.3 | 46 % | 84 % | 5.4 |
| g = b, lock 2.0 | 47.0 % | 1.70 | 1.76 | 100 [61, 158] | 20 % | 11,013 | 6,811 | 176 | 11.1 | 88 % | 0.6 | 38 % | 83 % | 5.1 |
| h unconstrained | 80.0 % | 1.25 | 0.45 | never | 75 % | 4,423 | 6,167 | 184 | 13.4 | 94 % | 0.3 | 0 | 83 % | 5.2 |
| i = h + shield | 67.0 % | 0.92 | 0.59 | never [180, never] | 65 % | 4,801 | 5,520 | 184 | 14.1 | 95 % | 0.0 | 0 | 83 % | 6.6 |
| j = d, perfect opp. plays | 22.0 % | 0.92 | 1.91 | 140 [92, 173] | 19 % | 11,659 | 5,382 | 184 | 10.5 | 84 % | 6.2 | 72 % | 73 % | 4.5 |
| k = d, no opp. plays | 7.5 % | 0.94 | 2.54 | 90 [55, 133] | 2 % | 14,154 | 5,573 | 175 | 10.3 | 85 % | 4.3 | 70 % | 82 % | 5.1 |

No draws, no faulted or truncated game in any arm.  Card mix per game — a: ice spirit 4.2, hog 4.2, ice golem 4.0,
skeletons 3.7, musketeer 3.5, cannon 2.0, fireball 0.9, log 0.7; d: ice golem 5.6, musketeer 5.5, cannon 5.0, skeletons
4.6, ice spirit 4.6, hog 2.7, log 2.3, fireball 1.6 (21.7 of its ~32 plays come from the shield); h: ice spirit 8.1, ice
golem 7.7, skeletons 7.5, cannon 6.4, log 5.1, musketeer 4.2, hog 3.2, fireball 1.2.

Paired differences, arm minus reference, bootstrap 95 % interval (2,000 resamples over games).  "1st tower" = time of
the first own princess-tower loss censored at 180 s (restricted mean, seconds).

| Arm | win vs a | crowns against vs a | 1st tower vs a | own HP lost vs a |
|---|---|---|---|---|
| b | +13.5 pts [8.0, 19.2] | -0.28 [-0.41, -0.15] | +8.1 [3.7, 12.8] | -1,160 [-1,648, -698] |
| c | -6.0 [-10.5, -1.7] | -0.31 [-0.43, -0.18] | +30.4 [25.8, 35.0] | -1,342 [-1,815, -842] |
| d | -2.3 [-7.5, 3.0] | -0.28 [-0.41, -0.15] | +29.0 [23.5, 34.2] | -1,343 [-1,873, -826] |
| e | +13.7 [7.8, 19.8] | -0.78 [-0.92, -0.64] | +43.2 [37.8, 48.4] | -3,410 [-3,973, -2,884] |
| f | +29.7 [23.7, 35.5] | -1.31 [-1.45, -1.18] | +55.5 [49.8, 60.7] | -5,991 [-6,581, -5,414] |
| g | +30.2 [24.2, 36.3] | -0.72 [-0.86, -0.58] | +21.2 [15.5, 26.4] | -3,075 [-3,622, -2,531] |
| h | +63.3 [58.0, 68.5] | -2.03 [-2.15, -1.91] | +79.1 [74.3, 83.9] | -9,666 [-10,184, -9,147] |
| i | +50.3 [44.0, 56.2] | -1.89 [-2.02, -1.76] | +77.2 [72.1, 82.1] | -9,288 [-9,850, -8,739] |
| j | +5.2 [0.0, 10.7] | -0.57 [-0.71, -0.43] | +39.9 [34.2, 45.4] | -2,430 [-2,983, -1,863] |
| k | -9.3 [-13.8, -4.8] | +0.06 [-0.05, 0.17] | +8.0 [2.7, 13.2] | +65 [-353, 492] |

| Arm | win vs d | crowns against vs d | 1st tower vs d | own HP lost vs d |
|---|---|---|---|---|
| a | +2.3 [-3.0, 7.5] | +0.28 [0.15, 0.41] | -29.0 [-34.2, -23.5] | +1,343 [826, 1,873] |
| b | +15.8 [10.5, 21.3] | -0.00 [-0.14, 0.13] | -20.9 [-26.1, -15.9] | +183 [-373, 750] |
| c | -3.7 [-8.5, 1.0] | -0.03 [-0.16, 0.10] | +1.4 [-3.5, 6.4] | +2 [-555, 548] |
| e | +16.0 [10.5, 22.0] | -0.50 [-0.65, -0.36] | +14.2 [9.7, 18.6] | -2,067 [-2,674, -1,466] |
| f | +32.0 [26.0, 37.8] | -1.04 [-1.18, -0.90] | +26.4 [21.0, 31.8] | -4,647 [-5,303, -4,025] |
| g | +32.5 [26.7, 38.2] | -0.44 [-0.58, -0.31] | -7.8 [-13.3, -1.6] | -1,732 [-2,327, -1,158] |
| h | +65.5 [60.5, 70.5] | -1.76 [-1.88, -1.63] | +50.1 [45.6, 55.0] | -8,323 [-8,911, -7,770] |
| i | +52.5 [46.8, 58.3] | -1.61 [-1.74, -1.49] | +48.2 [43.3, 53.4] | -7,945 [-8,497, -7,399] |
| j | +7.5 [2.0, 13.0] | -0.29 [-0.44, -0.15] | +10.9 [6.4, 15.4] | -1,087 [-1,678, -496] |
| k | -7.0 [-11.2, -2.7] | +0.34 [0.22, 0.45] | -21.0 [-25.6, -16.1] | +1,409 [947, 1,888] |

## 5. Ladder-deck pool (step 6), everything level 11

6a. All 121 base cards map to crforge rows (`decks/card_names.json`), none is missing from the model vocabulary.
`-ev1` -> `schema.slot_evolution`, `-hero` -> `schema.slot_hero` (both exist; 598 decks have an evolution, 444 a hero).
The model's cost table differs from the tables for void (3 vs 5), mirror (3 vs 1 + copied card) and has no entry
(default 3) for minion-giant 4, ronin 5, rune-giant 4, spirit-empress 6, vines 3.

6b. All 612 distinct decks were accepted with their full slot flags and played 120 s without a fault or a
NOT_MODELLED refusal: 612 usable decks = 100 % of the 794 battles.  In 26 decks one card was never played within the
120 s (Mega Knight 6, Golem 4, Witch 4, ...), so those cards are "no fault seen", not "exercised" in that deck.

6c. Sanity checks, model with no live constraints at seat 0:

| Opponent | n | win | draw | loss | crowns for / against |
|---|---|---|---|---|---|
| same model, Hog 2.6 mirror | 200 | 51.5 % | 0 | 48.5 % | 0.53 / 0.50 |
| crforge ScriptedBot with the trainer deck | 199 | 74.9 % | 0.5 % | 24.6 % | 0.90 / 0.45 |
| crforge ScriptedBot with Hog 2.6 | 200 | 97.5 % | 0 | 2.5 % | 1.02 / 0.04 |

(One scripted-trainer game was lost to an end-of-run bug of the harness, fixed afterwards.)  The unconstrained model
plays 13-16 cards a minute and spends 92-95 % of its elixir; mirror games mostly run the full overtime (median 309 s).

6d. Tune split (435 decks, 567 battles; held-out 177 decks, 227 battles, untouched; `decks/split.json`).  1,000 games
per arm, decks drawn in proportion to their count, same seeds and draws in every arm; the opponent is the same event
model without constraints.

| Arm | win | draw | loss | lost 0-3 | cr for | cr against | own HP lost | damage dealt | 1st own tower lost (median) |
|---|---|---|---|---|---|---|---|---|---|
| a live baseline | 0.1 % | 0 | 99.9 % | 68 % | 0.06 | 2.51 | 9,756 | 1,426 | 74 s |
| d shield + tau 0.08 | 0.6 % | 0 | 99.4 % | 53 % | 0.05 | 2.16 | 8,657 | 1,374 | 102 s |
| e = d, lock 3.3 | 1.6 % | 0 | 98.4 % | 44 % | 0.07 | 1.99 | 7,992 | 1,501 | 109 s |
| h unconstrained | 23.7 % | 0.3 % | 76.0 % | 2 % | 0.30 | 0.90 | 4,246 | 2,786 | 210 s |
| i = h + shield | 13.0 % | 0 | 87.0 % | 12 % | 0.18 | 1.19 | 5,043 | 2,108 | 167 s |

Paired vs a (95 %): d win +0.5 pts [0.0, 1.0], crowns against -0.35 [-0.41, -0.28], own HP lost -1,099 [-1,276, -919];
e win +1.5 [0.7, 2.4], crowns against -0.52 [-0.59, -0.46], HP -1,764 [-1,967, -1,567]; h win +23.6 [21.2, 26.4],
crowns against -1.61 [-1.67, -1.54]; i win +12.9 [11.0, 14.8], crowns against -1.32 [-1.39, -1.25].
e vs d: win +1.0 [0.1, 1.9], crowns against -0.17 [-0.24, -0.11].  i vs h: the shield costs 10.7 points of win rate.

By opponent archetype (win % / crowns against):

| Archetype | n | a | d | e | h | i |
|---|---|---|---|---|---|---|
| beatdown (giant, golem, lava, ...) | 193 | 0 / 2.86 | 0 / 2.66 | 0.5 / 2.35 | 23.3 / 1.07 | 6.7 / 1.55 |
| bridge spam | 199 | 0 / 2.90 | 0.5 / 2.63 | 0 / 2.45 | 18.1 / 0.94 | 7.5 / 1.46 |
| hog | 161 | 0 / 2.12 | 0 / 1.83 | 0 / 1.91 | 29.8 / 0.76 | 21.1 / 0.97 |
| other | 161 | 0.6 / 2.31 | 0.6 / 1.94 | 3.1 / 1.69 | 30.4 / 0.81 | 21.7 / 0.93 |
| bait | 147 | 0 / 2.55 | 0.7 / 1.88 | 2.0 / 1.72 | 12.9 / 1.00 | 9.5 / 1.07 |
| royal giant / e-giant | 74 | 0 / 2.14 | 2.7 / 1.81 | 1.4 / 1.69 | 35.1 / 0.73 | 12.2 / 1.05 |
| siege | 65 | 0 / 2.06 | 1.5 / 1.63 | 9.2 / 1.38 | 21.5 / 0.85 | 15.4 / 0.88 |

Caveats specific to the pool: our deck is played plain (no evolution / hero slot) while 598 of 612 opponent decks carry
evolutions and 444 a hero — that alone may explain why the unconstrained Hog model wins 24 % here but 51.5 % in the
mirror; the shield does not see 9 new cards' units and 17 evolved sub-unit rows were unmapped and dropped (Recruit,
Recruit_EV1, SkeletonArmy_EV1_*, ThreeMusketeer_Rework_Character_*, Ghost_EV1_Summon_*, ...).

## 6. Throughput

Models in the loop on the A100 slice, 0.1 s simulation step.  A trainer arm alone: 400 games in 152 s (2.6 games/s,
64 envs, 8 threads).  With 5-10 runs sharing the 12 CPUs: 0.44-1.8 games/s per arm (shield arms 0.5-0.65, each arm
5.5-15 min).  Pool arms (128 envs, both seats model-driven, 5 at once): 0.56-0.76 games/s, 22-30 min per 1,000 games.
The Python main thread is the bottleneck, not crforge or the GPU.

## 7. Things that look wrong or surprising

- The model's back-line cells are (8-9, 30): king-tower tiles in crforge (the back row is y = 31).  2,530 of arm a's
  plays (6.3 a game: ice spirit, skeletons, musketeer, ice golem) were moved one cell back.  Either the replay ->
  cell mapping the model was trained with is one row off at the back, or the game snaps such taps; check on the phone.
- The shield also picks tower tiles: 842 of 8,694 shield plays in arm d were moved (Musketeer at (8-9, 27-28) = king
  tower, Ice Golem at (8-9, 27), Ice Spirit at (13, 24-25) / (3, 24) = princess tower), mostly by 1-2 cells.  The live
  backend's `_legal` (y >= 17) does not catch these, so on the phone they would be tapped on a tower.
- The shield makes two thirds of the plays in arms c / d and the Hog Rider goes from 4.2 to 2.7 plays a game; crowns
  for drop 1.23 -> 0.95 and the win rate does not improve although the first tower falls ~30 s later.  Without live
  constraints the shield clearly hurts (h 80 % -> i 67 %; pool 24 % -> 13 %).
- 0.76-1.0 plays a game fail on a closed slot: crforge allows no play in the first 4.5 s and the model wants to play
  at once; the bot still pays a lock for it.
- Short games exist (23 of 400 baseline games end before 90 s): one Giant + Night Witch + Firecracker push, unanswered,
  takes a level-15 princess tower ~19 s after the Giant is played and the king tower 15 s later.
- The lock length is by far the largest lever in this sim (lock 4.0 -> 3.3 -> 2.0 -> none: 14.5 % -> 30.5 % -> 46.5 %
  with the shield; 80 % without constraints), larger than tau, shield or opponent-play information.
- Opponent-play information matters: perfect +7.5 points vs d, none -7.0 points and the first tower falls 21 s earlier.

---

# Phase 3 (2026-11-16): shield legality, trainer v3 calibrated on the phone logs, tuning sweep

Files: `out/calib_phone.json` (phone, 77 naturally ended games), `out/p3/` summaries (see the end), code
`calib_stats.py`, `calib_compare.py`, `export_placeable.py`, `run_cfg.py`, `pipeline.py`, `analyze_p3.py`.
Live parameters were re-measured from the phone logs and changed for phase 3 (`simcore.LiveParams` defaults; phase 2
values in brackets): frame -> decision 0.57 s (0.4), decision -> placement 0.83 s (0.3; frame -> placement 1.40 s on
the phone), first decision frame at 4.6-5.1 s (0-0.56 s), unit detection per look 0.95 (0.85).

## A. Shield legality and the back-row question

- Placeable cells, exported from crforge's legality mask with all towers alive (`export_placeable.py`, saved as
  `katacr_phone_io/ios/placeable_cells.json`, hashes equal on server and Mac).  In our cells (x 0-17, y 17-31 = our half):
  king tower x 7-10, y 27-30 (4 x 4); princess towers x 2-4 and x 13-15, y 24-26 (3 x 3); the back row y = 31 is open
  only at x 6-11; the two river corners (0, 17) and (17, 17) are closed.  222 of 270 own-half cells take a troop.
  A building (Cannon, 3 x 3) fits on 116 centre cells: y 18 (x 2-15), y 19-22 (x 1-16), y 23-25 (x 6-11), y 28-29
  (x 1-5, 12-16).  The Log: every own-half cell.  Fireball: everywhere.
- `threat_shield.py` now snaps every returned cell to that table (`snap_cell`: same lane first, then any; Musketeer
  candidates on tower tiles are skipped; the original cell is reported as `snapped_from`; `snap_placeable=False`
  restores the old cells).  New opt-in constructor options for the sweep: `fill_in_only`, `placement_only`,
  `force_min_value`, and `ThreatShield.combine()` (the backend's merge rule plus these options).  Defaults unchanged;
  `event_policy_backend.py` and `training_camp_live.py` were not edited.  Backups:
  `_backups/threat_shield.before_placeable_20261115.py`, `_backups/test_threat_shield.before_placeable_20261115.py`.
  Tests: 44 shield tests (11 new) + 24 backend tests pass.
- How often it mattered: on the 90 phone logs the old shield would have chosen a non-placeable cell in 127 of 2,739
  plays (4.6 %: Musketeer 63, Ice Golem 29, Ice Spirit 26, Skeletons 9); in the simulator 842 of 8,694 (phase 2).
- The replay -> cell mapping is NOT one row off.  505 scraped battles, 30,035 own non-spell placements
  (`event_policy/data.py` loader): at x 7-10 the rows 27-30 have 0 placements and row 31 has 2,194; of 25,875 own-half
  troop placements only 7 (0.03 %) are on a cell crforge closes (all on princess-tower tiles).  Humans place behind
  the king on y = 31, exactly where crforge allows it.
- Why the model still asks for (8-9, 30): the decode takes the cell with the largest 3 x 3 window mass.  The window
  centred on row 30 covers rows 29-31, the one centred on row 31 only rows 30-31, so at the back edge the row-30
  window is never smaller.  It is a decode edge effect, not a data error.  On the phone these plays were executed and
  verified (207 of the 1,462 logged plays, 14 %, were on such cells), so the game accepts the tap and snaps it.
  Using the placeable table as the legality mask of the model decode would remove the effect (not done: report only).

## B. Trainer v3 and the validation against the phone

Everything below is measured the same way on the phone and in the simulator (`calib_stats.py`): through the bot's own
decision ticks (none during the ~4 s lock after each own play), with the enemy units seen at those ticks; a trainer
"instance" is a class re-appearing after more than 6 s.  Phone = the 77 games that ended naturally (13 fail-closed
stops excluded: b2_r3_base, b3_r2_both, b3_r2_looks, b3_r3_both, b4_r1/r2/r5/r6_thi, b5_r1_looks, b5_r1/r3/r7_tlo,
b5_r5_looks).

What the phone logs say about the trainer:

- After our Hog plays (179): a new trainer unit appears in the Hog's lane on its half within 8 s in 59.8 % (next to
  its tower, y < 11: 50.8 %); in other 8-s windows 21.0 % (13.7 %).  Nothing at all seen on its half: 25.1 % (other
  windows 41.1 %).  After our other bridge troops: 21.9 % = no reaction.  The new units: Dark Prince 41, Night Witch
  26, Bat 18, Firecracker 16, E-Wiz 15, Giant 14, Balloon 2; first seen behind the tower (y < 5) 38 %, at the tower
  (5-8) 34 %, 8-11 10 %, 11-15 18 %; first seen 6.2 s after the Hog play (the bot is blind for the first ~4 s).
- It is a steady spender, not a burst pusher: first unit at 14.6 s (bar nearly full; y ~3, at the back), the next at
  24, 35, 46, 59 s; median gap 7.4 s; only 18 % of gaps under 3 s.  The "26-28 s" used for v2 was the time its first
  troop reached our half.  The 13-elixir pushes are single cards overlapping on our half.
- Instances per minute 7.2 (5.9 without Bats); first seen at the back (y < 5) 21 %, mid 20 %, at the bridge 20 %,
  already on our half 40 %.  Per game: Bat 2.8 (Night Witch spawns), Dark Prince 2.8, Night Witch 2.5, Giant 2.0,
  Firecracker 2.0, Balloon 1.5, E-Wiz 1.3.
- Our side: 2.32 Hog plays per game (1.14 per minute), princess-tower damage 2,995 mean / 3,099 median (2,748 with the
  13 stopped runs), first decision tick 4.83 s, first play 5.97 s.
- The opponent-play feed differs by arm: 3.8 plays per minute known to the model in the "base" arm, 8.0-8.5 with
  arena looks / presence ("looks", "pres", "tlo"), 10.1 in "both"; share of ticks below tau 82 % vs 71 %.  The
  simulator's noisy channel (60 % of troop plays) gives 3.6 per minute and 81 % = the "base" arm.

Trainer v3 (`trainer_bot.TrainerBotV3`, fitted to these statistics only): first card at 12.5-14.5 s at the back, then
one card whenever its elixir reaches 8-9.5 (drawn per play), placed behind / with its own lead troop in the lane
(Balloon and E-Wiz at the bridge once the lead is past mid-field), lane kept with a per-game probability 0.80-0.97,
first lane right with p 0.68; a Hog Rider about to cross is answered with probability 0.55-0.85 (per game) by a troop
from hand next to its tower in that lane; Bats is a rare play.  Three fitting rounds (`out/p3/val*`), none looked at
our win rate.

Validation, baseline arm (tau 0.1256, no shield, lock 4.0; 400 games, seeds 1000-1399, `out/p3/val4_*`).  Phone =
77 natural games, all arms pooled (59 of them with the richer opponent-play feed).

| | Phone | Sim v3, feed 0.6 | Sim v3, feed 0.95 | Sim v2 (phase-2 trainer), feed 0.6 |
|---|---|---|---|---|
| lost | 100 % | 88.5 % | 71.5 % | 88.5 % |
| lost 0-3 | 85.7 % | 14.5 % | 7.2 % | 11.3 % |
| crowns for / against | 0.13 / 2.97 | 1.07 / 2.59 | 1.12 / 1.92 | 1.11 / 2.66 |
| first own princess tower lost, median [IQR] | 56 s [46, 80] (screenshots) | 81 s [51, 109] | 124 s [87, 151] | 80 s [50, 103] |
| game length, median [IQR] | 125 s [104, 152] | 166 s [141, 184] | 184 s [174, 189] | 159 s [129, 180] |
| damage to its princess towers, mean (median) | 2,995 (3,099) | 5,533 (4,634) | 6,098 (5,809) | 5,368 (4,424) |
| Hog plays per game (per minute) | 2.32 (1.14) | 3.99 (1.52) | 3.83 (1.25) | 3.84 (1.53) |
| princess damage per Hog play | 1,291 | 1,387 | 1,592 | 1,398 |
| own plays per minute | 8.5 | 8.6 | 9.4 | 8.4 |
| first decision tick / first own play | 4.83 s / 5.97 s | 4.93 s / 7.03 s | 4.93 s / 7.03 s | (old timing) |
| opponent plays known to the model per minute | 8.1 (base arm 3.8) | 3.6 | 5.8 | 3.7 |
| elixir at decision ticks: median, share at 10, share >= 7 | 7, 2.6 %, 51 % | 7, 3.9 %, 73 % | 7, 3.0 %, 64 % | 7, 3.7 %, 74 % |
| leak at the cap, tick method: median / mean per game | 0.47 / 1.23 | 2.5 / 2.68 | 2.0 / 2.38 | 2.0 / 2.51 |
| leak at the cap, true (every 0.1 s) | not observable | 11.4 | 11.9 | 10.7 |
| first trainer unit seen | 14.6 s | 15.6 s | 15.6 s | 29.3 s |
| 2nd / 3rd / 4th trainer unit seen | 23.9 / 35.0 / 46.3 s | 16.5 / 36.6 / 45.9 s | 16.5 / 36.7 / 44.9 s | - |
| trainer instances per minute | 7.2 | 7.3 | 7.8 | 6.9 |
| new unit in the Hog's lane within 8 s (next to its tower) | 59.8 % (50.8 %) | 62.2 % (51.6 %) | 62.4 % (51.7 %) | 39.1 % (16.5 %) |
| the same in other 8-s windows | 21.0 % (13.7 %) | 22.7 % (10.9 %) | 25.2 % (11.6 %) | 26.2 % (17.7 %) |
| threat episodes (>= 3 elixir) per game | 4.65 | 4.2 | 5.1 | 4.1 |
| episode cost, median [IQR]; share >= 9 | 8 [4, 13]; 49 % | 12 [7, 18]; 69 % | 11 [7, 17]; 66 % | 11 [7, 13]; 65 % |
| episode duration, median | 6.2 s | 16.8 s | 13.5 s | - |
| share of ticks with a trainer unit on our half | 37 % | 54 % | 45 % | - |
| first push >= 8 elixir on our half | 29.3 s [23.4, 40.8] | 25.1 s [23.9, 28.1] | 25.4 s | 34.6 s |
| first push on our right; RRRR / LLLL | 67 %; 29 % / 10 % | 64 %; 18 % / 9 % | 65 %; 24 % / 14 % | 65 %; 19 % / 9 % |
| our plays in a big push: number / elixir / same lane | 3 / 8 / 73 % | 4 / 10 / 74 % | 4 / 10 / 78 % | - |

With tau 0.08 (phone "tlo" arm, 11 natural games: damage 4,506, 3.0 Hogs, 140 s) the simulator moves the same way:
damage 6,121, 4.5 Hogs, 171 s (feed 0.6).

Honest reading.  Trainer v3 now matches what could be measured of the real trainer's play (when it starts, how fast it
spends, where it puts cards, how it answers a Hog, lanes).  The simulated baseline still does NOT lose like the phone
bot: it loses 88.5 % of its games but only 14.5 % by 0-3, takes about one crown a game, keeps its first tower 25 s
longer and lasts 40 s longer.  Its Hog does the same damage per play (1,387 vs 1,291), but it plays 1.5 Hogs a minute
instead of 1.1 and lives longer, so the total is 5.5k against 3.0k.  Trainer units also stay on our half much longer
in the simulator (54 % of ticks against 37 %; episodes of 17 s against 6 s) although the towers fall later - the
simulated bot holds pushes that the phone bot does not.  What is still not calibrated and could explain it:
the opponent-play feed (the simulator reports the true deploy cell 0.5-2.5 s after the play; the phone reports where
and when the unit was first detected, with false positives - 8 plays a minute known against a true rate near 6);
failed or late taps and hand misreads on the phone; the real strength of the trainer's units; its two unknown cards.
Use the simulator for differences between configurations, not for win rates.

The two small fixes: (1) the bot no longer decides before its first frame at 4.6-5.1 s, so nothing is refused by the
4.5 s start rule any more (the phone's first play is at 5.97 s [5.54, 6.90]; the simulator's at 7.0 s with tau 0.1256
and 5.9 s with tau 0.08).  (2) Leak at the cap: the phone's "0.44 per game" is the MEDIAN of an estimate that only
sees the bar at decision ticks and holds the value through the 4 s locks; the phase-2 "9-10" was the MEAN of the true
leak.  Computed the same way (tick method) the phone leaks 0.47 median / 1.23 mean per game and the simulated
baseline 2.5 / 2.68, about twice as much; in the simulator the tick method sees less than a quarter of the true leak
(2.7 of 11.4), so the phone's true leak is probably 4-5 elixir per game, not 0.44.

## C. Tuning sweep (trainer v3 at phone levels + ladder pool tune split at level 11, live constraints, lock 4.0)

Opponent-play feed 0.6 (the phone's "base" arm).  All differences are paired over the same seeds; brackets are
bootstrap 95 % intervals (2,000 resamples).  "1st tower" = time of the first own princess-tower loss, censored at
180 s.  Pool: 0-0.5 % wins everywhere, so the pool columns are crowns and tower times.

C1, no shield (400 trainer games, seeds 30000-30399; 600 pool-tune games, seeds 40000-40599):

| tau | win vs trainer | vs 0.1256 (pts) | crowns against vs 0.1256 | 1st tower vs 0.1256 (s) | damage dealt vs 0.1256 | pool: crowns for - against | pool vs 0.1256 |
|---|---|---|---|---|---|---|---|
| 0.04 | 21.5 % | +9.8 [4.5, 15.0] | -0.23 [-0.35, -0.11] | +11.1 [6.6, 15.6] | +1,267 [756, 1,772] | -2.50 | +0.09 [0.02, 0.17] |
| 0.06 | 18.8 % | +7.0 [2.2, 12.0] | -0.15 [-0.27, -0.04] | +9.1 [4.7, 13.5] | +1,073 [658, 1,507] | -2.52 | +0.07 [0.00, 0.15] |
| 0.08 | 19.8 % | +8.0 [3.0, 13.0] | -0.22 [-0.34, -0.10] | +7.7 [3.2, 12.2] | +1,128 [683, 1,559] | -2.49 | +0.10 [0.03, 0.17] |
| 0.10 | 12.8 % | +1.0 [-3.0, 5.0] | -0.06 [-0.17, 0.05] | +5.7 [1.5, 9.9] | +308 [-87, 695] | -2.49 | +0.10 [0.03, 0.16] |
| 0.1256 | 11.7 % | - | (2.62) | (87 s) | (7,961) | -2.59 | - |

0.04-0.08 is a plateau (0.04 vs 0.08: +1.7 pts [-3.7, 7.2]); 0.10 and 0.1256 are worse.  tau 0.08 has the best
rank sum, so C2 uses 0.08.

C2, shield variants at tau 0.08 (same seeds):

| Variant | win vs trainer | vs plain 0.08 (pts) | crowns against vs 0.08 | 1st tower vs 0.08 (s) | own HP lost vs 0.08 | damage dealt vs 0.08 | Hog plays | pool: crowns for - against | pool vs 0.08 |
|---|---|---|---|---|---|---|---|---|---|
| plain 0.08 | 19.8 % | - | (2.40) | (95 s) | (13,840) | (9,090) | 4.47 | -2.49 | - |
| S0 as built | 18.2 % | -1.5 [-6.8, 4.0] | -0.38 [-0.52, -0.24] | +25.6 [20.7, 30.6] | -1,880 [-2,452, -1,313] | -1,657 [-2,133, -1,191] | 2.48 | -2.21 | +0.28 [0.20, 0.35] |
| S1 trigger >= 6 | 19.8 % | 0.0 [-5.0, 5.0] | -0.27 [-0.40, -0.15] | +17.8 [13.5, 22.1] | -1,355 [-1,841, -870] | -765 [-1,209, -352] | 3.40 | -2.31 | +0.19 [0.12, 0.26] |
| S2 trigger >= 9 | 24.0 % | +4.2 [-1.0, 9.8] | -0.30 [-0.43, -0.18] | +14.3 [10.4, 18.1] | -1,284 [-1,754, -821] | -402 [-828, -10] | 3.87 | -2.33 | +0.16 [0.10, 0.22] |
| S3 fill-in only | 18.2 % | -1.5 [-7.0, 4.0] | -0.14 [-0.27, 0.00] | +26.4 [22.1, 30.7] | -823 [-1,330, -305] | -800 [-1,246, -358] | 3.95 | -2.32 | +0.17 [0.10, 0.24] |
| S4 placement only | 12.2 % | -7.5 [-12.5, -2.5] | +0.17 [0.05, 0.29] | -1.7 [-5.7, 2.3] | +512 [47, 1,000] | -983 [-1,384, -576] | 4.22 | -2.50 | -0.01 [-0.07, 0.06] |
| S5 = S1 + S3 | 23.0 % | +3.3 [-1.5, 8.0] | -0.17 [-0.29, -0.06] | +15.7 [11.9, 19.6] | -920 [-1,341, -504] | -206 [-602, 195] | 4.35 | -2.39 | +0.10 [0.04, 0.16] |
| S6 = S4 + forced >= 9 | 12.0 % | -7.8 [-12.8, -2.7] | +0.11 [-0.01, 0.24] | +7.7 [3.4, 12.0] | +237 [-245, 730] | -942 [-1,321, -511] | 4.26 | -2.46 | +0.03 [-0.03, 0.10] |

Rank by trainer win rate: S2 > S5 > t040 > S1 > t080 > t060 > S0 > S3 > t100 > S4 > S6 > t1256.
Rank by pool crown difference: S0 > S1 > S3 > S2 > S5 > S6 > t080 > t100 > S4 > t040 > t060 > t1256.
Rank sum: S2 (3), S1 (4), S5 (5), S0 (6), S3 (9), t080 (10), ...  Top 3 for the fresh-seed re-run: S2, S1, S5.

The pipeline finished on its own (`PIPELINE DONE`, 2026-11-16 ~06:50 UTC; no restart was needed): 42 jobs, all rc 0,
30,000 games in all (C1 5,000, C2 7,000, C3 10,000, C3b + C4 + C3s 8,000).  One game failed: `t1256_f` vs the pool,
game 401 (seed 60401), crforge fault at t = 0; it is left out of every table (n = 999) and of the paired comparisons.

C3, fresh seeds (trainer seeds 50000-50999, pool tune split seeds 60000-60999, 1,000 + 1,000 games per arm, lock 4.0,
feed 0.6).  Win rate with a bootstrap 95 % interval over games; paired differences against the baseline `t1256_f`
(tau 0.1256, no shield) and against plain tau 0.08.

| Arm | win vs trainer | vs baseline (pts) | vs plain 0.08 (pts) | crowns against vs baseline | 1st tower vs baseline (s) | damage dealt vs baseline | Hog plays | win vs pool | pool: crowns for - against | pool vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline tau 0.1256 | 12.6 % [10.6, 14.7] | - | -9.4 [-12.5, -6.2] | (2.53) | (90 s) | (8,049) | 3.99 | 0.0 % [0.0, 0.0] | -2.49 | - |
| plain tau 0.08 | 22.0 % [19.4, 24.6] | +9.4 [6.2, 12.5] | - | -0.20 [-0.27, -0.13] | +8.4 [5.6, 11.2] | +1,075 [786, 1,355] | 4.42 | 0.1 % [0.0, 0.3] | -2.44 | +0.05 [-0.01, 0.11] |
| S2 trigger >= 9 | 19.8 % [17.4, 22.3] | +7.2 [3.9, 10.3] | -2.2 [-5.3, 1.1] | -0.33 [-0.40, -0.26] | +17.7 [14.7, 20.7] | +641 [366, 926] | 3.83 | 0.1 % [0.0, 0.3] | -2.32 | +0.18 [0.11, 0.23] |
| S1 trigger >= 6 | 18.3 % [16.0, 20.6] | +5.7 [2.7, 8.9] | -3.7 [-6.9, -0.2] | -0.37 [-0.44, -0.29] | +23.8 [20.9, 26.8] | +186 [-93, 480] | 3.32 | 0.0 % [0.0, 0.0] | -2.27 | +0.23 [0.16, 0.29] |
| S5 = S1 + S3 | 20.3 % [18.0, 22.7] | +7.7 [4.5, 10.9] | -1.7 [-4.7, 1.5] | -0.26 [-0.33, -0.18] | +20.4 [17.4, 23.4] | +766 [482, 1,049] | 4.34 | 0.1 % [0.0, 0.3] | -2.35 | +0.15 [0.09, 0.20] |

("1st tower" = first own princess-tower loss censored at 180 s, restricted mean.)  Pool against plain 0.08: S2 +0.13
[0.08, 0.17], S1 +0.18 [0.12, 0.23], S5 +0.10 [0.04, 0.14] crowns for - against; first tower +4.2 / +9.5 / +9.0 s.

What held up and what did not:
- tau 0.08 vs 0.1256 holds: +9.4 points on fresh seeds (C1: +8.0).  On the pool it is +0.05 crowns [-0.01, 0.11]
  (C1: +0.10 [0.03, 0.17]), i.e. smaller and no longer clearly above zero, but its first tower still falls 5.5 s
  later [3.2, 7.9].
- The shield variants' trainer win-rate edge over plain 0.08 did NOT hold.  C2 had S2 +4.2, S5 +3.3, S1 0.0; on fresh
  seeds they are -2.2, -1.7 and -3.7 (S1 significantly worse).  The C2 ranking was partly noise from 400 games.
- What the shield variants do reliably: fewer crowns against (-0.13 to -0.17 vs plain 0.08 on the trainer, -0.15 to
  -0.21 on the pool) and a later first tower (+9 to +15 s), paid for with fewer Hog plays and less damage dealt.  They
  defend better and attack less; against the trainer the two cancel or the attack loss wins.
- Rank sums on C3 are tied (t080_f, S5_f, S2_f, S1_f all 3: plain 0.08 is first on the trainer, last of the four on the
  pool).  The pre-registered tie-break (trainer win rate) picked plain tau 0.08 as top 1 and as the best non-baseline.
  This is a tie-break, not a clear win over the shield variants.

C3b, lock length for the top arm (plain tau 0.08, same fresh seeds; lock = 4.0 s mean before, now 3.3 / 2.0):

| Lock | win vs trainer | vs lock 4.0 (pts) | vs baseline (pts) | crowns against vs lock 4.0 | damage dealt vs lock 4.0 | plays / min | locked share | win vs pool | pool: crowns for - against | pool vs lock 4.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| 4.0 | 22.0 % [19.4, 24.6] | - | +9.4 [6.2, 12.5] | (2.33) | (9,124) | 9.3 | 63 % | 0.1 % [0.0, 0.3] | -2.44 | - |
| 3.3 | 26.2 % [23.5, 29.0] | +4.2 [0.8, 7.7] | +13.6 [10.6, 16.9] | -0.09 [-0.17, -0.01] | +461 [190, 742] | 10.0 | 57 % | 0.1 % [0.0, 0.3] | -2.35 | +0.10 [0.04, 0.15] |
| 2.0 | 38.7 % [35.8, 41.7] | +16.7 [13.0, 20.3] | +26.1 [22.6, 29.6] | -0.40 [-0.48, -0.31] | +1,143 [844, 1,453] | 10.7 | 38 % | 0.9 % [0.4, 1.5] | -2.17 | +0.28 [0.21, 0.34] |

Lock 2.0 is again the largest single lever (+16.7 points on top of tau).  Lock 3.3 helps less than in phase 2
(+4.2 here vs +16.0 for e vs d with the shield and trainer v2).  The lock is a live gate: changing it needs the user's
OK and phone work; nothing was changed.

C4, held-out pool (177 decks never used before; seed 70000, 1,000 games per arm; run once, by the pipeline, for the
best non-baseline of C3 = plain tau 0.08; nothing was chosen from it):

| Arm | win | crowns for / against | crowns for - against | 1st own tower lost (median) | damage dealt |
|---|---|---|---|---|---|
| baseline tau 0.1256 | 0.0 % [0.0, 0.0] | 0.03 / 2.66 | -2.63 | 68 s | 1,137 |
| tau 0.08 | 0.1 % [0.0, 0.3] | 0.04 / 2.60 | -2.56 | 76 s | 1,306 |

Paired, 0.08 minus baseline: crowns for - against +0.07 [0.02, 0.13], crowns against -0.06 [-0.11, -0.00], first
tower +3.4 s [1.1, 5.9], damage dealt +169 [99, 236], own HP lost -157 [-295, -7].  Same direction as on the tune split
(+0.05, +5.5 s) and of similar, small size.  Wins against ladder decks stay at 0-0.1 %, so the pool says only
"loses a little less badly".

C3s, sensitivity to the opponent-play feed (trainer only, feed 0.95 instead of 0.6, same fresh seeds; the planned
third arm `<top1>_f_r95` is the same configuration as `t080_f_r95`, so there are two runs):

| Arm | win vs trainer | crowns against | 1st tower (median) |
|---|---|---|---|
| baseline tau 0.1256, feed 0.95 | 26.4 % [23.7, 29.3] | 1.97 | 136 s |
| tau 0.08, feed 0.95 | 35.7 % [32.7, 38.6] | 1.74 | 148 s |

Paired: +9.3 points [5.4, 13.4], crowns against -0.23 [-0.34, -0.14], first tower +7.7 s [4.4, 11.3], damage dealt
+731 [452, 1,003].  The tau effect does not depend on the feed (+9.4 at 0.6, +9.3 at 0.95); the richer feed itself
raises both arms by 10-14 points.

## D. Reading and recommended configuration

- Supported by the evidence: tau 0.08 instead of 0.1256 (no shield).  It is better on fresh trainer seeds (+9.4
  points), at both feed levels, and points the same way on the held-out decks (+0.07 crowns, +3.4 s to the first
  tower).  It also matches the phone's tlo arm (3.16: more damage with tau 0.08), the only phone evidence there is.
- Not supported: any shield variant as a win-rate improvement.  S1 / S2 / S5 trade attack for defence; use them only if
  the goal is to keep towers longer (S1: +15 s to the first tower vs plain 0.08), not to win more.
- Largest lever in the sim: the lock (2.0 s: +16.7 points over lock 4.0 at tau 0.08).  Needs a live-gate change.
- How strong: the paired differences are well outside noise in the sim, but the sim baseline still does not lose the
  way the phone bot does (B: lost 88.5 % with ~1 crown a game and the first tower at 81 s, against 100 % lost, 85.7 %
  lost 0-3 and the first tower at 56 s on the phone).  Absolute win rates do not transfer; directions and paired
  differences are the evidence, and the phone has to confirm them.

## E. Files

Mac (`sim_tuning/out/`): `p3/summary_{C1,C12,C3,C3b,C3s,C4}.txt` (copied from the server, whitespace collapsed; the
normalised sha256 prefixes were checked equal on both sides), `calib_table_4.txt`, `calib_phone.json`.  Not copied:
`out/calib_val4_*.json` (4 x 4.5 kB, same numbers as `calib_table_4.txt`) and the `summary_*.json` files.

Server (`~/katacr-reproduction/sim/tuning/`): `out/p3/` 189 MB (58 run directories `<name>__trainer`, `__pool`,
`__pool_heldout`, each with games.jsonl + meta.json; `pipeline.log`, `jobq.log`, `pipeline_state.json`, `jobs_*.txt`,
`summary_*.{txt,json}`); phase-2 archives `out/results.tar.xz` (16,892 bytes) and `out/examples.tar.xz` (9,492 bytes);
`out/calib_val4_*.json`, `out/calib_table_{1..4}.txt`; server-only scripts `export_placeable.py`, `peek_src.py` and
`out/placeable_cells_raw.json`.
