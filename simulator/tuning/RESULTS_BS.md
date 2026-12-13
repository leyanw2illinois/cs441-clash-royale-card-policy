# RESULTS_BS: a card/placement policy that sees the board, trained on game outcome  (agent E, 2026-12-07)

Status: code built and smoke-tested; pipeline queued behind the novision run (bs_go.sh -> bs_batch.sh).  Results below
are filled in when the first batch (3 rounds) is evaluated.

## Model (bs_model.py)
BSPolicy = EventPolicy (si_r20 weights) + a board encoder: one token per live entity read exactly from crforge at the
decision's observation (row id from crforge's 1,466-entry vocabulary, kind, side own/enemy, cell embedding, x, y,
hp / max_hp, log hp, age since first seen (entity id), deploy time; up to 64, troops/buildings first) + a CLS token
from the six towers (hp fraction, log hp), 2-layer transformer (d 128).  The board enters through zero-initialised,
has_board-gated maps: added to the ctx token before the policy transformer, to the ctx and hand vectors after it, and
a card-conditioned spatial term on the placement logits (CNN over a 5-channel unit raster: own / enemy hp fraction,
own / enemy count, enemy log hp).  Human rows have no board (gate 0) and use exactly the old path.
Timing head: unchanged (frozen t_pre_bin_kin_init); giving it the board would mean retraining it - not cheap, skipped.

## Warm-start check (bs_init.py, out/bs/bs_r0_warmstart_check.json)
bs_r0 = BSPolicy initialised from si_r20.  On 123 logged decisions with real boards (CPU smoke): max |diff| vs si_r20 of
card logits and of all 4 x 576 placement log-probs = 0.0 with the real board, with the board zeroed, and without the
board keys, both in memory and after save/reload.  (A 4,096-row GPU check runs in the pipeline after r1 generation.)

## Other checks
- bs_policy greedy decode (plain si_r20) vs policy_batch.BatchPolicy: 3/3 trainer games identical (seeds 50000-50002).
- sample mode with plain and BS checkpoints, pool and self opponents, bs_train (CPU, 60 steps): run without errors.

## Setting ("no handicap"; same for every arm, generation and evaluation)
opp_info perfect, crforge legal mask (harness 'mask' rule: our half only, except spells / miner / goblin-drill), lock L (bs_go.sh rule: 0.5 only if si_r20 at 0.5 beats 1.0 on
the paired crown difference with intervals above 0 on both opponents in out/novision; else 1.0), timing/latency
otherwise phase-3 defaults; evaluation greedy, tau 0.055.  Reference arm: si_r20 under exactly this setting.

## Training loop (bs_batch.sh; recipe of si_round.sh)
Per round: ~7,000 exploring games (temperature 1, tau U(0.035, 0.085) per game - narrowed from 0.04-0.12 because lower
tau was better in RESULTS_SI): trainer v3 2 x 1,500, pool TUNE 4 x 600, self-play Hog 2.6 mirror vs the two latest own
checkpoints (r1: si_r22, si_r21; r2: bs_r1, si_r22; r3: bs_r2, bs_r1; greedy, same setting) 800 each.
Return G = tower-HP differential / 1000 + 2 x crown difference, standardised per opponent group; weights
min(exp(beta z), 20), beta = largest with ESS >= 30 %; batch half human (hf.npz) / half self-play; 3,000 steps, lr 1e-4
(old weights) / 5e-4 (new board modules).  Generation seeds 407000-490800 (below 500000); eval seeds 50000-50999
(trainer, 2 x 500) and 60000-60999 (pool, 5 x 200); held-out split untouched.

## Files
bs_model.py, bs_harness.py (harness.py + board_raw per request; diff 25 lines), bs_policy.py, bs_run.py, bs_init.py,
bs_train.py, bs_analyze.py, bs_batch.sh, bs_go.sh; out/bs/{gen,eval,logs,smoke}; checkpoints event_policy/out/bs_r*.pt.


# BSD: self-play and other decks (queued after ALL_DONE_BS; bsd_go.sh, log out/bsd/bsd_go.log, marker ALL_DONE_BSD)

## Deck set D (fixed before any game: out/bsd/bsd_decks.json)
Rule: Hog 2.6 (our deck, no evolution flags) + the 7 most frequent TUNE-split decks that are "usable" with no
unmapped / not-in-vocab / never-played / refused / faulting / not-modelled card (all 435 TUNE decks pass that test);
ties broken by lower deck index.  Evolution / hero slot flags as in the pool.
| id | name | count | cards |
|---|---|---|---|
| 0 | hog26 | - | hog-rider, musketeer, cannon, ice-golem, ice-spirit, skeletons, fireball, the-log |
| 1 | d0_bridge_spam | 28 | arrows, bandit, battle-ram-ev1, electro-wizard-hero, furnace, giant-skeleton, heal-spirit, lumberjack-ev1 |
| 2 | d2_other | 9 | archer-queen, cannon-ev1, earthquake, ice-spirit, royal-delivery, royal-hogs-ev1, skeletons, the-log |
| 3 | d6_beatdown | 7 | arrows, bowler-hero, giant, giant-snowball-ev1, graveyard, guards, witch-ev1, zappies |
| 4 | d8_beatdown | 5 | electro-wizard, elite-barbarians-ev1, giant-hero, heal-spirit, mini-pekka, rage, sparky, zap-ev1 |
| 5 | d9_bait | 5 | barbarian-barrel, furnace-ev1, goblin-hut, graveyard, ice-wizard-hero, knight, poison, skeletons-ev1 |
| 6 | d10_other | 5 | baby-dragon-ev1, balloon, barbarian-barrel, bowler, freeze, inferno-dragon-ev1, knight-hero, tornado |
| 7 | d12_siege | 5 | archers-ev1, electro-spirit, fireball, knight-hero, skeletons, tesla-ev1, the-log, x-bow |
| 8 | user_gy_gobhut | user | furnace-ev1, ice-wizard-hero, knight-ev1, graveyard, poison, goblin-hut, skeletons, barbarian-barrel |
| 9 | user_evolj_gs_zappies | user | lumberjack-ev1, goblins-hero, knight-ev1, giant-skeleton, mother-witch, bandit, zappies, arrows |
Decks 8 and 9 were added at the user's request before any BSD game, after bsd_validate_deck.py (vocab + name map, crforge accepts the full evolution / hero flags, 16 x 120 s scripted games: every card played, no fault, no NOT_MODELLED; out/bsd/validate_*.json) and one CPU smoke game per opponent type each (trainer, pool, self, pre_v3 seat-swapped; out/bsd/smoke2): all ran, all 8 cards played.  D has 10 decks.
Skipped: deck 1 (count 18; = Hog 2.6 with evolutions, already represented by id 0) and decks 14, 15 (count 5, ties
beyond the 7th).  Caveat: the policy never uses champion / hero abilities (archer-queen, *-hero), so those cards are
played as plain troops.
Feasibility: the learner seat runs any D deck (harness per-game deck0 / slots0, level 11, crforge mask); CPU smoke
games with decks 2, 3, 5, 7 vs trainer, pool, self and pre_v3 (swapped seats) ran without errors.

## Plan (bsd_go.sh)
- Start: the bs round with the largest (trainer + pool) paired crown difference vs si_r20 among rounds that beat it
  (sum > 0, at least one interval above 0, no interval entirely below 0); else bs_r0.  Lock = the one bs_go chose.
- 3 rounds of the bs recipe (bsd_run.py sample mode, bsd_train.py): learner deck uniform from D per game; per round
  2 x 1,200 trainer v3 games, 3 x 800 pool games (pre_v3 with a TUNE pool deck), 1,200 self-play games vs each of the
  two latest own checkpoints (opponent deck also uniform from D).  Returns standardised per (opponent group, learner
  deck).  Seeds 71000-99400.
- Evaluation of the final checkpoint (old-seed range only): (a) per D deck vs pre_v3 with the same deck, 200 games in
  each seat order (seeds 52000-53999); (b) final policy on both sides, 45 deck pairs x 2 seat orders x 100 games
  (seeds 54000-58499); (c) Hog 2.6 vs trainer and pool exactly as the bs evaluation (seeds 50000 / 60000), paired vs
  e_si_r20.  Tables: out/bsd/eval/bsd_report.txt, out/bs/eval/paired_*.txt.
Files: bsd_run.py, bsd_train.py, bsd_report.py, bsd_go.sh.


## Hero / champion abilities (rule-based, bsh_*; added 2026-12-07 before BSD started)
- crforge exposes 2 ability actions per seat (first_ability = 2305 + slot j, opened by the mask) and header fields
  ability_champion / ability_unit (entity id) / ability_state / cooldown / charges.  All 9 non-Hog D decks have an
  ability unit (heroes and archer-queen); the policy itself never chooses abilities.
- Rule (bsh_rules.py, table out/bsh/bsh_rules.json): a model seat taps slot j when the mask allows it and an enemy
  troop / building is within R tiles of the ability unit; R by name: archer / wizard / little-prince 6, bowler 5.5,
  giant / goblin / skeleton-king / golden-knight / monk / mighty-miner 3, knight 2.5, default 5.  Same rule for every
  model seat (learner, self-play opponent, pre_v3 pool seat); the scripted trainer does not use it.
- Implementation: bsh_harness.py = bs_harness.py + run(abilities=rule) (default None = no change); bsd_run.py
  --abilities off|all|seat0|seat1 (default off = bs_harness, unchanged).  No file imported by bs_go.sh was edited
  (md5 of bs_harness / bs_run / bs_policy / bs_model / bs_train / bs_batch / bs_go identical before and after).
- Identity checks after the change: bsd_run through bsh_harness with abilities None vs bs_harness: 3/3 games
  identical; bs_run greedy decode vs policy_batch.BatchPolicy: 3/3 identical.  Smoke with abilities on: decks 8 / 9
  vs pre_v3, trainer, pool and self all ran; 4-28 abilities fired per seat per game.
- BSD now: generation and evaluations (a) / (b) with abilities ON for all model seats; (c) Hog 2.6 vs trainer / pool
  with abilities OFF (bs_run, comparable with bs) and in addition vs the pool with abilities ON (pool seat fires;
  bsd_run --deck0 0, reference e_si_r20ab on the same seeds).

- Sanity (out/bsh/sanity_summary.txt): bs_r0 vs bs_r0 with user_gy_gobhut on both sides, 200 CPU games (seeds 71500-71599, both seat orders), one side fires abilities:
  games 200; ability side win rate 0.355 [0.292, 0.423] (Wilson 95%); crown diff (ability side) -0.28; abilities fired per game by the ability side: mean 9.5, median 9
- Decision after the sanity check: the ability side LOST (35.5 % [29.2, 42.3]), so bsd_go.sh was restored to the pre-ability version (abilities OFF everywhere in BSD, D = 10 decks); the ability code stays available behind bsd_run.py --abilities (default off).  Likely cause: abilities cost elixir and the rule fires ~9.5 times per game whenever any enemy is near.

## BSD start rule (added 2026-12-07 after the NOVISION result; bsd_go.sh pre-step, runs after ALL_DONE_BS)
- Pre-step: pre_v3 at tau 0.08 under the bs setting on the old eval seeds (e_pre_v3t08: trainer 50000-50999, pool 60000-60999); bs_p0 = BSPolicy warm start from pre_v3 with the same zero-init check (out/bs/bs_p0_warmstart_check.json); every bs round reported vs BOTH references (out/bs/eval/paired_e_si_r20_*.txt and paired_e_pre_v3t08_*.txt).
- Candidate = best of {bs rounds, bs_r0} by the sum rule vs si_r20 (largest trainer + pool paired crown-diff sum, at least one interval above 0, none entirely below 0; bs_r0 = si_r20 exactly).  It is kept only if its paired (trainer + pool) crown-diff sum vs pre_v3@0.08 has a 95 % upper bound >= 0 (the two bootstrap intervals combined as independent normals); otherwise BSD starts from bs_p0 (self-play opponents then bs_p0 and the latest bs round).  The deciding numbers are appended below by bsd_go.sh.
- BSD start decision: candidate e_si_r20 (sum of paired crown diffs vs si_r20 +0.000); vs pre_v3@0.08: trainer -0.277 [-0.406, -0.142], pool -0.182 [-0.259, -0.103], sum -0.459 [-0.612, -0.306] -> start = bs_p0  (rule: keep the candidate only if the upper bound >= 0, else bs_p0)
