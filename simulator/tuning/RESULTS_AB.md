# RESULTS_AB: hero abilities chosen by the policy, with only human-visible information  (ab_, 2026-12-07)

Status: code written and CPU-smoke-tested; NOT run on the GPU.  `ab_go.sh` is ready and waits for `ALL_DONE_BSD`
(start it by hand: `cd ~/katacr-reproduction/sim/tuning && nohup bash ab_go.sh > out/ab/ab_go.log 2>&1 &`).
Marker `ALL_DONE_AB`; results are appended below by ab_go.sh.

## Facts that shaped the design (ab_probe.py, CPU)
- crforge: 2 ability slots per seat (actions first_ability = 2305 + j), header `ability_champion / unit / state /
  cooldown_ms / charges / command_ticks` per slot.  Each hero deployment gives ONE charge (charges 0/1); a tap costs
  2 elixir for heroes (knight, giant, bowler, e-wiz, ice-wiz), 1 for archer-queen and the goblins hero (measured as the
  elixir shortfall 1.5 s after a tap).  The goblins hero's slot follows a row `GoblinHero_Flag_Building` (mapped to
  the deck's hero card).  So the decision is "when, during this hero's life, to spend its single charge, or not".
- Humans (cache/abl_hf.npz, ABILITY_DATA.md): activation a median 6.2 s after the hero's last deployment (p25 3.2,
  p75 10.8); ~1.45 activations per hero-deck side and game; ~0.27 activations per hero deployment (smoke subset);
  at decision rows with an open slot, 8.5 % have an activation within the next 2 s.
- FirstLight's heroes: berserker, valkyrie, wizard, balloon, bowler, mini-pekka, mega-minion, barbarian-barrel,
  knight, giant, tombstone, musketeer, dark-prince, ice-golem, goblins, magic-archer.  Of our D-deck heroes only
  bowler, knight, giant and goblins have human labels; electro-wizard / ice-wizard heroes and archer-queen (champion,
  dropped by abl_prep) are learned in the simulator only (the head is shared across heroes).

## Design
- Separate ability head on the card policy's encoder (not a 5th card option): the frozen timing head decides when a
  CARD is played; an ability tap is evaluated at every decision look (0.56 s) for each slot whose crforge mask is open.
  Output p_W = P(own ability j fires within W = 2 s | state).  Simulator: hazard sampling, per-look probability
  1 - (1 - p_W)^(dt_look / W), RNG seeded per game and seat ([seed, 7373, seat]); "thresh" mode (p_W >= tau) exists.
  Head = MLP(ctx vector g, hero card embedding, human-available hero features: time since the hero's last deployment,
  deployments, elixir, time) + a zero-initialised board / info part (board summary, info summary, live slot features:
  mask, charges, cooldown, unit alive / hp / position, enemies within 3 and 6 tiles, nearest enemy, enemies targeting
  it), gated by has_board, so human rows (no board) train the base part only.
- Ability events are history tokens (card = hero base card, who own / opp, no cell, h_abl = 1), the same format as
  abl_hf.npz, in the same 40-token window; they do not change the elixir / dt / count features (as in abl_hf).  The
  frozen timing head still sees plays only.  Both seats see both sides' taps (crforge: both players see the cast).
- Warm start from the newest board-state checkpoint (ab_go.sh: newest event_policy/out/{bsd_r*,bs_r*}.pt by mtime,
  i.e. bsd_r3 after BSD).  Every new map is zero-initialised or a padding row, and the ability-token switch a_tok
  starts at 0 (tokens are padding and the policy does not insert them), so ab_w0 = the BS checkpoint exactly.
  ab_pretrain switches a_tok on.
- Pre-training (ab_pretrain.py, BS part frozen, so card outputs without ability tokens stay exactly the BS ones):
  BCE of the head on every FirstLight decision row of a hero side with an open slot (hero deployed <= 30 s ago, charge
  unused since), target "this side's next activation of that hero is within 2 s"; plus the card / placement loss on
  play rows whose history holds ability tokens (trains the token embedding).  20,000 steps x 1,024 rows; val =
  battle_hash % 50 == 0.  Exports 1.5 M train rows (out/ab/abl_human_sub.npz) as the human anchor for later rounds.
- Rate calibration (ab_calib.py): ability-logit offset in {-2, -1, 0, 1} whose simulated fires per hero deployment
  (ab_r0 ON vs ab_r0 OFF, hero decks, 200 games each, seeds 300000-300199) is closest to the human rate; -> ab_r0b.
  Reason: p_W is learned on event-time rows (as the timing head), the simulator asks every 0.56 s.
- Self-imitation (ab_train.py = bsd_train recipe): game return G, z per (opponent group, learner deck), w = min(exp(beta
  z), 20), beta by ESS >= 30 %.  The same w multiplies the card loss of each logged play AND the ability BCE of each
  logged look with an open slot (target: the learner tapped that slot within 2 s), so taps and non-taps are reweighted
  by outcome like card plays; plus an unweighted human ability anchor (lambda 0.5) and the human card half (hf.npz).
  lr 1e-4 old / 5e-4 ab_ modules, 3,000 steps, 5 % held-out games.

## Information audit (requirement 2)
Already in bs_model.py: own elixir (integer: the harness floors it), hand (4, with affordability) and next card; both
sides' last 40 plays (card, cell, age, rank); match time t / 300 and 4 time bins; estimated opponent elixir from
tracking its plays (ctx), time since / number of each side's plays; every live unit (crforge row, kind, side, x, y,
hp / max, log hp, age since first seen, deploy time; up to 64); all six tower HPs (fraction, log).  Not fed (correct):
opponent hand, exact opponent elixir.  Hand evo / hero forms were zeroed.
Added (info encoder, zero-init injection, gate has_info; all from the seat's own observation):
- exact fractional own elixir; elixir phase 1x / 2x / 3x (crforge full_bar_ms), overtime flag, battle clock left; crowns.
- own hand forms (evo / hero) one-hot.
- own cycle: the 3 cards behind `next`, ordered as a player can know (never-played first, then by last play).
- opponent's revealed cards (crforge enemy_seen, in reveal order) with inferred cycle position: plays since its last
  play, likely-in-hand (>= 4 plays since), time since last play, never-played flag; number of revealed cards.
- crforge's enemy_elixir COUNT (tracked from visible plays incl. ability costs; documented as never the truth).
- ability events of both sides (history tokens) + counts and time since the last enemy tap.
- per unit: ability cast recency (ability_ticks), shield, "is my ability unit"; per slot: see the head above.
Hidden fields never read: the enemy hand, enemy exact elixir, enemy deck beyond what has been revealed.

## Files (all new; no existing file edited)
sim/tuning: ab_model.py, ab_harness.py (copy of bsh_harness + run(ab=True)), ab_policy.py, ab_run.py, ab_init.py,
ab_pretrain.py, ab_calib.py, ab_train.py, ab_report.py, ab_go.sh, ab_probe.py; out/ab/{smoke,gen,cal,eval,logs}.
Checkpoints (by ab_go.sh): event_policy/out/ab_w0, ab_r0, ab_r0b, ab_r1, ab_r2, ab_r3.

## Plan (ab_go.sh)
1. ab_w0 = warm start (CPU).  2. ab_r0 = human pre-training (GPU).  3. ab_r0b = rate calibration.
4. 3 rounds (bsd recipe, 10 BSD decks, learner abilities ON, self-play opponents = the two latest checkpoints with
   abilities ON if they are ab_ ones; pool pre_v3 seats never tap): 2 x 1,200 trainer v3, 3 x 800 pool, 2 x 1,200
   self-play per round; seeds 110000-137700.  Warm-start check on 4,096 real GPU-run rows after r1 generation.
5. Evaluation, old seeds only: per hero deck k (1-9), ab_r0b and ab_r3 with abilities ON vs the same checkpoint OFF,
   same deck both sides, both seat orders, 250 seeds each (decks 1-4: 51000 + 250 (k-1); decks 5-9: 58500 + 250 (k-5)),
   i.e. 500 games per deck and checkpoint; fires per game, deployments, fires per deployment.  Table:
   out/ab/eval/ab_report.txt (appended below).

## CPU smoke (2026-12-07, <= 3 cores via taskset, no GPU; out/ab/smoke)
- OFF = unchanged: ab_run.py with the plain BS checkpoint bs_r0 vs bsd_run.py, 3 trainer games, deck 8, seeds
  50000-50002: games.jsonl byte-identical (same md5).  ab_run.py with the warm-started ab_w0 (abilities off, ab_harness
  ab=True, info features on): identical on every bsd key (plays, towers, winner ...).
- Warm start (ab_init.py --check, 848 logged decisions with real boards and real ab_ features, 600 of them with ability
  events in the history): max |diff| vs bs_r0 of card logits and of all 4 x 576 placement log-probs = 0.0 for BS-only
  inputs, with info / unit / ability features, and with ability events present (a_tok = 0), after save / reload.
- Pre-training (first 300,000 abl_hf rows, 40 steps x 256): ability head val AUC 0.44 -> 0.78, logloss 0.294 -> 0.243
  (constant 0.280).  Human rate on that subset: 0.27 activations per hero deployment; 8.5 % of open-slot rows have an
  activation within 2 s.
- Abilities ON (sample and greedy, self-play / trainer / vs, decks H and 8): taps executed, none refused or dropped;
  slots mapped to bowler / electro-wizard / ice-wizard / knight / goblins; 0-3 taps per seat and game with the prior.
- ab_train.py (2 tiny runs, 60 steps), ab_calib.py, ab_report.py (seat-swapped mirror) ran end to end.
- Queued jobs: the md5 of all 148 existing .py / .sh files in sim/tuning (incl. vendor) and event_policy plus
  bsd_decks.json was taken before any ab_ file was written (~/cc_out/ab/md5_before.txt); afterwards 147 match.  The one
  difference, bsd_go.sh (and RESULTS_BS.md), was rewritten by the BS agent at 21:14 (bs_p0 pre-step); no ab_ step
  writes outside ab_* files, out/ab/ and new event_policy/out/ab_*.pt.
- Not tested: anything on the GPU / at scale (12 M-row pre-training, 7,200-game rounds, 9,000-game evaluation), ab_go.sh
  end to end, whether the calibration grid {-2, -1, 0, 1} brackets the human rate.  Limits: pool (pre_v3) seats never
  tap; electro-wizard / ice-wizard heroes and archer-queen have no human labels.
- Expected ab_go.sh wall time (GPU held, < 35 GB, 7-8 processes like bsd_go): pre-training ~0.5 h (6.5 GB load +
  20,000 steps), calibration ~0.2 h, 3 rounds x (~1 h generation, ab_ featurisation adds ~30 % CPU per decision, +
  ~0.2 h training) ~3.5 h, evaluation 9,000 vs-games ~1 h: about 5-6 h in total.

## Results (ab_go.sh, Tue Dec  8 11:54:58 UTC 2026)

```
ab_ mirror: abilities ON vs the same checkpoint with abilities OFF (same deck, both seat orders)

| ck | deck | games | ability-side score [95%] | crown diff [95%] | fires/game | deploys/game | fires/deploy |
|---|---|---|---|---|---|---|---|
| ab_r0b | 1 d0_bridge_spam | 500 | 0.450 [0.407, 0.494] | -0.170 [-0.309, -0.031] | 1.47 | 2.94 | 0.50 |
| ab_r0b | 2 d2_other | 500 | 0.494 [0.450, 0.538] | -0.010 [-0.108, +0.088] | 0.77 | 2.84 | 0.27 |
| ab_r0b | 3 d6_beatdown | 500 | 0.436 [0.393, 0.480] | -0.160 [-0.290, -0.030] | 2.69 | 3.22 | 0.84 |
| ab_r0b | 4 d8_beatdown | 500 | 0.500 [0.456, 0.544] | -0.004 [-0.197, +0.189] | 0.54 | 1.54 | 0.35 |
| ab_r0b | 5 d9_bait | 500 | 0.462 [0.419, 0.506] | -0.098 [-0.193, -0.003] | 1.56 | 5.73 | 0.27 |
| ab_r0b | 6 d10_other | 500 | 0.408 [0.366, 0.452] | -0.294 [-0.451, -0.137] | 3.77 | 4.70 | 0.80 |
| ab_r0b | 7 d12_siege | 500 | 0.470 [0.427, 0.514] | -0.058 [-0.148, +0.032] | 2.21 | 9.55 | 0.23 |
| ab_r0b | 8 user_gy_gobhut | 500 | 0.425 [0.382, 0.469] | -0.162 [-0.252, -0.072] | 1.51 | 5.78 | 0.26 |
| ab_r0b | 9 user_evolj_gs_zappies | 500 | 0.392 [0.350, 0.435] | -0.310 [-0.441, -0.179] | 3.47 | 4.59 | 0.76 |
| ab_r0b | ALL hero decks | 4500 | 0.449 [0.434, 0.463] | -0.141 [-0.184, -0.098] | 2.00 | 4.54 | 0.44 |
| ab_r3 | 1 d0_bridge_spam | 500 | 0.450 [0.407, 0.494] | -0.202 [-0.341, -0.063] | 0.86 | 2.94 | 0.29 |
| ab_r3 | 2 d2_other | 500 | 0.498 [0.454, 0.542] | +0.008 [-0.089, +0.105] | 1.51 | 3.40 | 0.44 |
| ab_r3 | 3 d6_beatdown | 500 | 0.498 [0.454, 0.542] | -0.020 [-0.154, +0.114] | 2.33 | 2.79 | 0.83 |
| ab_r3 | 4 d8_beatdown | 500 | 0.496 [0.452, 0.540] | -0.042 [-0.225, +0.141] | 0.44 | 1.15 | 0.38 |
| ab_r3 | 5 d9_bait | 500 | 0.460 [0.417, 0.504] | -0.088 [-0.180, +0.004] | 1.83 | 5.64 | 0.32 |
| ab_r3 | 6 d10_other | 500 | 0.425 [0.382, 0.469] | -0.270 [-0.423, -0.117] | 3.68 | 4.52 | 0.81 |
| ab_r3 | 7 d12_siege | 500 | 0.441 [0.398, 0.485] | -0.118 [-0.206, -0.030] | 3.30 | 9.72 | 0.34 |
| ab_r3 | 8 user_gy_gobhut | 500 | 0.423 [0.380, 0.467] | -0.164 [-0.253, -0.075] | 1.85 | 5.75 | 0.32 |
| ab_r3 | 9 user_evolj_gs_zappies | 500 | 0.468 [0.425, 0.512] | -0.100 [-0.236, +0.036] | 2.51 | 4.25 | 0.59 |
| ab_r3 | ALL hero decks | 4500 | 0.462 [0.448, 0.477] | -0.111 [-0.153, -0.068] | 2.04 | 4.46 | 0.46 |

Reference (RESULTS_BS.md, bsh_ rule 'fire when any enemy is near', bs_r0, deck 8): score 0.355 [0.292, 0.423], 9.5 fires/game.  Humans (FirstLight, ABILITY_DATA): ~1.45 hero activations per hero-deck side and game.
```
Calibration: "chosen_bias": -2.0  (out/ab/ab_r0b_calib.json); pre-training: out/ab/ab_r0_pretrain.json;
warm-start check (GPU rows): out/ab/ab_w0_warmstart_check.json; training: out/ab/ab_r{1,2,3}_train.json
