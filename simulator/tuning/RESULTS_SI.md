# RESULTS_SI: filtered self-imitation on simulator outcomes  (agent E, 2026-12-06)

Status: complete (r1, r2, fresh-seed test).  Best arm on fresh seeds: si_r2 @ tau 0.055 (see the last results section).

## Setup
- Generation (si_gen.py): our seat = pre_v3 card/placement + frozen timing head t_pre_bin_kin_init, lock 4.0 s, no
  shield, r_troop 0.6.  Exploration: tau per game U(0.04, 0.12) (from the seed); when the timing head plays, the card is
  SAMPLED from softmax(logits / 1.0) over affordable cards and the cell from softmax(placement log-probs / 1.0) over
  legal cells (the greedy decode uses best card + 3x3-window argmax).  Pool opponents: greedy pre_v3, default settings.
  Logged per own play: the exact model-input row (same keys/format as the human cache), label/x/y, seed, t, p_play,
  tau, log-probs of the sampled card and cell (si_decisions.npz); per game: games.jsonl (winner, crowns, towers).
- r1 data: 6,400 games vs trainer v3 (seeds 100000-106399) + 6,400 vs the pool TUNE split (seeds 200000-206399);
  300,077 own plays (23-24 per game).  12,800 games instead of 30k: pool games run ~0.6 games/s per process and the
  6-process limit made 30k ~2 h; generation took 45 min.  Held-out deck split untouched.
- Return G = (own tower HP left - enemy tower HP left) / 1000 + 2.0 x (crowns for - crowns against), standardised per
  opponent type over its games -> z (trainer: mean -10.7, sd 7.3; pool: mean -13.9, sd 3.5).
- Training (si_train.py): copy of pre_v3 (same format/args, out/si_r1.pt).  Batch 1024 = 512 human rows (cache/hf.npz,
  battle_hash % 50 != 0, normal train_big.loss_fn) + 512 self-play rows with weight min(exp(beta z), 20) in the same
  loss; mirror p 0.5 per half; AdamW lr 1e-4 (OneCycle, 5 % warm-up), wd 0.05, 3,000 steps, 7 min, GPU 3.0 GB reserved.
  beta = largest of {3, 2, 1.5, 1, 0.75, ...} with ESS >= 30 % -> beta 0.75, ESS 39.1 % (beta 1 was below 30 %).
  5 % of games (seed % 20 == 0; 15,272 rows) held out.
- Evaluation: ck_run_cfg.py --card si_r1, same 1,000 trainer seeds (50000+) and 1,000 pool seeds (60000+) as
  ck_pre_v3 in RESULTS_CK.md, tau 0.08, lock 4.0, no shield, greedy decode; analyze_p3.py paired bootstrap (2,000).

## Training curve (out/si/si_r1_train.json)
| step | self-play held-out loss (weighted) | self-play train-subset loss (weighted) | human val loss (Hog, 1,502 rows) |
|---|---|---|---|
| 0 | 4.908 (4.881) | 4.809 (4.833) | 4.708 |
| 1500 | 4.842 (4.816) | 4.713 (4.706) | 4.750 |
| 3000 | 4.834 (4.808) | 4.700 (4.686) | 4.746 |
The held-out weighted loss falls a little (-0.07); human loss rises a little (+0.04): the model moved, but not far.

## Mean return by tau bucket (r1 generation data, exploring policy; z per opponent type, 95 % CI)
| opp | tau | games | win | crown diff | mean G | mean z |
|---|---|---|---|---|---|---|
| trainer | 0.04-0.06 | 1,583 | 10.3 % | -1.65 | -9.87 | +0.120 [+0.067, +0.174] |
| trainer | 0.06-0.08 | 1,575 | 9.6 % | -1.70 | -10.28 | +0.064 [+0.013, +0.115] |
| trainer | 0.08-0.10 | 1,671 | 8.0 % | -1.77 | -10.89 | -0.020 [-0.066, +0.026] |
| trainer | 0.10-0.12 | 1,571 | 5.5 % | -1.95 | -11.94 | -0.165 [-0.208, -0.121] |
| pool | 0.04-0.06 | 1,532 | 0.0 % | -2.57 | -13.68 | +0.065 [+0.014, +0.115] |
| pool | 0.06-0.08 | 1,608 | 0.1 % | -2.56 | -13.73 | +0.051 [+0.000, +0.101] |
| pool | 0.08-0.10 | 1,652 | 0.0 % | -2.59 | -13.99 | -0.024 [-0.072, +0.023] |
| pool | 0.10-0.12 | 1,608 | 0.1 % | -2.63 | -14.21 | -0.088 [-0.135, -0.040] |
Lower tau is monotonically better on both opponents (under sampled card/placement).  Consistent with the C1 plateau
0.04-0.08; suggests checking tau 0.05-0.06 greedily (not done).  Note: the exploring policy itself is weak (trainer
win 8 % vs 22 % greedy): sampling at temperature 1 costs a lot.

## Evaluation r1 (paired vs pre_v3, same seeds; out/ck/summary_SI_si_r1.txt)
| opp | arm | win | crowns for / against | own tower HP lost | dmg dealt |
|---|---|---|---|---|---|
| trainer | pre_v3 | 22.0 % | 1.26 / 2.33 | 13,412 | 9,124 |
| trainer | si_r1 | 24.5 % | 1.32 / 2.25 | 13,123 | 9,360 |
| pool | pre_v3 | 0.1 % | 0.07 / 2.52 | 9,780 | 1,452 |
| pool | si_r1 | 0.1 % | 0.06 / 2.50 | 9,672 | 1,455 |

| opp | win (pts) | crown diff | crowns against | own HP lost | dmg dealt |
|---|---|---|---|---|---|
| trainer | +2.5 [-0.8, 5.6] | +0.14 [+0.02, +0.26] | -0.08 [-0.15, -0.00] | -289 [-571, +8] | +236 [-25, 490] |
| pool | 0.0 [-0.3, 0.3] | +0.01 [-0.05, +0.07] | -0.02 [-0.07, +0.04] | -108 [-247, +38] | +4 [-61, 73] |

Round-2 rule (better crown diff vs both, CI excludes 0 on one, not worse on the other): trainer +0.14 [0.02, 0.26],
pool +0.01 [-0.05, 0.07] -> PASSES, so r2 was started.  Reading: a small gain vs the trainer, just clear of 0 on crown
difference (one of several metrics; not corrected for multiplicity), nothing measurable vs the pool.  Every trainer
metric moves the same way, which makes it more believable than a single-metric blip, but it is not yet solid.

## Round 2 (generated with si_r1, trained si_r2 from si_r1; old evaluation seeds 50000 / 60000)
Data: 6,400 trainer games (seeds 300000+) + 6,400 pool games (400000+), 300,263 own plays; beta 0.75, ESS 39.1 %.
Training: self-play held-out weighted loss 4.992 -> 4.976, human val loss 4.746 -> 4.777 (cumulative drift from
pre_v3: 4.708 -> 4.777).  Tau buckets: out/si/report_gen_r2.txt (same pattern as r1).

| opp | arm | win | crowns for / against | own HP lost | dmg dealt | paired crown diff vs pre_v3 | paired win (pts) |
|---|---|---|---|---|---|---|---|
| trainer | si_r2 | 22.9 % | 1.29 / 2.28 | 13,193 | 9,409 | +0.08 [-0.05, +0.21] | +0.9 [-2.5, 4.2] |
| pool | si_r2 | 0.2 % | 0.07 / 2.46 | 9,639 | 1,465 | +0.05 [-0.01, +0.11] | +0.1 [-0.2, 0.4] |
Paired own HP lost: trainer -218 [-526, +73], pool -141 [-284, +12]; crowns against: trainer -0.05 [-0.13, +0.03],
pool -0.06 [-0.11, +0.00].  r2 is not better than r1 vs the trainer; slightly better (n.s.) vs the pool.  No more rounds.

## Final test on fresh seeds (PRE-REGISTERED before any of these games were run, 2026-12-06 ~14:15 UTC)
Seeds never used tonight: trainer v3 seed0 500000 (1,000 games), pool TUNE split seed0 600000 (1,000 games); lock 4.0,
no shield, greedy decode.  Arms: {pre_v3, si_r1, si_r2} x tau {0.08, 0.055}, all paired on the same seeds.
- Primary metric: paired crown difference vs (pre_v3, tau 0.08), per opponent, 95 % paired-bootstrap interval.
- Secondary: win rate vs the trainer (paired difference vs pre_v3 tau 0.08).
- Everything else descriptive.  No multiplicity correction (5 comparisons x 2 opponents); read single borderline
  intervals accordingly.
Command: nohup ./fresh_jobs.sh > out/fresh/fresh_jobs.log 2>&1 &   (marker ALL_DONE_E3; table out/fresh/summary_FRESH.txt)

### Fresh-seed results (ALL_DONE_E3 14:46 UTC; out/fresh/summary_FRESH.txt; 12 x 1,000 games, 0 faults)
Primary (pre-registered): paired crown difference vs (pre_v3, tau 0.08), 95 % paired bootstrap.
Secondary: trainer win rate, paired difference in points.
| arm | trainer win | trainer win diff (pts) | trainer crown diff | pool win | pool crown diff |
|---|---|---|---|---|---|
| pre_v3 @0.08 (ref) | 20.3 % | - | - | 0.1 % | - |
| pre_v3 @0.055 | 22.5 % | +2.2 [-1.2, 5.6] | +0.08 [-0.05, +0.21] | 0.1 % | -0.01 [-0.06, +0.05] |
| si_r1 @0.08 | 23.9 % | +3.6 [+0.5, 6.8] | +0.16 [+0.05, +0.28] | 0.0 % | +0.07 [+0.02, +0.12] |
| si_r1 @0.055 | 25.4 % | +5.1 [+1.7, 8.5] | +0.23 [+0.10, +0.36] | 0.3 % | +0.07 [+0.02, +0.13] |
| si_r2 @0.08 | 26.9 % | +6.6 [+2.8, 10.3] | +0.30 [+0.15, +0.44] | 0.2 % | +0.12 [+0.06, +0.18] |
| si_r2 @0.055 | 30.1 % | +9.8 [+6.0, 13.6] | +0.44 [+0.30, +0.58] | 0.1 % | +0.13 [+0.07, +0.19] |

Descriptive (means; paired vs ref in brackets):
| arm | trainer cr for / against | trainer own HP lost | trainer dmg dealt | pool cr for / against | pool own HP lost | pool dmg dealt |
|---|---|---|---|---|---|---|
| pre_v3 @0.08 | 1.27 / 2.39 | 13,703 | 9,109 | 0.06 / 2.54 | 9,802 | 1,396 |
| pre_v3 @0.055 | 1.32 / 2.37 | 13,606 [-97] | 9,275 [+165] | 0.05 / 2.54 | 9,796 [-5] | 1,480 [+84] |
| si_r1 @0.08 | 1.31 / 2.27 | 13,193 [-510] | 9,365 [+255] | 0.06 / 2.47 | 9,679 [-122] | 1,467 [+71] |
| si_r1 @0.055 | 1.34 / 2.24 | 13,094 [-609] | 9,493 [+384] | 0.07 / 2.48 | 9,653 [-149] | 1,600 [+203] |
| si_r2 @0.08 | 1.38 / 2.21 | 13,020 [-683] | 9,695 [+586] | 0.07 / 2.43 | 9,548 [-254] | 1,422 [+26] |
| si_r2 @0.055 | 1.45 / 2.13 | 12,623 [-1,080] | 9,949 [+840] | 0.07 / 2.42 | 9,518 [-284] | 1,545 [+149] |
(own-HP-lost intervals for every si arm exclude 0 on both opponents; see summary_FRESH.txt.)

### Reading
- The r1 gain held up on fresh seeds and is larger than on the old seeds vs the pool (+0.07 vs +0.01); r2 adds more.
  Ordering is monotone: pre_v3 < si_r1 < si_r2 on both opponents, and tau 0.055 adds on top for the si models vs
  the trainer (for pre_v3 alone tau 0.055 is not distinguishable from 0.08).
- Best arm: si_r2 @ tau 0.055: trainer +0.44 crowns [0.30, 0.58], win 30.1 % vs 20.3 % (+9.8 [6.0, 13.6]); pool +0.13
  crowns [0.07, 0.19], mostly from fewer crowns conceded (pool win rate stays ~0).
- 10 comparisons without multiplicity correction, but the best-arm intervals are far from 0 on both opponents.
- Caveats before the phone: everything is in crforge.  The trainer is a guessed policy; the pool opponents ARE pre_v3
  (the same model si_r* was trained against), so part of the pool gain may be exploitation of that opponent.
  Human-validation loss drifted 4.708 -> 4.777 (si_r2), i.e. the policy is slightly less human-like.  tau 0.055 needs
  the live backend's threshold changed.  Recommended next step: a small phone A/B (si_r2 @0.055 vs current) rather
  than a straight swap.

## Commands (server, ~/katacr-reproduction/sim/tuning)
    nohup ./si_round.sh r1 pre_v3 si_r1 100000 200000 > out/si/si_round_r1.log 2>&1 &     # gen -> train -> eval -> analyze
    nohup ./si_round.sh r2 si_r1  si_r2 300000 400000 > out/si/si_round_r2.log 2>&1 &     # round 2 (running)
  si_round.sh runs: si_gen.py (2 x 3,200 trainer games, 4 x 1,600 pool games, --temp 1.0 --tau_lo 0.04 --tau_hi 0.12
  --lock 4.0 --shield none), si_report.py (tau buckets -> out/si/report_gen_R.txt), si_train.py --init CARD --out OUT
  --steps 3000 --lr 1e-4 --ess_min 0.3, ck_run_cfg.py --card OUT on seeds 50000 (trainer) / 60000 (pool), and
  analyze_p3.py --tag SI_OUT --cfgs ck_pre_v3,ck_OUT --ref ck_pre_v3 --outdir out/ck.
Fresh test: fresh_jobs.sh (out/fresh/).  Files: si_gen.py, si_train.py, si_report.py, si_round.sh; data out/si/gen_r1/*; logs out/si/logs/; checkpoint
event_policy/out/si_r1.pt; training report out/si/si_r1_train.json.

## Not done / caveats
- 12.8k games, not 30k.  One training run per round (no beta / lr / steps sweep; no seed repeats).
- Credit assignment is per game: every play in a game gets the game's return; tau varies per game and is not
  regressed out of z (it explains part of z, see the tau table), so some weight goes to "low-tau games".
- Timing head frozen; tau 0.08 greedy for evaluation (a lower tau was not evaluated).
- The evaluation seeds are the same 1,000 + 1,000 as RESULTS_CK and are now used for a decision (the round-2 rule);
  a final claim should be confirmed on fresh seeds.  Held-out deck split not used.
