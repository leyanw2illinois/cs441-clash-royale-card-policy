# RESULTS_CK: do the new card/placement checkpoints win more in crforge?  (agent E, 2026-12-06)

## Setup
- Arms differ ONLY in seat 0's card/placement checkpoint: pre_v3 (current), fl_b16 (same arch, more data/steps),
  fl_c (d=384, 6 layers).  Timing head t_pre_bin_kin_init.pt for all.  Pool opponents stay the default model (pre_v3).
- Live constraints = recommended plain arm (RESULTS.md D, C3 arm t080_f): tau 0.08, lock 4.0 s (sd 0.45), no shield,
  r_troop 0.6, phase-3 LiveParams defaults.
- Opponents: trainer v3 (1000 games, seeds 50000-50999, 128 envs) and pool TUNE split (1000 games, seeds 60000-60999,
  250 envs, all level 11).  Held-out split not touched.  Same seeds and decks for every arm (paired).
  1000 games instead of 400/600 because these are exactly the seeds of the existing default arm t080_f (sanity on all
  games) and the whole set took ~35 min (3 processes, 2 threads each).
- Loader: ck_run_cfg.py (new; replaces harness.load_arm_policy in its own process only; no harness or frozen file
  edited, so nothing needed a backup).  ck_card.json in each run dir records the checkpoint path + sha256.
- Intervals: analyze_p3.py paired bootstrap over seeds, 2000 resamples, 95 %.

## Sanity check
pre_v3 through ck_run_cfg.py vs the default arm t080_f (out/p3), same seeds: trainer 1000/1000 games IDENTICAL
(winner, crowns, end time, all tower HP, full play list; 220 wins each); pool 1000/1000 IDENTICAL (1 win each).
Exact reproduction, not just within noise (ck_compare.py).

## Results (out/ck/summary_CK.txt)
| opp | arm | n | win | crowns for | crowns against | own tower HP lost | dmg dealt |
|---|---|---|---|---|---|---|---|
| trainer | pre_v3 | 1000 | 22.0 % | 1.26 | 2.33 | 13,412 | 9,124 |
| trainer | fl_b16 | 1000 | 21.1 % | 1.31 | 2.39 | 13,669 | 9,177 |
| trainer | fl_c | 1000 | 20.9 % | 1.30 | 2.41 | 13,798 | 9,384 |
| pool | pre_v3 | 1000 | 0.1 % | 0.07 | 2.52 | 9,780 | 1,452 |
| pool | fl_b16 | 1000 | 0.0 % | 0.07 | 2.62 | 10,069 | 1,467 |
| pool | fl_c | 1000 | 0.1 % | 0.05 | 2.61 | 10,025 | 1,401 |

Paired differences vs pre_v3 [95 % CI]:
| opp | arm | win (pts) | crown diff | crowns against | own HP lost | dmg dealt | first own tower lost (c180, s) |
|---|---|---|---|---|---|---|---|
| trainer | fl_b16 | -0.9 [-4.4, 2.6] | -0.01 [-0.15, 0.13] | +0.06 [-0.02, 0.14] | +258 [-72, 562] | +53 [-254, 356] | -4.7 [-7.6, -1.8] |
| trainer | fl_c | -1.1 [-4.6, 2.5] | -0.03 [-0.17, 0.11] | +0.08 [-0.00, 0.16] | +386 [74, 697] | +260 [-80, 585] | -5.3 [-8.3, -2.1] |
| pool | fl_b16 | -0.1 [-0.4, 0.0] | -0.10 [-0.16, -0.05] | +0.10 [0.05, 0.16] | +289 [149, 432] | +15 [-64, 96] | -2.1 [-4.5, 0.2] |
| pool | fl_c | 0.0 [-0.3, 0.3] | -0.11 [-0.17, -0.06] | +0.09 [0.03, 0.15] | +245 [102, 389] | -50 [-129, 21] | -2.8 [-5.3, -0.2] |
(crowns-for differences, point estimates only: trainer +0.05 / +0.05, pool 0.00 / -0.02.)

## Reading
- No evidence that either new checkpoint wins more.  Trainer win-rate differences are about -1 point with intervals
  of +-3.5 points: they cannot tell a 1-point effect either way.
- Defence looks slightly WORSE with both new checkpoints, consistently: vs the pool +0.1 crowns against and about
  -0.1 crown difference (intervals exclude 0), +250-290 own tower HP lost; vs the trainer the first own tower falls
  ~5 s earlier.  Offence (damage dealt, crowns for) is unchanged within noise.  Effects are small, and several metrics
  were looked at (no multiplicity correction), so treat them as "not better, possibly a little worse".
- Pool win rate is ~0 for every arm (the bot loses almost every game to the pool model at tau 0.08); crowns and
  damage carry that comparison.

## Commands (server, ~/katacr-reproduction/sim/tuning)
    nohup ./ck_jobs.sh > out/ck/ck_jobs.log 2>&1 &      # the whole run above + sanity + analysis, ends ALL_DONE_E
  which runs, for opp in trainer (seed0 50000, envs 128) / pool (seed0 60000, envs 250) and ck in pre_v3 fl_b16 fl_c:
    $PY -u ck_run_cfg.py --card CK --name ck_CK --opp OPP --seed0 S --envs E --tau 0.08 --shield none --lock 4.0 \
        --r_troop 0.6 --games 1000 --split tune --trainer v3 --threads 2 --outdir out/ck
    $PY ck_compare.py out/ck/def_t080_f__OPP out/ck/ck_pre_v3__OPP          # sanity
    $PY analyze_p3.py --tag CK --cfgs def_t080_f,ck_pre_v3,ck_fl_b16,ck_fl_c --ref ck_pre_v3 --outdir out/ck

One line for a further checkpoint (replace fl2_X; ~35 min with the pool run; pre_v3 arms are reused):
    C=fl2_X; PY=~/katacr-reproduction/envs/evt/bin/python; for o in "trainer 50000 128" "pool 60000 250"; do set -- $o; $PY -u ck_run_cfg.py --card $C --name ck_$C --opp $1 --seed0 $2 --envs $3 --tau 0.08 --shield none --lock 4.0 --r_troop 0.6 --games 1000 --split tune --trainer v3 --threads 2 --outdir out/ck > out/ck/logs/ck_$C.$1.log 2>&1; done; $PY analyze_p3.py --tag CK_$C --cfgs ck_pre_v3,ck_$C --ref ck_pre_v3 --outdir out/ck

## Files
ck_run_cfg.py, ck_compare.py, ck_jobs.sh; runs in out/ck/ck_<arm>__<opp>/ (def_t080_f__* are symlinks to out/p3);
logs out/ck/logs/, out/ck/ck_jobs.log; tables out/ck/summary_CK.{txt,json}; smoke tests out/ck/smoke/.

## Not done
- fl2_* checkpoints (not yet available) and fl_d (not requested).
- Held-out deck split (by rule), phone-like richer feed (r_troop 0.95), other locks/taus, shield variants.
- Pool opponents were not switched to the new checkpoints (by design: only our seat changes).
- Only one seed set per opponent; GPU memory not measured directly (nvidia-smi denied; models are 20-50 MB, batches small).
- The simulator gaps listed in README.md still apply (trainer is a guess, pool is the imitation model).
