# RESULTS_A: win prediction trained on the FirstLight corpus

All numbers are also in results.json. Model settings were chosen on corpus validation log loss only; test sets were scored once.

## Data

Corpus prep counts: {"replays": 252238, "drop_result_draw": 674, "battles_kept": 251564, "content_groups": 251564, "battles_in_duplicate_groups": 0, "split_train": 226708, "split_val": 12430, "split_test": 12426, "team_win_rate_x1000": 633}

Self-collected test sets: {"T1": {"n": 44, "in_corpus": 0, "flipped": 27, "team_win_rate": 0.8409090909090909}, "T2": {"n": 129, "in_corpus": 0, "flipped": 60, "team_win_rate": 0.8604651162790697}, "T3": {"n": 789, "in_corpus": 0, "flipped": 354, "team_win_rate": 0.6032953105196451}, "tag_overlap_T1_T2_T3": [0, 0, 0], "T3_files": 7, "T3_unique_tags": 789, "T3_dropped_draw_or_missing": 0}

## Validation (corpus val, battle-level reconciled log loss of the chosen config)

| model | 0 s | 30 s | 60 s | 90 s | 120 s | 180 s |
|---|---|---|---|---|---|---|
| prior | 0.693 | 0.693 | 0.693 | 0.693 | 0.693 | 0.693 |
| logreg | 0.685 | 0.683 | 0.677 | 0.668 | 0.653 | 0.568 |
| lgbm | 0.644 | 0.653 | 0.646 | 0.633 | 0.614 | 0.523 |
| tfm | 0.670 | 0.669 | 0.662 | 0.658 | 0.648 | 0.599 |

Chosen configs: {"prior@0": {"p": 0.5}, "logreg@0": {"C": 0.2}, "lgbm@0": {"num_leaves": 63, "best_iter": 2807}, "tfm@0": {"d": 128, "L": 4, "H": 4, "epoch": 9, "params": 556422}, "prior@30": {"p": 0.5}, "logreg@30": {"C": 0.2}, "lgbm@30": {"num_leaves": 63, "best_iter": 2128}, "tfm@30": {"d": 128, "L": 4, "H": 4, "epoch": 9, "params": 556422}, "prior@60": {"p": 0.5}, "logreg@60": {"C": 0.05}, "lgbm@60": {"num_leaves": 63, "best_iter": 2219}, "tfm@60": {"d": 128, "L": 4, "H": 4, "epoch": 9, "params": 556422}, "prior@90": {"p": 0.5}, "logreg@90": {"C": 0.2}, "lgbm@90": {"num_leaves": 63, "best_iter": 2656}, "tfm@90": {"d": 128, "L": 4, "H": 4, "epoch": 9, "params": 556422}, "prior@120": {"p": 0.5}, "logreg@120": {"C": 1.0}, "lgbm@120": {"num_leaves": 63, "best_iter": 2470}, "tfm@120": {"d": 128, "L": 4, "H": 4, "epoch": 9, "params": 556422}, "prior@180": {"p": 0.5}, "logreg@180": {"C": 5.0}, "lgbm@180": {"num_leaves": 63, "best_iter": 2469}, "tfm@180": {"d": 128, "L": 4, "H": 4, "epoch": 9, "params": 556422}}

## corpus test, 60 s cutoff

| model | n | team win rate | accuracy | AUC | log loss | Brier | ECE | Brier - prior [95% CI] |
|---|---|---|---|---|---|---|---|---|
| prior | 12426 | 0.629 | 0.629 [0.621, 0.639] | 0.500 [0.500, 0.500] | 0.693 [0.693, 0.693] | 0.250 [0.250, 0.250] | 0.129 [0.121, 0.139] | 0.000 [0.000, 0.000] |
| logreg | 12426 | 0.629 | 0.564 [0.556, 0.572] | 0.573 [0.563, 0.584] | 0.678 [0.674, 0.681] | 0.243 [0.241, 0.244] | 0.114 [0.106, 0.123] | -0.007 [-0.009, -0.006] |
| lgbm | 12426 | 0.629 | 0.618 [0.609, 0.627] | 0.650 [0.640, 0.660] | 0.646 [0.641, 0.650] | 0.228 [0.226, 0.230] | 0.102 [0.094, 0.111] | -0.022 [-0.024, -0.020] |
| tfm | 12426 | 0.629 | 0.593 [0.584, 0.602] | 0.617 [0.607, 0.626] | 0.662 [0.658, 0.666] | 0.235 [0.234, 0.237] | 0.108 [0.100, 0.117] | -0.015 [-0.016, -0.013] |

## T1 ranked_top_part02 (44), 60 s cutoff

| model | n | team win rate | accuracy | AUC | log loss | Brier | ECE | Brier - prior [95% CI] |
|---|---|---|---|---|---|---|---|---|
| prior | 44 | 0.841 | 0.841 [0.727, 0.932] | 0.500 [0.500, 0.500] | 0.693 [0.693, 0.693] | 0.250 [0.250, 0.250] | 0.341 [0.227, 0.432] | 0.000 [0.000, 0.000] |
| logreg | 44 | 0.841 | 0.364 [0.227, 0.500] | 0.517 [0.186, 0.816] | 0.735 [0.685, 0.787] | 0.271 [0.246, 0.296] | 0.380 [0.292, 0.482] | 0.021 [-0.004, 0.046] |
| lgbm | 44 | 0.841 | 0.545 [0.409, 0.682] | 0.695 [0.427, 0.909] | 0.707 [0.630, 0.794] | 0.257 [0.221, 0.298] | 0.364 [0.270, 0.464] | 0.007 [-0.029, 0.048] |
| tfm | 44 | 0.841 | 0.409 [0.273, 0.545] | 0.510 [0.312, 0.706] | 0.742 [0.682, 0.800] | 0.274 [0.246, 0.302] | 0.365 [0.251, 0.467] | 0.024 [-0.004, 0.052] |

## T2 course dev (129), 60 s cutoff

| model | n | team win rate | accuracy | AUC | log loss | Brier | ECE | Brier - prior [95% CI] |
|---|---|---|---|---|---|---|---|---|
| prior | 129 | 0.860 | 0.860 [0.798, 0.915] | 0.500 [0.500, 0.500] | 0.693 [0.693, 0.693] | 0.250 [0.250, 0.250] | 0.360 [0.298, 0.415] | 0.000 [0.000, 0.000] |
| logreg | 129 | 0.860 | 0.543 [0.465, 0.628] | 0.570 [0.426, 0.708] | 0.695 [0.652, 0.736] | 0.251 [0.231, 0.270] | 0.356 [0.293, 0.413] | 0.001 [-0.019, 0.020] |
| lgbm | 129 | 0.860 | 0.612 [0.527, 0.698] | 0.641 [0.498, 0.778] | 0.656 [0.608, 0.705] | 0.233 [0.212, 0.256] | 0.333 [0.276, 0.394] | -0.017 [-0.038, 0.006] |
| tfm | 129 | 0.860 | 0.527 [0.442, 0.612] | 0.587 [0.435, 0.736] | 0.726 [0.665, 0.796] | 0.262 [0.237, 0.289] | 0.369 [0.308, 0.429] | 0.012 [-0.013, 0.039] |

## T3 event_policy raw+fresh (789), 60 s cutoff

| model | n | team win rate | accuracy | AUC | log loss | Brier | ECE | Brier - prior [95% CI] |
|---|---|---|---|---|---|---|---|---|
| prior | 789 | 0.603 | 0.603 [0.569, 0.638] | 0.500 [0.500, 0.500] | 0.693 [0.693, 0.693] | 0.250 [0.250, 0.250] | 0.103 [0.069, 0.138] | 0.000 [0.000, 0.000] |
| logreg | 789 | 0.603 | 0.620 [0.586, 0.654] | 0.642 [0.602, 0.679] | 0.629 [0.612, 0.646] | 0.221 [0.213, 0.229] | 0.040 [0.024, 0.074] | -0.029 [-0.037, -0.021] |
| lgbm | 789 | 0.603 | 0.655 [0.622, 0.686] | 0.693 [0.656, 0.729] | 0.604 [0.576, 0.633] | 0.211 [0.199, 0.223] | 0.026 [0.022, 0.068] | -0.039 [-0.051, -0.027] |
| tfm | 789 | 0.603 | 0.644 [0.610, 0.676] | 0.677 [0.639, 0.713] | 0.617 [0.587, 0.649] | 0.215 [0.203, 0.228] | 0.044 [0.030, 0.081] | -0.035 [-0.047, -0.022] |

## Win probability over time (AUC / Brier by cutoff)

| model | set | 0 s | 30 s | 60 s | 90 s | 120 s | 180 s |
|---|---|---|---|---|---|---|---|
| logreg | test | 0.541 / 0.246 | 0.548 / 0.246 | 0.573 / 0.243 | 0.602 / 0.238 | 0.630 / 0.233 | 0.737 / 0.201 |
| logreg | T1 | 0.461 / 0.275 | 0.579 / 0.273 | 0.517 / 0.271 | 0.703 / 0.261 | 0.741 / 0.239 | 0.803 / 0.219 |
| logreg | T2 | 0.612 / 0.240 | 0.605 / 0.244 | 0.570 / 0.251 | 0.648 / 0.251 | 0.637 / 0.247 | 0.797 / 0.203 |
| logreg | T3 | 0.577 / 0.235 | 0.609 / 0.230 | 0.642 / 0.221 | 0.659 / 0.216 | 0.668 / 0.212 | 0.752 / 0.189 |
| lgbm | test | 0.650 / 0.227 | 0.632 / 0.232 | 0.650 / 0.228 | 0.670 / 0.222 | 0.691 / 0.216 | 0.781 / 0.183 |
| lgbm | T1 | 0.643 / 0.252 | 0.691 / 0.263 | 0.695 / 0.257 | 0.749 / 0.243 | 0.741 / 0.225 | 0.876 / 0.171 |
| lgbm | T2 | 0.600 / 0.229 | 0.632 / 0.239 | 0.641 / 0.233 | 0.657 / 0.233 | 0.645 / 0.230 | 0.816 / 0.191 |
| lgbm | T3 | 0.650 / 0.228 | 0.668 / 0.218 | 0.693 / 0.211 | 0.719 / 0.202 | 0.715 / 0.204 | 0.791 / 0.177 |
| tfm | test | 0.590 / 0.239 | 0.600 / 0.238 | 0.617 / 0.235 | 0.626 / 0.233 | 0.643 / 0.229 | 0.710 / 0.209 |
| tfm | T1 | 0.454 / 0.267 | 0.409 / 0.285 | 0.510 / 0.274 | 0.537 / 0.292 | 0.633 / 0.259 | 0.753 / 0.250 |
| tfm | T2 | 0.586 / 0.250 | 0.586 / 0.251 | 0.587 / 0.262 | 0.548 / 0.268 | 0.543 / 0.257 | 0.603 / 0.238 |
| tfm | T3 | 0.631 / 0.230 | 0.656 / 0.223 | 0.677 / 0.215 | 0.693 / 0.211 | 0.700 / 0.207 | 0.749 / 0.193 |

## Model files

{"lgbm_0.joblib": 7775453, "lgbm_120.joblib": 7524205, "lgbm_180.joblib": 7524476, "lgbm_30.joblib": 6444811, "lgbm_60.joblib": 6748641, "lgbm_90.joblib": 8094167, "logreg_0.joblib": 4557, "logreg_120.joblib": 12084, "logreg_180.joblib": 12038, "logreg_30.joblib": 12002, "logreg_60.joblib": 11975, "logreg_90.joblib": 12145, "tfm.pt": 2246837}

## Method notes

- Label: corpus result from the team side (victory = 1, defeat = 0); draws (674) dropped. Self-collected: winner from crowns, draws dropped.
- Duplicate check: battles grouped by the sorted (tick, base card) play list, side ignored. The corpus has 0 such duplicates, so groups = battles; split 90/5/5 by group (seed 441).
- Overlap: 0 of T1, T2, T3 battles match any corpus battle by content; no battle tag is shared between T1, T2 and T3.
- One feature function: corpus battles are converted to the course battle dict and fed to the unchanged src/features.py perspective_features; perspective augmentation and per-battle reconciliation (0.5 * (p_team + 1 - p_opp)) as in the course code.
- Coordinate frame fix: the course features assume the team plays from the top (row = 32 - y // 1000). The corpus native frame has the team at the bottom, so corpus y is mapped to 32000 - native_y. The self-collected JSON turned out to be in a mixed frame (team at the top in only about half of the battles), so each self-collected battle is rotated 180 degrees when the median team play y is below the median opponent play y (this rule matches corpus ground truth in 99.6% of battles; it uses all plays of the battle, which reveals orientation only, not the result). This changes the course features for T1/T2 relative to the earlier course pipeline.
- Decks: tower troop removed (corpus and T3 decks have 8 cards, course decks had 9); -ev2 mapped to -ev1. 20 T2 battles (royaleapi_replays_C8PCCURPJ.json) have no decks in the JSON and are scored on events only.
- Majority prior: under perspective augmentation the training prior is exactly 0.5, so the prior predicts 0.5 for every battle (Brier 0.25). The team-side base rate is skewed (corpus 0.63, T1 0.84, T2 0.86, T3 0.60) because "team" is the tracked player; a perspective-symmetric model cannot use that, by design.
- Models: logistic regression (MaxAbsScaler, C in {0.05, 0.2, 1, 5}); LightGBM (num_leaves in {15, 63}, lr 0.05, early stopping on corpus val); Transformer (d 128, 4 layers, 4 heads; one model for all cutoffs, cutoff sampled per example; epoch chosen on corpus val log loss at 60 s). Choices made per cutoff on corpus val reconciled log loss.
- Bootstrap: battle-level, 2000 resamples for T1-T3, 500 for corpus test; paired Brier difference against the 0.5 prior.

## Not done / caveats

- No architecture or learning-rate search for the Transformer (single config, epoch selection only); no random forest retrained.
- A smoke run (models trained on 3,000 battles) printed test AUCs once while debugging the report script; nothing was chosen from it.
- Calibration error = ECE with 10 equal-width bins; on 44 battles it is noisy.

# v2 (round 2)

Note: T1-T3 had already been scored for v1 before v2 was built. No v2 choice used test numbers; every choice below was made on corpus validation only.

## Old course pipeline rerun (train.py models + features, 129 dev battles, 60 s)

| variant/model | T1 AUC | T1 Brier | T3 AUC | T3 Brier |
|---|---|---|---|---|
| oriented/logistic_regression | 0.552 | 0.302 | 0.563 | 0.303 |
| oriented/majority_baseline | 0.500 | 0.250 | 0.500 | 0.250 |
| oriented/random_forest | 0.614 | 0.247 | 0.552 | 0.266 |
| raw/logistic_regression | 0.579 | 0.298 | 0.561 | 0.306 |
| raw/majority_baseline | 0.500 | 0.250 | 0.500 | 0.250 |
| raw/random_forest | 0.633 | 0.232 | 0.547 | 0.268 |

raw = original features on the original JSON (as train.py); oriented = same models with the v1 coordinate fix. artifacts/metrics.json reference: RF T1 AUC 0.618, Brier 0.232.

## Paired battle-level bootstrap at 60 s (new minus old; negative Brier = new better)

| comparison | n | AUC diff [95% CI] | Brier diff [95% CI] |
|---|---|---|---|
| v1lgbm60_minus_old_random_forest_raw/T1 | 44 | 0.062 [-0.197, 0.307] | 0.026 [-0.022, 0.074] |
| v1lgbm60_minus_old_random_forest_raw/T3 | 789 | 0.147 [0.104, 0.190] | -0.058 [-0.074, -0.042] |
| v1lgbm60_minus_old_logistic_regression_raw/T1 | 44 | 0.116 [-0.185, 0.415] | -0.041 [-0.118, 0.031] |
| v1lgbm60_minus_old_logistic_regression_raw/T3 | 789 | 0.132 [0.090, 0.175] | -0.095 [-0.117, -0.074] |
| v2best60_minus_oldRF/T1 | 44 | 0.015 [-0.215, 0.228] | 0.022 [-0.028, 0.075] |
| v2best60_minus_v1lgbm60/T1 | 44 | -0.046 [-0.171, 0.068] | -0.004 [-0.026, 0.018] |
| v2best60_minus_oldRF/T3 | 789 | 0.156 [0.111, 0.200] | -0.059 [-0.075, -0.044] |
| v2best60_minus_v1lgbm60/T3 | 789 | 0.009 [-0.008, 0.027] | -0.002 [-0.007, 0.003] |

## v2 validation

Feature ablation at 60 s (LightGBM, lr 0.1): {"all": 0.6459, "base_only": 0.6472, "minus_elixir": 0.6474, "minus_deck": 0.6473, "minus_te": 0.6464, "minus_proxy": 0.6453}; kept groups: ['base', 'elixir', 'deck', 'te']

| model | 0 s | 30 s | 60 s | 90 s | 120 s | 180 s | 240 s |
|---|---|---|---|---|---|---|---|
| ens_v2lgbm+tfm2 | 0.651 | nan | nan | nan | nan | 0.502 | 0.445 |
| ens_v2tc+tfm2 | nan | 0.651 | 0.639 | 0.624 | 0.602 | nan | nan |
| tfm2 | 0.661 | 0.659 | 0.648 | 0.632 | 0.610 | 0.509 | 0.458 |
| v2lgbm | 0.649 | 0.654 | 0.643 | 0.630 | 0.614 | 0.522 | 0.464 |
| v2tc | 0.659 | 0.653 | 0.641 | 0.628 | 0.611 | 0.523 | 0.477 |
| v2tcdeploy | 0.666 | 0.659 | 0.647 | 0.635 | 0.617 | 0.528 | 0.484 |

Chosen per cutoff (lowest val log loss): {"0": "v2lgbm", "30": "ens_v2tc+tfm2", "60": "ens_v2tc+tfm2", "90": "ens_v2tc+tfm2", "120": "ens_v2tc+tfm2", "180": "ens_v2lgbm+tfm2", "240": "ens_v2lgbm+tfm2"}

Time-conditioned LightGBM summary: {"127_0.05": {"iters": 2867, "xz_bytes": 14179172}, "63_0.1": {"iters": 2425, "xz_bytes": 6030092}, "chosen": "(127, 0.05)", "31_0.1": {"iters": 1500, "xz_bytes": 1887968}}

Transformer v2: {"best_epoch": 22, "epochs_run": 27, "params": 556422, "size_bytes": 2246901}

## v2 test: test (60 s)

| model | accuracy | AUC | log loss | Brier | ECE | Brier - prior |
|---|---|---|---|---|---|---|
| ens_v2tc+tfm2 | 0.625 [0.617, 0.634] | 0.664 [0.654, 0.675] | 0.638 [0.633, 0.642] | 0.224 [0.222, 0.226] | 0.099 [0.091, 0.107] | -0.026 [-0.028, -0.024] |
| tfm2 | 0.615 | 0.651 | 0.646 | 0.228 | 0.100 | - |
| v2lgbm | 0.621 | 0.656 | 0.642 | 0.226 | 0.100 | - |
| v2tc | 0.619 [0.610, 0.628] | 0.656 [0.646, 0.667] | 0.641 [0.636, 0.646] | 0.226 [0.223, 0.228] | 0.098 [0.090, 0.106] | -0.024 [-0.027, -0.022] |
| v2tcdeploy | 0.614 [0.605, 0.623] | 0.647 [0.637, 0.657] | 0.648 [0.644, 0.653] | 0.229 [0.227, 0.231] | 0.105 [0.096, 0.113] | -0.021 [-0.023, -0.019] |

## v2 test: T1 (60 s)

| model | accuracy | AUC | log loss | Brier | ECE | Brier - prior |
|---|---|---|---|---|---|---|
| ens_v2tc+tfm2 | 0.545 [0.386, 0.682] | 0.649 [0.345, 0.913] | 0.700 [0.616, 0.787] | 0.254 [0.214, 0.294] | 0.361 [0.260, 0.457] | 0.004 [-0.036, 0.044] |
| tfm2 | 0.432 | 0.533 | 0.750 | 0.276 | 0.360 | - |
| v2lgbm | 0.591 | 0.753 | 0.675 | 0.241 | 0.364 | - |
| v2tc | 0.591 [0.455, 0.727] | 0.788 [0.556, 0.974] | 0.666 [0.582, 0.747] | 0.237 [0.198, 0.275] | 0.362 [0.271, 0.451] | -0.013 [-0.052, 0.025] |
| v2tcdeploy | 0.500 [0.341, 0.636] | 0.722 [0.456, 0.943] | 0.684 [0.618, 0.753] | 0.246 [0.215, 0.279] | 0.364 [0.266, 0.455] | -0.004 [-0.035, 0.029] |

## v2 test: T2 (60 s)

| model | accuracy | AUC | log loss | Brier | ECE | Brier - prior |
|---|---|---|---|---|---|---|
| ens_v2tc+tfm2 | 0.566 [0.481, 0.643] | 0.602 [0.452, 0.753] | 0.685 [0.636, 0.737] | 0.247 [0.225, 0.270] | 0.351 [0.295, 0.412] | -0.003 [-0.025, 0.020] |
| tfm2 | 0.597 | 0.603 | 0.691 | 0.250 | 0.344 | - |
| v2lgbm | 0.574 | 0.611 | 0.679 | 0.244 | 0.344 | - |
| v2tc | 0.519 [0.434, 0.605] | 0.558 [0.410, 0.699] | 0.698 [0.647, 0.751] | 0.253 [0.230, 0.277] | 0.354 [0.293, 0.414] | 0.003 [-0.020, 0.027] |
| v2tcdeploy | 0.558 [0.473, 0.643] | 0.583 [0.440, 0.722] | 0.693 [0.648, 0.739] | 0.251 [0.230, 0.272] | 0.354 [0.291, 0.412] | 0.001 [-0.020, 0.022] |

## v2 test: T3 (60 s)

| model | accuracy | AUC | log loss | Brier | ECE | Brier - prior |
|---|---|---|---|---|---|---|
| ens_v2tc+tfm2 | 0.655 [0.622, 0.687] | 0.703 [0.666, 0.738] | 0.601 [0.570, 0.635] | 0.209 [0.196, 0.222] | 0.036 [0.027, 0.074] | -0.041 [-0.054, -0.028] |
| tfm2 | 0.653 | 0.687 | 0.618 | 0.215 | 0.059 | - |
| v2lgbm | 0.670 | 0.710 | 0.595 | 0.207 | 0.032 | - |
| v2tc | 0.657 [0.624, 0.691] | 0.704 [0.666, 0.739] | 0.601 [0.571, 0.634] | 0.209 [0.196, 0.222] | 0.043 [0.029, 0.080] | -0.041 [-0.054, -0.028] |
| v2tcdeploy | 0.658 [0.626, 0.691] | 0.699 [0.662, 0.736] | 0.599 [0.571, 0.627] | 0.209 [0.197, 0.221] | 0.027 [0.022, 0.066] | -0.041 [-0.053, -0.029] |

## v2 chosen model by cutoff: AUC / Brier

| set | 0 s | 30 s | 60 s | 90 s | 120 s | 180 s | 240 s |
|---|---|---|---|---|---|---|---|
| test | 0.639 / 0.230 | 0.644 / 0.230 | 0.664 / 0.224 | 0.683 / 0.218 | 0.707 / 0.211 | 0.805 / 0.174 | 0.859 / 0.151 |
| T1 | 0.678 / 0.251 | 0.653 / 0.255 | 0.649 / 0.254 | 0.687 / 0.241 | 0.749 / 0.215 | 0.792 / 0.187 | 0.892 / 0.144 |
| T2 | 0.564 / 0.245 | 0.610 / 0.241 | 0.602 / 0.247 | 0.645 / 0.239 | 0.639 / 0.226 | 0.818 / 0.182 | 0.858 / 0.172 |
| T3 | 0.664 / 0.223 | 0.685 / 0.215 | 0.703 / 0.209 | 0.717 / 0.203 | 0.732 / 0.198 | 0.815 / 0.167 | 0.849 / 0.152 |

## Deployed time-conditioned model (v2tcdeploy) on T3, every 15 s: AUC [95% CI]

0 s: 0.653 [0.613, 0.691] | 15 s: 0.659 [0.619, 0.696] | 30 s: 0.675 [0.636, 0.715] | 45 s: 0.689 [0.649, 0.725] | 60 s: 0.699 [0.663, 0.736] | 75 s: 0.703 [0.670, 0.740] | 90 s: 0.714 [0.679, 0.745] | 105 s: 0.723 [0.687, 0.756] | 120 s: 0.724 [0.689, 0.759] | 135 s: 0.742 [0.709, 0.777] | 150 s: 0.753 [0.721, 0.786] | 165 s: 0.766 [0.734, 0.794] | 180 s: 0.791 [0.759, 0.819] | 195 s: 0.802 [0.770, 0.830] | 210 s: 0.812 [0.781, 0.842] | 225 s: 0.818 [0.791, 0.846] | 240 s: 0.820 [0.791, 0.850]

## Deploy files (course/fl/deploy/)

{"card_cost.json": 2447, "course_features.py": 8195, "feat2.py": 8275, "predict.py": 3709, "win_model.joblib": 1960942}

Load: from predict import predict_curve (run inside deploy/); needs numpy, lightgbm, joblib.

## v2 method notes and caveats

- T1-T3 were seen for v1. v2 settings (feature groups, leaves, early stopping, time-conditioned vs per-cutoff, Transformer epoch, ensemble) were chosen on corpus validation only.
- Old pipeline: train.py's own build_models / GridSearchCV(GroupKFold 5, neg_log_loss) on the 129 dev battles, 60 s. The rerun gives RF T1 AUC 0.633 / Brier 0.2317 against 0.618 / 0.232 in artifacts/metrics.json: Brier matches, AUC is off by 0.015. The data, features and seed are unchanged, so this is most likely forest randomness across library versions (scikit-learn 1.9.1 here); 44 battles make AUC jumpy. Scoring T3 with the old pipeline: T3 decks have 8 cards (no tower troop) while the old training decks had 9, which hurts the old deck-size features a little.
- Elixir accounting: KataCR cost table plus 12 newer cards entered by hand (ronin and spirit-empress costs are guesses); regen 1/2.8 s up to 120 s, double to 240 s, triple after; start 5, cap 10; champion abilities cost nothing in this model. "Leaked" = generation lost while at 10.
- Matchup target encoding: smoothed logit win rates of cards (m 50) and card pairs (m 100), 5-fold out-of-fold on the train split; val/test/T sets use the encoder fitted on the full train split.
- Proxies: spell plays at depth >= 0.75 (spell on tower), win-condition plays with no opponent play in the next 5 s (unanswered), elixir committed per lane in the opponent half (pressure) and own half (defence).
- Time-conditioned LightGBM: cutoff is a feature; each train battle contributes 4 random cutoffs from 0, 15, ..., 240 s (both perspectives). Early stopping on val rows at all 17 cutoffs.
- Transformer v2: up to 30 epochs with early stopping (patience 4) on val log loss at 60 s, random cutoff on the 15 s grid up to 240 s, 224 events max. Training on cutoff 0 serves as the deck-only input. No separate deck-only auxiliary head was built. The ensemble is a fixed 50/50 average of the best LightGBM and the Transformer.
- The deployable model is the time-conditioned LightGBM with the lowest mean val log loss whose lzma model string is under 4.8 MB. deploy/predict.py reproduces the server predictions exactly; checked on T1 at 60 s.

## Paired bootstrap at 60 s: deployed LightGBM (deploy/win_model.joblib) minus old RF

results.json key: paired_deployed_lgbm60_minus_old_rf. Battle-level, 5000 resamples; negative Brier = deployed model better.

| set | n | AUC diff [95% CI] | Brier diff [95% CI] |
|---|---|---|---|
| T1 | 44 | 0.089 [-0.081, 0.246] | 0.014 [-0.033, 0.062] |
| T3 | 789 | 0.153 [0.110, 0.195] | -0.059 [-0.075, -0.044] |
