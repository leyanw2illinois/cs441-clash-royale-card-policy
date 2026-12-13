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
