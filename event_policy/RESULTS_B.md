# RESULTS_B: does the FirstLight corpus improve on pre_v3? (agent B, 2026-12-06)

Hardware note: the GPU visible to this session is an A100 MIG slice "2g.20gb" (20.9 GB, about 2/7 of an A100), not a full A100.
Measured: d=256/5 layers 0.116 s/step, d=384/6 layers 0.204 s/step at batch 1024; batch 2048 takes exactly 2x as long (the slice is compute-bound).

## 1. Conversion (fl_prep.py -> cache/fl_hf.npz, stats in cache/fl_hf.stats.json)
- Source: data/hf_firstlight replays + actions parquet (52 + 52 shards, aligned by shard). All 252,238 replays are 1v1 (pathOfLegend/Ranked 82 %, the rest friendly, challenges, tournaments, river race), so no mode filter was applied.
- Real decks are taken from the replay payload (cochon only knows the cards played), so a side is usable whenever its deck has 8 distinct non-tower cards. Only play_card events are used (854,195 activate_ability events dropped, as in the own-data pipeline). native_x/native_y and replay_tick_20hz go through the unchanged data.py path (side_view, decisions_of, tensorize).
- Result: 252,197 battles with plays, 250,873 used (2,350 unusable sides), **14,968,382 decisions** (cochon: 2.6 M), **692,564 Hog 2.6 decisions = 4.6 %** (cochon 2.9 %), 14,260 Hog 2.6 sides. About 60 decisions per battle vs about 41 in cochon (because of the real decks).
- Vocabulary: cache/vocab.json from pre_v3, unchanged. **No FirstLight deck card is outside it** (0 unknown cards).
- Held-out: battle_hash % 50 == 0, as in train_big.py: 301,917 FirstLight decisions (13,490 Hog 2.6). The cochon held-out stays the same 1,502 Hog 2.6 decisions as pre_v3.
- Sanity check (fl_check.py): pre_v3 on 30k FirstLight decisions (all decks) scores card 61.9 / pos 51.6 / both 32.8 vs 62.9 / 52.8 / 34.4 on the cochon held-out, so features and coordinates are consistent.
- Evolution/hero: FirstLight form_at_play is "unknown" for every play, and action card keys never carry -ev1/-hero suffixes. The only evolution/hero information is the deck slot (e.g. elite-barbarians-ev1), which lands in hand_var. 86 % of FirstLight decisions have such a card in hand. Our own data/raw records evolution the same way (deck suffixes only), so run (d) is consistent with the own data.

## 2. Runs (fl_train.py: train_big.py recipe, d=256/5 layers, batch 1024, lr 6e-4 OneCycle, Hog 2.6 share 10 %, AMP, mirror aug.)
Checkpoint = best pooled held-out card-and-within-1 (cochon + FirstLight held-out Hog 2.6, 14,992 decisions), evaluated every 1,000 steps. Own data is never used for training or selection. Zero-shot evaluation on own.npz Hog 2.6 (20,679 decisions, 483 battles) exactly as pre_v3 (vars zeroed except fl_d).

| run | training data | steps | sel. step | held-out cochon card / both | held-out FL card / both |
|---|---|---|---|---|---|
| pre_v3 (RESULTS.md 3.6) | cochon | 8k | 8k | 66.4 / 35.4 | (round 2: fl2_ho.log) |
| fl_a | FirstLight | 8k | 8k | 67.2 / 34.2 | 66.9 / 36.5 |
| fl_b | cochon + FL | 8k | 7k | 66.3 / 34.8 | 66.5 / 36.3 |
| fl_b16 | cochon + FL | 16k | 16k | 67.9 / 35.7 | 68.1 / 38.7 |
| fl_d | cochon + FL, evolution/hero flags on | 8k | 8k | 67.0 / 34.8 | 66.7 / 36.7 |
| fl_c | cochon + FL, d=384, 6 layers | 8k | 8k | 67.5 / 35.6 | 67.5 / 38.2 |

Pooled held-out curves (card top-1 / both, every 1k steps) are in out/fl_*_curve.json. Summary (both, %):
- fl_a: 27.4 30.0 32.5 34.4 35.1 35.8 36.1 36.3
- fl_b: 27.2 29.5 32.6 34.0 35.3 35.6 36.2 36.0
- fl_b16: 26.4 29.1 31.7 33.9 34.7 35.5 35.9 36.3 36.7 37.4 37.8 38.0 38.2 38.3 38.4 38.4 (flat for the last 3k steps)
- fl_c: 28.6 32.3 34.4 35.6 36.5 37.1 37.9 37.9
All curves still rise at 8k. That is what justified the 16k run (selection between fl_b and fl_b16 uses held-out data only: fl_b16 wins clearly).

## 3. Zero-shot on own dev set and paired differences vs pre_v3 (compare.py, battle bootstrap, 4,000 draws)

| run | card top-1 | pos within 1 (given card) | both | diff card | diff pos | diff both |
|---|---|---|---|---|---|---|
| pre_v3 | 65.0 [64.1, 65.7] | 55.6 [54.7, 56.5] | 36.7 [35.9, 37.5] | | | |
| fl_a | 64.6 [63.8, 65.4] | 54.8 [54.0, 55.6] | 35.6 [34.8, 36.5] | -0.4 [-0.9, +0.2] | -0.8 [-1.3, -0.2] | -1.0 [-1.7, -0.4] |
| fl_b | 64.8 [64.0, 65.6] | 55.9 [55.1, 56.7] | 36.8 [36.0, 37.6] | -0.1 [-0.6, +0.4] | +0.3 [-0.2, +0.8] | +0.1 [-0.4, +0.6] |
| **fl_b16** | **65.9** [65.1, 66.6] | **56.9** [56.1, 57.7] | **38.0** [37.2, 38.8] | +0.9 [+0.4, +1.4] | +1.3 [+0.8, +1.8] | **+1.3 [+0.7, +1.8]** |
| fl_d | 65.2 [64.5, 66.0] | 56.1 [55.2, 56.9] | 36.8 [36.0, 37.6] | +0.3 [-0.2, +0.8] | +0.5 [-0.0, +0.9] | +0.1 [-0.4, +0.7] |
| fl_c | 65.6 [64.8, 66.3] | 57.0 [56.2, 57.8] | 37.7 [36.9, 38.5] | +0.6 [+0.1, +1.1] | +1.4 [+0.9, +1.9] | +1.1 [+0.5, +1.6] |

Pairs among the new runs (A - B, points, 95 % interval):
- fl_b - fl_a: card +0.2 [-0.2, +0.6], pos +1.1 [+0.7, +1.5], both +1.1 [+0.7, +1.6]. Cochon still adds something on top of FirstLight.
- fl_b16 - fl_b: card +1.1 [+0.7, +1.4], pos +1.0 [+0.6, +1.4], both +1.2 [+0.8, +1.6]. More steps help.
- fl_c - fl_b: card +0.7 [+0.3, +1.1], pos +1.1 [+0.7, +1.5], both +1.0 [+0.5, +1.4]. A bigger model helps at equal steps.
- fl_d - fl_b: card +0.4 [+0.0, +0.8] (p = 0.049), pos +0.2 [-0.2, +0.5], both +0.0 [-0.4, +0.4]. The flags make no real difference.

Reading: at pre_v3's budget (8k steps x 1024), FirstLight alone is slightly worse than cochon and cochon + FL is equal. The extra data only pays off with more compute (16k steps, or a larger model): +1.1 to +1.3 points on both. The 8k recipe was tuned for a 2.6 M-decision corpus and is under-trained for 17 M.

## 4. Round 2 plan (superseded, see section 6)
- fl2_c32: d=384/6 layers, cochon + FL, 32k steps, batch 1024 (a bigger batch gives no speed-up on this compute-bound slice), AMP, eval every 2k steps.
- fl2_win: fl_b16's recipe (small model, 16k steps, cochon + FL) trained only on decisions of the side that won (cochon has team/opponent crowns too). Dev agreement is split by winner/loser decisions in data/raw (fl2_split.py), and corpus held-out by winner/loser (fl2_ho.py).
- fl2_b32 (small model, 32k steps) runs after ALL_DONE_B2 (marker B32_DONE), because it does not fit in the 2.5 h budget.

## 5. Not done / caveats
- Only one seed per configuration. Seed-to-seed spread was not measured. Differences of about 0.5 points between runs should be read with that in mind (the intervals cover the evaluation sample, not training noise).
- pre_v3 was trained on an H200. Its FirstLight held-out scores are computed in round 2 (fl2_ho.log).
- The held-out set is selected and reported on the same split (no third split). With 8-16 checkpoints the selection bias is small, but held-out numbers are slightly optimistic.
- Round-1 checkpoints out/fl_*.pt hold {state, vocab, args, best_step, curve} (a superset of pre_v3's {state, vocab, args}). Round-2 checkpoints hold exactly {state, vocab, args}. fl_d.pt expects the variant flags on (args.keep_var = True). The other checkpoints expect them zeroed, as pre_v3 does.
- data/fresh and frozen/ were not touched. No finetuning on own data was tried (RESULTS.md 3.6 found no gain for pre_v3).
- Files: fl_prep.py, fl_train.py, fl_check.py, fl_summ.py, run_fl_b.sh; logs/fl_*.log, logs/fl_compare.log; out/fl_*_zeroshot.{json,npz}, out/fl_*_curve.json, out/fl_*.pt; cache/fl_hf.npz (+ .stats.json).

## 6. Round 2 (final, 2026-12-06 12:35 UTC). Supersedes the plan in section 4.

**Stopped runs.** A simulator test (run by another agent) found that fl_b16 and fl_c win no more games than pre_v3 (1000 paired games each, vs two opponents). The 32k runs were also slowing the simulator on the shared 20 GB slice. So the chain run_fl2_b.sh was killed at 12:33 UTC on the coordinator's instruction:
- fl2_c32 (d=384/6 layers, 32k steps) was stopped at about step 2,400 of 32,000. Its last logged evaluation is step 2000 (891 s). No checkpoint or zero-shot file was written. The partial log is logs/fl2_c32.log.
- fl2_b32 never started. fl2_ho.py (held-out split for all checkpoints) was not run.
- Kept: cache/fl2_hf.npz (FirstLight cache, same rows as fl_hf.npz plus a per-decision won flag), cache/fl2_hf_won.npy (won flag for cochon hf.npz, row alignment verified: 2,621,452 rows, label/x/y identical; winners 50.9 %, draws 0.01 %).

**fl2_win**: fl_b16's recipe (small model, 16k steps, cochon + FirstLight, Hog 2.6 share 10 %, flags off), trained only on decisions of the side that won (cochon has crowns too). 8.8 M training rows. Selected step 15000 on pooled held-out (all sides): pooled held-out card 68.0 / both 38.7 (fl_b16: 68.1 / 38.4 at 16k). Held-out by side, card / both: cochon winners 67.7 / 39.5, losers 70.0 / 33.2; FirstLight winners 68.4 / 39.6, losers 67.4 / 37.9. fl_b16 was not evaluated split by side on held-out.

Zero-shot on the own dev set (20,679 Hog 2.6 decisions, 483 battles): card 65.8, pos 57.0, both 38.0.
- fl2_win - fl_b16: card -0.0 [-0.4, +0.3], pos +0.0 [-0.4, +0.4], both -0.0 [-0.4, +0.4]. No difference overall.
- fl2_win - pre_v3: card +0.9 [+0.4, +1.4], pos +1.3 [+0.8, +1.9], both +1.3 [+0.7, +1.8].

**Winners vs losers in our own data** (fl2_split.py; the side of each own decision won if its crowns exceeded the other side's; 13,631 decisions by winners, 7,048 by losers; out/fl2_split.json):

| model | card W / L | pos W / L | both W / L |
|---|---|---|---|
| pre_v3 | 64.8 / 65.3 | 56.3 / 54.2 | 37.0 / 36.0 |
| fl_b16 | 65.7 / 66.3 | 57.8 / 55.2 | 38.5 / 37.1 |
| fl2_win | 65.7 / 66.1 | 58.2 / 54.6 | 38.8 / 36.5 |

Paired fl2_win - fl_b16 (battle bootstrap, 95 % interval):
- Winners: card +0.0 [-0.4, +0.5], pos +0.4 [-0.1, +0.8], both +0.3 [-0.2, +0.8].
- Losers: card -0.2 [-0.8, +0.4], pos -0.6 [-1.3, +0.1], both -0.7 [-1.4, 0.0].
- Winners minus losers (difference of differences): card +0.2 [-0.5, +1.0], pos +1.0 [+0.1, +1.8], both +1.0 [+0.1, +1.8].

Answer: the winners-only model does not agree measurably more with winners (+0.3, interval includes 0). It agrees slightly less with losers (-0.7), so the winner/loser gap widens by about 1 point. The effect is in placement, not card choice, and it is small (one seed, borderline intervals). Overall agreement is unchanged.

Files: fl2_prep.py, fl2_won_hf.py, fl2_train.py, fl2_split.py, fl2_ho.py (not run), run_fl2_b.sh; logs/fl2_*.log; out/fl2_win.pt ({state, vocab, args}, same as pre_v3), out/fl2_win_zeroshot.{json,npz}, out/fl2_win_curve.json, out/fl2_split.json.
