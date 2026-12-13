# Clash Royale card-playing policy (CS 441 FA26 final project)

Leyan Wang (leyanw2), solo project.

The project is a model that plays one Clash Royale deck (Hog Rider 2.6). At every moment it
decides three things: whether to play now, which of the four cards in hand to play, and where
to place it on the 18 x 32 arena grid. The model is an event-sequence Transformer trained by
imitation on replays of top-ladder players. The report also tests how far imitation goes as
playing strength, on a real phone and in a simulator.

This repository holds the code, the self-collected data, the trained models and the result
files behind the tables of the report.

## Where things are

| Folder | What it holds |
|---|---|
| `event_policy/` | **The submitted model.** Data loading, the event Transformer, baselines, training, evaluation, the final test. `RESULTS.md` is the full experiment log (mostly in Chinese; the later sections are in English). |
| `event_policy/data/` | Self-collected replay data: `raw/` is the development set, `fresh/` is the final test set. See [DATA.md](DATA.md). |
| `event_policy/frozen/` | The two models of the final pipeline, frozen before the final test, with the freeze record `FROZEN.md`. |
| `event_policy/out/` | Result files (`*.json`, `*.log`) and four more checkpoints (see below). |
| `data_collection/` | The browser userscript that extracts the plays of every replay from a player's battle history on RoyaleAPI. |
| `simulator/` | Playing-strength experiments in the crforge simulator: tuning, self-imitation, rollout search and its distillation, the FirstLight adapter, the fusion experiment. Simulator only. |
| `phone/` | Running the policy on a real iPhone in the training camp (screen capture, tap control, safety gates, analysis scripts). |
| `detector/` | Evaluation and fine-tuning scripts for the third-party unit detector (KataCR). |
| `server_setup/` | Scripts for the earlier video-based pipeline (KataCR / StARformer reproduction) that this project replaced. |
| `demo_video/` | Code that renders the model's predictions as a heatmap overlay on a screen recording or on a simulator game. |
| `legacy_win_probability/` | An early proof of concept (win probability from the first 60 s, Streamlit app). Not part of the submitted report; code only. |
| `third_party_licenses/` | Licence texts of the third-party projects whose files are modified here. |

## Report tables and the files behind them

All paths are relative to `event_policy/` unless they start with `simulator/`.

| Report | Code | Result files |
|---|---|---|
| Table 1, baselines vs event Transformer (5-fold CV, player-held-out) | `train.py`, `baselines.py`, `gbm_worker.py`, `compare.py` | `out/main_cv.json`, `out/main_byplayer.json`, `out/baselines.json` |
| Table 2, ablations (fold 0 of the 5-fold split) | `train.py` (ablation switches), `run_abl.sh` | `out/f0_e30.json` (full model on fold 0), `out/abl_noopp_f0.json`, `out/abl_indep_f0.json`, `out/abl_hogonly_f0.json` |
| Table 3, final test on 284 battles collected after the freeze | `eval_fresh.py`, `joint_eval.py`, `train_big.py`, `train_t.py` | `out/fresh_final_*.json` (final model), `out/fresh_old_*.json` (small model, own data only), `out/FROZEN.txt` |
| Table 4, timing AUC | `timing.py`, `tdata.py`, `kin.py`, `train_t.py`, `compare_t.py`, `summ_t.py` | `out/t_base_*.json`, `out/t_cv_*.json`, `out/t_pre_*.json` |
| Perception cost on my 8 recorded games | `user8.py`, `eval_noise.py`, `eval_perception_gap.py`, `noisy.py` | `out/user8_frozen.json` (final model; the numbers quoted in the report), `out/perception_gap_v1.json` (small model `final_v1.pt`), `out/noise_*.json` |
| Table 5, strength against FirstLight in the simulator | `simulator/fl_adapter/` (FirstLight seated in crforge, exhibition games), `simulator/tuning/rs_*.py` and `rs2_*.py` (rollout search), `simulator/tuning/xi_*.py` (distillation of the search) | `simulator/tuning/results_snapshot/flrank/existing_records.txt` (win / loss counts of the exhibition games), `RESULTS.md` sections 3.30, 3.34 and 3.41 (exhibition games and the pre-registered fresh-seed mirror test), `simulator/tuning/out/xi/full/summary.md` (distillation gate) |
| Table 6, fusion with FirstLight's Hog specialist | `simulator/tuning/hyb_run.py`, `hyb_harness.py`, `hyb_report.py`, `hyb_queue.sh` | `simulator/tuning/results_snapshot/hyb/hyb_summary.txt` (the report's G is `mean G` there: tower-HP difference / 1000 + 2 × crown difference), and the rule fixed before any game: `.../hyb/unpack/out/hyb/mode_rule.txt` |
| Phone result (111 of 111 plays executed, games lost) | `phone/ios/` | described in `RESULTS.md`, sections 3.13 to 3.17 |

`RESULTS.md` gives, for every number in the report, the section where it was measured, the
seeds and the caveats. `simulator/tuning/RESULTS*.md` and `simulator/fl_adapter/NOTES*.md` are
the simulator logs.

## Models in this repository

| File | Role | Size |
|---|---|---|
| `event_policy/frozen/pre_v3.pt` | Final card and placement model (public pretraining, zero-shot), 4.83 M parameters | 19 MB |
| `event_policy/frozen/t_pre_bin_kin_init.pt` | Final timing model | 20 MB |
| `event_policy/out/old_card_all.pt`, `t_old_all.pt` | Small model trained on self-collected data only (left column of Table 3) | 4 MB each |
| `event_policy/out/final_v1.pt` | Small card and placement model trained on all development data | 4 MB |
| `event_policy/out/xi_r1.pt` | Card and placement model after search distillation (Tables 5 and 6) | 19 MB |

The SHA-256 values of the four frozen files are in `event_policy/frozen/FROZEN.md` and
`event_policy/out/FROZEN.txt`.

## Running it

Python 3.11 or later, PyTorch 2.x. `pip install -r requirements.txt`.

Development set, on a laptop (the small model):

```bash
cd event_policy
python train.py --name main_cv                     # 5-fold cross-validation by battle
python train.py --name main_byplayer --by player   # player-held-out split
python baselines.py --gbm                          # random, prior, linear, gradient-boosted trees
python compare.py main_cv base_gbm__card_situation_hist   # paired bootstrap by battle
python timing.py --name timing_f0 --fold-list 0 --epochs 4
```

The final model was pretrained on a GPU server on the public corpus (`prep_big.py`,
`train_big.py`, `tdata.py`, `train_t.py`; the `run_*.sh` files are the exact commands). The
corpus is not copied here; see [DATA.md](DATA.md) for where to get it. The final test is
`eval_fresh.py` followed by `joint_eval.py`.

The scripts were run from two places, so some of them contain absolute paths of my laptop
(`/Volumes/...`, `/Users/...`) or of the server (`/home/leyanw2/katacr-reproduction/...`).
The server layout was `katacr-reproduction/event_policy` and `katacr-reproduction/sim/tuning`;
here these are `event_policy/` and `simulator/tuning/`.

The simulator scripts need crforge and, for the FirstLight opponents, FirstLight's code and
checkpoints. Neither is included (see below); `simulator/NOTES.md`, `simulator/build.sh` and
`simulator/env.sh` record how the simulator was built.

## What is not in this repository

- The public training corpora (linked in [DATA.md](DATA.md)) and the caches built from them.
- crforge itself, its game-data tables and its cache.
- FirstLight's source code and checkpoints.
- KataCR's source code and detector weights.
- Screen recordings, rendered videos and phone logs (large; some contain other players' names).
- Intermediate checkpoints of the simulator experiments.

## Third-party code and resources

- **KataCR** (github.com/wty-yy/KataCR, MIT): the unit detector and the earlier StARformer
  pipeline. `phone/katacr/` holds my replacement input/output modules that are copied over a
  KataCR checkout by `phone/apply_patch.py`, and `server_setup/` holds my wrappers around
  KataCR's training loop (they import KataCR and leave it untouched). Licence: `third_party_licenses/KataCR-LICENSE-MIT.txt`.
- **crforge** (github.com/voonhous/crforge, Apache-2.0): the Clash Royale simulator. The two
  Java files in `simulator/crforge_patches/` are crforge source files that I modified (deck
  shuffling and ladder match set-up); they keep their original header. Licence and notice:
  `third_party_licenses/crforge-LICENSE-Apache-2.0.txt`, `crforge-NOTICE.txt`. The simulator
  was used at commit `a8faf6fe`.
- **FirstLight_CR** (github.com/Jaasssoooonnnnn/FirstLight_CR, Apache-2.0): the strong public
  bot used as an opponent, and its Hog 2.6 specialist checkpoint used unchanged in the fusion
  experiment. I trained none of it. `simulator/fl_adapter/` is my adapter that seats its
  network in crforge; it imports FirstLight's code and does not copy it.
- **Datasets**: Cochon123/clash-royale-replays and VanguardX101/IL_Replay on Hugging Face;
  RoyaleAPI as the source of the self-collected replays.
- PyTorch, LightGBM, NumPy, pandas, pyarrow.
- Clash Royale, its footage and its assets belong to Supercell. This is a fan project for a
  course and is not affiliated with Supercell.

## Licence

My own code in this repository is released under the MIT licence (`LICENSE`). It does not
cover the third-party files listed above, which keep their own licences
(`third_party_licenses/`), the replay data in `event_policy/data/`, or anything belonging to
Supercell.
