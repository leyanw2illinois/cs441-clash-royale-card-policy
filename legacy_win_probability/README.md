# Clash Royale Early Win Probability

CS 441 Fall 2026 final-project proof of concept. The application predicts which
side will win from the two decks and the card-placement events observed during
the first 60 seconds of a Clash Royale replay.

## Why this satisfies the project specification

- **Application:** a replay analyst for players, coaches, and spectators.
- **ML formulation:** binary win prediction from deck and early event features.
- **Baseline and proposed models:** majority prior, logistic regression, and a
  random forest using deck, card-use, tempo, lane, and deployment-depth features.
- **Quantitative evaluation:** grouped cross-validation and a frozen,
  self-collected final-test batch (`ranked_top_part02.json`).
- **Leakage control:** both player perspectives from a battle always stay in the
  same fold; final metrics use one reconciled prediction per battle.
- **Statistical comparison:** paired battle-level bootstrap confidence interval
  for the Brier-score difference.
- **Application:** a Streamlit UI that supports bundled or uploaded replay JSON.
- **Second model (default in the app):** a time-conditioned LightGBM trained on a
  third-party public replay corpus (FirstLight) and evaluated only on
  self-collected battles; it draws a win-probability curve from 0 to 240 s.
  See [FirstLight model](#firstlight-model-third-party-training-data).

The course specification requires that the final evaluation use data collected
by the student. Do not replace the frozen test file with a benchmark ML dataset.
Record the collection date/method in the final report and preserve the file
unchanged after model development begins.

## Run locally

Use Python 3.11. Keep the virtual environment outside a synced Google Drive
folder when possible.

```bash
python3.11 -m venv /tmp/cs441-cr-venv
source /tmp/cs441-cr-venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
python train.py
streamlit run app.py
```

`requirements.txt` pins `scikit-learn==1.6.1` (the version that pickled
`artifacts/model.joblib`) and `lightgbm==4.7.0`. On macOS LightGBM also needs the
OpenMP runtime (`brew install libomp`, or `conda install -c conda-forge
llvm-openmp` inside a conda environment). If LightGBM cannot be loaded, the app
falls back to the baseline model and shows a warning.

Generated evaluation files are written to `artifacts/`:

- `metrics.json`
- `test_predictions.csv`
- `model_comparison.png`
- `feature_importance.csv`
- `feature_importance.png`
- `model.joblib` (small trained artifact used by the deployed app)

The FirstLight model is not produced by `train.py`; it was trained separately
and is checked in as:

- `win_model_fl.joblib` (1.96 MB; loaded by `src/fl/predict.py`)
- `fl/RESULTS_A.md`, `fl/results.json`, `fl/old_vs_new.json`, `fl/notes_A.md`
  (full training and evaluation write-up)

## Deploy

### Streamlit Community Cloud

1. Train once locally and inspect `artifacts/metrics.json`.
2. Push this directory to a GitHub repository. Include the JSON data and the
   non-model artifacts; `model.joblib` is intentionally ignored.
3. In Streamlit Community Cloud, choose the repository, branch, and `app.py`.
4. Use Python 3.11. The cloud build installs `requirements.txt`.
5. Commit the reviewed `artifacts/model.joblib` together with the code. It is
   about 2.2 MB, so the app starts immediately without training on first load.

### Docker-compatible host

```bash
docker build -t clash-royale-win-probability .
docker run --rm -p 8501:8501 clash-royale-win-probability
```

Open <http://localhost:8501>.

## Data protocol

| Role | Files |
|---|---|
| Development/model selection | `grand_C8PCCURPJ_part01.json`, `ranked_top_part01.json`, `royaleapi_replays_C8PCCURPJ.json`, `royaleapi_replays_UR9QUY0YQ_hog_wins.json` |
| Frozen final test | `ranked_top_part02.json` |
| FirstLight training only (third-party) | Hugging Face `VanguardX101/IL_Replay`, revision `059d43a02138a34b1b3009cc2acc7630fb99a638` |
| FirstLight extra test (T3, self-collected) | 789 RoyaleAPI replays of top Hog 2.6 players collected for `event_policy/` |

CSV exports are retained for inspection but training reads the JSON files. The
raw scraper is included as provenance. Never tune hyperparameters after looking
at final-test results; collect a new held-out batch if additional iteration is
needed.

Before making the repository public, review the replay files for player names
and tags and confirm that publishing them is acceptable. The report template
allows a description of confidential data instead of a public raw-data link.

## FirstLight model (third-party training data)

**Data.** The second model is trained only on the public FirstLight replay
corpus, Hugging Face dataset `VanguardX101/IL_Replay`, pinned to revision
`059d43a02138a34b1b3009cc2acc7630fb99a638` (252,238 replays; 674 draws dropped;
split 90/5/5 into train/validation/test by battle). This is third-party data
used for training and model selection only. **All final evaluation is on
self-collected battles:** T1 = the frozen 44-battle course test
(`ranked_top_part02.json`) and T3 = 789 self-collected battles of top Hog 2.6
players. Our battles were checked against the corpus by content (sorted list of
tick and card): none matched (0 of 789 T3 battles and 0 of the 181 battles in
the raw course files, of which the pipeline uses 173).

**Method.** Corpus battles are converted to the course battle format and passed
through the unchanged `src/features.py` features, plus elixir accounting, deck
summaries, smoothed card and card-pair matchup win rates (fitted out of fold on
the training split) and simple pressure proxies. One LightGBM model takes the
cutoff time as a feature and was trained on cutoffs 0, 15, ..., 240 s. As in the
course pipeline, each battle is scored from both perspectives and reconciled to
one probability. All settings were chosen on corpus validation log loss.
Self-collected replays are rotated into the training frame when the team's
median play is on the lower half of the board (`src/fl/predict.py`).

**Old vs new at 60 s** (95% battle-level bootstrap intervals; the old random
forest is the `train.py` model rerun on the same 129 development battles):

| Model | T1 ROC AUC | T1 Brier | T3 ROC AUC | T3 Brier |
|---|---:|---:|---:|---:|
| Old random forest (129 battles) | 0.633 | 0.232 | 0.547 | 0.268 |
| FirstLight best (LightGBM + Transformer average) | 0.649 [0.345, 0.913] | 0.254 [0.214, 0.294] | 0.703 [0.666, 0.738] | 0.209 [0.196, 0.222] |
| FirstLight deployed (time-conditioned LightGBM) | 0.722 [0.456, 0.943] | 0.246 [0.215, 0.279] | 0.699 [0.662, 0.736] | 0.209 [0.197, 0.221] |

Paired difference against the old random forest (5,000 battle-level
resamples; the deployed model is the one the app runs):

| Comparison | Test set | n | ROC AUC difference | Brier difference (negative = new better) |
|---|---|---:|---:|---:|
| **Deployed LightGBM − old forest** | T1 | 44 | +0.089 [−0.081, 0.246] | +0.014 [−0.033, 0.062] |
| **Deployed LightGBM − old forest** | T3 | 789 | +0.153 [0.110, 0.195] | −0.059 [−0.075, −0.044] |
| Best (ensemble) − old forest, secondary | T1 | 44 | +0.015 [−0.215, 0.228] | +0.022 [−0.028, 0.075] |
| Best (ensemble) − old forest, secondary | T3 | 789 | +0.156 [0.111, 0.200] | −0.059 [−0.075, −0.044] |

**Win probability over time** (deployed model on T3, ROC AUC [95% CI]):

| 0 s | 30 s | 60 s | 90 s | 120 s | 180 s | 240 s |
|---:|---:|---:|---:|---:|---:|---:|
| 0.653 [0.613, 0.691] | 0.675 [0.636, 0.715] | 0.699 [0.663, 0.736] | 0.714 [0.679, 0.745] | 0.724 [0.689, 0.759] | 0.791 [0.759, 0.819] | 0.820 [0.791, 0.850] |

**Limitations.**

- T1 is too small to show a difference: with 44 battles (7 opponent wins) the
  AUC interval is about ±0.2 wide, and on T1 the new model's Brier score is
  slightly worse than the old forest's (not significant).
- T3 is all top Hog 2.6 players, one deck and one skill level; the T3 gain may
  not carry over to other decks or ladder ranges.
- T1 and T3 were scored once for a first version (v1) before the deployed
  version (v2) was built. No v2 choice used test numbers; every v2 setting was
  chosen on corpus validation only.
- The model is perspective-symmetric, so it cannot use the fact that the
  tracked player usually wins (84% team-side wins in T1); calibration error on
  T1 is therefore high.
- The app ships only the LightGBM. The LightGBM + Transformer average is
  shown as a secondary row; on T3 it scores within 0.004 AUC of the LightGBM.

## Required submission items still owned by the student

- Enter group names, NetIDs, and contribution statements.
- Verify and document that the frozen test batch was collected by the group.
- Add public code/data links after publishing the repository.
- Record a 5–6 minute video and create the slides yourself. The assignment
  explicitly prohibits AI-generated video or slides.
- Submit the report and video link once per group on Gradescope by the official
  deadline.
