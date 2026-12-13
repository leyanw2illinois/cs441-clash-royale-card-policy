# Hero-ability data: cache/abl_hf.npz (agent B, 2026-12-07)

Built by abl_prep.py from data/hf_firstlight (FirstLight only, CPU). Numbers: cache/abl_hf.stats.json, log: logs/abl_prep.log.
Additive: fl_hf.npz and the other caches are unchanged.

## Rows
- One row per decision of every FirstLight side whose deck holds at least one "-hero" card (sides without a hero are only in fl_hf.npz).
- A decision is either (a) an own card play, defined exactly as in fl_prep.py/data.decisions_of (from play 5 on, hand known from the cycle), or (b) an own **hero ability activation** at a moment when the hand is known (same condition).
- Rows are grouped by battle and side, in time order. Shards are processed in order, so the build is deterministic.
- Train/dev split: same as fl_prep.py/fl_train.py, **val = battle_hash % 50 == 0** (battle_hash = crc32(replay_tag) & 0x7FFFFFFF).

## Arrays (n = rows, K = 40 history slots, right-aligned, most recent last)
Same names, dtypes and meaning as fl_hf.npz (data.DTYPES, vocabulary cache/vocab.json):
h_card, h_who, h_var, h_age, h_x, h_y, h_rank (n,K) int; h_agef (n,K) f16; hand (n,4) i16; hand_var (n,4) i8; next (n,) i16;
ctx (n,12) f32; label (n,) i8; x, y (n,) i8; hog (n,) bool; battle_hash (n,) i32.

New arrays:
| name | shape, dtype | meaning |
|---|---|---|
| h_abl | (n,K) i8 | 1 = this history token is a hero ability activation |
| abl_hero | (n,) i16 | label 4 rows: vocab id of the hero's base card (e.g. "berserker"), else 0 |
| abl_amb | (n,) i8 | 1 = ability source was ambiguous (see below) |
| heroes | (n,2) i16 | vocab ids of the own deck's hero cards (base name), 0 = none |
| hero_n | (n,2) i16 | times that hero was deployed by this side before this row |
| hero_dt | (n,2) f32 | seconds since that hero's last deployment, -1 = never deployed |
| side | (n,) i8 | 0 = replay "team", 1 = "opponent" |
| won | (n,) i8 | 1 = this side won, 0 = lost, -1 = draw |
| t_tick | (n,) i32 | 20 Hz tick of the decision |
| ev_index | (n,) i32 | ability rows: event_index in the actions parquet, else -1 |
| fl_row | (n,) i32 | row of fl_hf.npz with the same play decision; -1 = ability row or not found; -2 = duplicate key in fl_hf |

## Ability encoding
- **Target:** label = 4 means "fire the ability of hero abl_hero now". Labels 0-3 are the hand slot of the played card, as in fl_hf. On ability rows x = y = -1, because FirstLight records no position for activations. Skip the placement loss there.
- **History token:** h_card = hero base card id; h_who = 1 own / 2 opponent; h_abl = 1; h_var = 0; h_x = h_y = 0 (pad, no position). h_age, h_agef and h_rank are computed as for plays (h_rank counts ability tokens too).
- **Context:** abilities do not change the elixir estimate (their cost is not in data.COST), dt_own/dt_opp or n_own/n_opp, and they do not affect the card cycle.
- **Play rows** therefore equal their fl_hf twins in hand, next, label, x, y and ctx. Only the history differs, because ability tokens take slots in the 40-token window.
- **Source:** FirstLight activations have no card key, only ability_source_candidates. These are filtered to the side's deck, then to cards already deployed by that side. If 2 are still left, the most recently deployed one is chosen (abl_amb = 1). If none is deployed but the deck has exactly 1 candidate, that one is used. Activations that resolve to a champion (golden-knight, skeleton-king, mighty-miner, monk, archer-queen, little-prince, goblinstein, boss-bandit ...) are dropped: they are neither targets nor history tokens.
- **form_at_play** is "unknown" throughout FirstLight, so there is no information on which deployment of the hero fired.

## Join with fl_hf.npz
- fl_row was matched on (battle_hash, tick from ctx[:,0]*300*20, label, x, y, hand).
- To train on everything: take fl_hf rows NOT in abl (keep = ones(len(fl)); keep[fl_row[fl_row >= 0]] = False) plus all abl rows.
- Then non-hero sides come from fl_hf and hero sides from abl, with abilities in their history.
- For rows from fl_hf, set h_abl = 0 and label 4 never occurs.
- The model needs an ability logit, for example an extra score per hero in heroes, masked by hero_n > 0, and an h_abl embedding. EventPolicy has neither.
