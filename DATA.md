# Data

## Self-collected data (in this repository)

| Set | Files | Battles | Use |
|---|---|---|---|
| Development | `event_policy/data/raw/*.json` (6 files) | 657 rows, 537 distinct battles in the files; 505 of them have play events (the report's count) and 483 of those yield Hog Rider 2.6 decisions (20,679 decisions), the set every development metric is computed on | 5-fold cross-validation by battle, player-held-out split, ablations |
| Final test | `event_policy/data/fresh/hog26_fresh_20261113.json` | 284 battles (14,556 decisions, 119,101 half-second timing steps) | Evaluated once, after the models and thresholds were frozen |

How it was collected. Replays cannot be downloaded, so the userscript
`data_collection/royaleapi_history_scraper.user.js` walks through the battle history of top
Hog Rider 2.6 players on RoyaleAPI and extracts every play of every replay. The battles of
the final test set were played between 2026-11-09 02:56 and 2026-11-13 19:15 UTC; every one
is later than the last development battle (2026-11-09 01:42 UTC). Their replay contents were
scraped only after the freeze of 2026-11-13 20:00 UTC (`event_policy/frozen/FROZEN.md`).
Player display names were removed from the published copies (see below), so the SHA-256 of
the published final test file is `174dbbb73aaabf05c4588372b5a8a51d3afea4218de8eb387d0fb14e21e4664b`.
The value in `FROZEN.md` (`3cfb9de8...`) is that of the original file, which differs only in
the two name fields.

Format. Each file is a JSON list of battles. Fields of a battle:

| Field | Meaning |
|---|---|
| `battle_tag` | Identifier of the battle |
| `battle_time_unix` | Start time (Unix seconds) |
| `mode` | Game mode text as shown on the site |
| `source_player`, `team_tag`, `opponent_tag` | In-game player tags (public identifiers shown on RoyaleAPI) |
| `team_name`, `opponent_name` | Display names; set to null in the published copies |
| `team_crowns`, `opponent_crowns` | Result |
| `team_deck`, `opp_deck` | The cards of each side: eight cards, usually followed by the tower troop |
| `team_hog`, `opp_hog` | Whether that side plays Hog Rider 2.6 |
| `events` | The plays: `side`, `card`, `is_ability`, `t_tick` (20 Hz), `x` and `y` in the game's coordinates |

Hands are not recorded. `event_policy/data.py` reconstructs them from the 8-card cycle, and
decisions are counted from a player's fifth play, when the hand is fully determined.

The published copies contain no player names: the two name fields were set to null and every
other field is unchanged (no code in `event_policy/` reads the names). Player tags are kept,
because the player-held-out split and the overlap checks need them. The data is used here
for research in a course project.

## Public data (not copied here)

| Corpus | Where | Use |
|---|---|---|
| Cochon123/clash-royale-replays | Hugging Face | Pretraining of the final model (63,825 battles, 2.62 M decisions); a 2 % hold-out by battle is used for model selection |
| VanguardX101/IL_Replay (FirstLight's replay corpus), revision `059d43a0` | Hugging Face; `event_policy/fetch_firstlight.sh` downloads it | One extra pretraining experiment (`RESULTS_B.md`) |

Overlap between the self-collected battles and the Cochon123 corpus, and between the
development and final test sets, is checked by battle tag (`event_policy/prep_big.py`,
`eval_fresh.py`). The FirstLight corpus has no battle tags, so overlap with it is checked by
battle content (`event_policy/firstlight_overlap.py`). `event_policy/check_overlap.py` checks
whether the evaluated players also appear in the public corpus.
All test numbers in the report come from self-collected data.

## Data that is not published

- My own 8 recorded ladder games and the 90 training-camp games logged on the phone
  (screen recordings and frame logs; used for diagnosis only, not for the final test). The
  play events of the 8 games and the model outputs on them are in
  `event_policy/out/user8_*.json`.
