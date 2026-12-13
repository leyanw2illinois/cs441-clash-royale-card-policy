# sim_tuning — our event-policy bot inside the crforge simulator

Plays the frozen event policy (`event_policy/frozen/pre_v3.pt` + `t_pre_bin_kin_init.pt`, optional threat shield) in
crforge under the live constraints measured on the phone, against (1) a scripted Training-Camp-like trainer and
(2) the decks real ladder opponents used against Hog 2.6 (played by the same event model).  Nothing here touches the
phone.  Results of the 2026-11-15/16 runs are in `out/` (see `RESULTS.md`).

Phase 3 (2026-11-16) added: the placeable-cell table and the shield fix, a trainer re-fitted to the phone logs
(`TrainerBotV3`), re-measured live parameters, and the tuning sweep (`pipeline.py`).  See "Phase 3" at the end of this
file and of `RESULTS.md`.

## Where things run

- Code: this folder (Mac, `/Volumes/TOSHIBA EXT/CR/CR re/sim_tuning`), uploaded unchanged to the NCSA server at
  `~/katacr-reproduction/sim/tuning/`; all runs happen on the server.
- Interpreter: `~/katacr-reproduction/envs/evt/bin/python` (torch 2.15 CUDA).  `harness.py` appends
  `sim/venv`'s site-packages (crforge_env, jpype) with `site.addsitedir` and sets `JAVA_HOME=sim/jdk21`; neither
  environment is modified.  numpy 2.4.6 is evt's copy for both.
- Weights are read from `~/katacr-reproduction/event_policy/out/` (sha256 verified = the frozen files).
- `vendor/` holds unmodified copies of `event_policy/{live_policy,data,model,tdata,kin,train_t,eval_external,train}.py`
  and `katacr_phone_io/ios/{threat_shield.py, server_training/opp_features.py, unit_attributes.py}` (hashes equal to
  the project files on 2026-11-15).

## Commands (server, from `sim/tuning/`)

```bash
PY=~/katacr-reproduction/envs/evt/bin/python
$PY check_policy.py cuda          # batched decide == EventPolicyLive.decide (max diff 7.7e-7), timing per batch
$PY verify_frame.py               # left/right + frame checks in crforge -> out/verify_frame.json
$PY -u run_arm.py --arm d --games 400 --seed0 1000 [--envs 64 --threads 8 --device cuda]   # one trainer arm
$PY analyze.py                    # out/summary.{json,txt}: arms table, validation, opponent stats, paired bootstrap
$PY build_names.py                # 6a: decks/card_names.json (kebab -> crforge, checked against the tables + vocab)
$PY -u validate_decks.py          # 6b: decks/deck_validation.json, decks/split.json
$PY -u run_pool.py --mode mirror|scripted_trainer|scripted_hog --games 200     # 6c sanity checks
$PY -u run_pool.py --mode pool --arm a --games 1000 --seed0 20000              # 6d (tune split only)
$PY analyze.py --pool             # out/pool_summary.{json,txt}
```
Mac unit tests (pure pieces): `~/venvs/katacr-mac/bin/python -m unittest discover -s tests` (18 tests: frames both
ways, name maps, scheduler / lock / latency, perception noise, opponent-info channel, deck split / archetypes).

## Files

| File | What |
|---|---|
| `simcore.py` | frames, legality, `LiveParams`, `LiveScheduler`, perception noise, `OppInfoChannel` (pure) |
| `cardnames.py` | kebab <-> crforge card names (121 base cards), entity-row -> KataCR unit class, deck split, archetypes |
| `policy_batch.py` | `BatchPolicy.decide_batch`: one forward pass for all games of a step, same decode as `decide` |
| `trainer_bot.py` | scripted Training-Camp trainer (state machine, per-game random parameters) |
| `harness.py` | the vectorised game loop (`ModelSeat` per model-driven seat, trainer / ScriptedBot / model opponents) |
| `run_arm.py`, `run_pool.py` | arm definitions and entry points |
| `analyze.py` | summaries and paired bootstrap |
| `verify_frame.py`, `check_policy.py`, `probe_units.py`, `validate_decks.py`, `build_names.py` | checks |

## Frames (verified, `out/verify_frame.json`)

Model / shield cell frame: 18 x 32, x = 0 at the left of OUR screen, y = 0 at the enemy king, our king y = 31, our
deploy half y >= 17.  crforge gives every seat its own frame (own back line at row 0, x to that seat's right):

- our seat: `cell = (col, 31 - row)`; continuous `(X / 1000, 32 - Y / 1000)`;
- the other seat's tile in our frame: `cell = (17 - col1, row1)`.

Checks run in crforge: an opponent Giant given at its tile (14, 12) appears at our (3.5, 12.5) and only `own_left_hp`
drops; at its tile (3, 12) only `own_right_hp` drops; our Hog at cell x = 3 only damages `enemy_left_hp`, at x = 14
only `enemy_right_hp`.

## Parameters (`simcore.LiveParams`, defaults = 90 logged phone games)

| Parameter | Default | Meaning |
|---|---|---|
| `look_dt` | 0.56 s | a decision opportunity every 0.56 s of game time when free |
| `latency` | 0.4 s | each opportunity sees the state 0.4 s old (ring buffer of observations) |
| `submit_delay` | 0.3 s | the play command is given 0.3 s after the opportunity; crforge then adds its own 1.0 s play delay |
| `lock_mean`, `lock_sd`, clip | 4.0, 0.45, [mean - 0.8, mean + 1.5] | no decision for this long after each own play (counted from the opportunity) |
| `elixir_floor` | True | elixir read as an integer |
| `p_detect`, `pos_sd` | 0.85, 0.4 cell | shield perception per look and unit |
| `opp_info` | noisy | opponent plays for the model's history: noisy (troops 0.6, spells 0.25, delay U(0.5, 2.5) s, cell +-1), perfect, none |
| arm: `tau`, `shield` | 0.1256, off | play threshold; ThreatShield on top exactly as `event_policy_backend._shielded` |

`LiveParams.unconstrained()`: look every 0.5 s, no lock, no latency, exact elixir, perfect perception and opponent plays.
Simulation step 0.1 s (2 ticks).  Legal cells for our bot: the live backend's rule (y >= 17, Fireball anywhere); the
crforge mask is the final check at the command: a closed cell falls back to the nearest open cell of the same lane
(counted as `mask_reject`), a closed slot is a failed play (`submit_fail`; the lock still applies).

Arms (`run_arm.py`): a baseline; b tau 0.08; c shield; d shield + tau 0.08; e = d lock 3.3; f = d lock 2.0; g = b lock
2.0; h unconstrained; i = h + shield; j = d + perfect opponent plays; k = d + no opponent plays.
Card levels in the trainer arms: ours cannon 14, musketeer 16, ice golem 13, log 14, hog 15, skeletons 13, ice spirit
13, fireball 14, king / towers 15; opponent all 15.  Pool runs (step 6): everything level 11.

## Name mappings

- Cards: `cardnames.KEBAB2CF` (all 121 base cards of the pool map; irregular ones e.g. night-witch = DarkWitch,
  ice-golem = IceGolemite, the-log = Log, executioner = AxeMan, royal-ghost = Ghost, cannon-cart = MovingCannon,
  skeleton-barrel = SkeletonBalloon, flying-machine = DartBarrell, sparky = ZapMachine, guards = SkeletonWarriors,
  furnace = FirespiritHut, giant-snowball = Snowball, heal-spirit = Heal, void = DarkMagic, rune-giant = GiantBuffer,
  spirit-empress = MergeMaiden).  `-ev1` -> `schema.slot_evolution` on that deck slot, `-hero` -> `schema.slot_hero`.
- Units for the shield: a card's own entity row -> its KataCR class (`CARD_UNIT` for group cards), `_EV1` / `Hero`
  suffixes stripped, sub-units and spawns in `cardnames.UNIT_EXTRA` (`BalloonBomb` -> `bomb`, `Bat` -> `bat`, ...).
  Trainer arms are strict (an unmapped row raises); pool arms count and drop unmapped rows.

## Scripted trainer (`trainer_bot.py`)

Deck Giant, Balloon, Night Witch, Dark Prince, Firecracker, E-Wiz, Bats, Arrows (the last two are guesses).  Idle until
`t_start` ~ U(25.5, 28.5) s, then pushes: opens when elixir >= build threshold (8 / 9 / 10 per game) with a
weighted pick (Giant preferred) in a lane (first lane right from our view with p 0.68, then kept with a per-game
probability U(0.55, 0.9)), adds support cards every 1-3 s until a log-normal push budget (median 13, clip 8-20) or 14 s;
Giant mid-field, Night Witch at the back, Balloon / E-Wiz at the bridge, others behind the Giant.  Defence: once per
new threat on its half it answers with probability U(0.3, 0.6) per game (E-Wiz / Dark Prince / Bats / Firecracker near
the lead unit); Arrows on >= 3 small units.  Decides every 0.5 s on the true state, no constraints.
v2 (used for all arms) changed two things after the first validation run, both from deploy statistics only: nothing is
played before `t_start`, and E-Wiz / Firecracker weights were lowered.

## Known gaps between the sim and the phone

- The trainer is a guess at a policy from summary statistics; its defence in particular is not observed data.
  The sim bot does clearly better against it than the phone bot did against the real trainer (see RESULTS.md).
- Perception is a noise model (independent misses, Gaussian position noise), not the detector: no class confusion,
  no false positives, no own / enemy side errors, no missed hand cards, no failed taps.
- The shield observes on every look, also while locked (on the phone only arena-only looks run during a play).
- The model's favourite back cells (8-9, 30) are king-tower tiles in crforge and are moved to (8-9, 31); the phone taps
  the cell and the game snaps it.  ~6 plays per game.
- crforge keeps every play closed for the first 4.5 s (start cooldown): an early choice fails and still costs a lock.
- A play's own time in the model history is the command time (the replays' convention is assumed to be the same).
- Unconstrained seats skip a look while one of their own plays is still running (crforge shows the played card in the
  hand for 1 s), so even "no constraints" has about 1 s between own plays; no champion abilities are ever used.
- Pool opponents are the same imitation model (trained on all decks of the public corpus), not real players; they play
  slowly (tau 0.1256) and never use abilities; evolutions / heroes are requested by slot flags, and whatever crforge
  models for them is what is played.  The model's cost table differs from the tables for a few cards (void 3 vs 5,
  mirror, new cards default 3): the crforge mask decides.
- The shield's counter table was written for the trainer's six cards plus generic defaults; KataCR has no class for
  berserker, boss-bandit, goblin-demolisher, goblin-machine, minion-giant, ronin, rune-giant, suspicious-bush,
  spirit-empress, so the shield does not see those units, and it ignores enemy units of our own deck's cards (mirror
  matches).  Pool results therefore show how the shield generalises, not a tuned result.
- The held-out deck split (`decks/split.json`, 30 %) was used exactly once, by stage C4 of `pipeline.py` on
  2026-11-16 (tau 0.08 vs the baseline, dirs `out/p3/*__pool_heldout`; RESULTS.md, phase 3, C4).  Do not run anything
  else on it.

## Phase 3 additions (2026-11-16)

```bash
$PY export_placeable.py                      # crforge legality mask -> out/placeable_cells_raw.json (per card)
python calib_stats.py phone --raw            # Mac: the 77 natural phone games through the tick lens -> out/calib_phone.json
$PY -u run_cfg.py --name val4_r60 --opp trainer --trainer v3 --games 400 --seed0 1000 --log_ticks   # validation arm
$PY calib_stats.py sim out/p3/val4_r60__trainer/games.jsonl --name val4_r60
$PY calib_compare.py out/calib_phone.json out/calib_val4_r60.json ...        # side-by-side table
nohup $PY -u pipeline.py --r_troop 0.6 --workers 4 > out/p3/pipeline.log 2>&1 &   # the whole sweep C1-C4, resumable
$PY analyze_p3.py --tag X --cfgs a,b,c --ref a                                # tables + paired bootstrap for any runs
```

| File | What |
|---|---|
| `run_cfg.py` | one configuration (tau, shield variant S0-S6, lock, opponent-play recall) vs the trainer or the pool |
| `pipeline.py`, `jobq.py` | the sweep C1 -> C2 -> C3 -> C3b / C4 / sensitivity, N jobs at a time, finished runs skipped |
| `analyze_p3.py` | tables, paired bootstrap differences, the two rankings |
| `calib_stats.py`, `calib_compare.py` | the same statistics for phone logs and simulated games (tick lens) |
| `export_placeable.py` | placeable cells from the crforge mask |
| `tests/test_phase3.py` | trainer v3, shield variant options, lens statistics (27 tests in all) |

Phase-3 live parameters (`simcore.LiveParams` defaults; `LiveParams.phase2()` gives the old ones): look every 0.56 s,
frame 0.57 s old, command 0.83 s after the decision (frame -> placement 1.40 s as on the phone), first frame at
4.6-5.1 s, lock 4.0 s (sd 0.45), integer elixir, unit detection 0.95 per look with 0.4 cell noise, opponent plays
known with probability 0.6 (troops) / 0.25 (spells) after 0.5-2.5 s, cell +-1.  `--r_troop 0.95` is the richer feed of
the phone's "looks" arms (see RESULTS.md, B).

Shield variants (`run_cfg.SHIELDS`, all are `ThreatShield` constructor options, defaults unchanged):
S0 as built; S1 `min_value=6, tower_radius=0` (acts on a threat worth >= 6 elixir only); S2 the same with 9;
S3 `fill_in_only` (acts only when the model waits); S4 `placement_only` (model's card and timing, shield's cell for
Cannon / Musketeer / Ice Golem / Skeletons / Ice Spirit while a threat is active); S5 = S1 + S3;
S6 = S4 + `force_min_value=9` (the shield's own play when the model waits and the threat is worth >= 9).
The merge of model and shield is `ThreatShield.combine()`; the live backend still has its own copy of the default
rule (`event_policy_backend._shielded`), so S3-S6 need a small backend change before any phone use.

Trainer v3 (`TrainerBotV3`): see RESULTS.md, B.  v2 (`TrainerBot`) is kept for the phase-2 arms (`run_arm.py`).

Additional known gaps found in phase 3: the simulated bot still survives longer and plays the Hog more often than the
phone bot (RESULTS.md, B); the opponent-play feed has no false positives and gives the true deploy cell, while the
phone feed reports where and when a unit was first detected; the trainer's 7th / 8th cards are unknown (it is modelled
with Bats as a rare play and Arrows).
