# FirstLight policy as an opponent in crforge: feasibility spike (2026-12-07)

Repo: third_party/FirstLight_CR (git clone --depth 1, code Apache-2.0; only Python policy code, data/competitive catalogs
and checkpoints/ are used; no emulator / APK / Null's Royale scripts touched).  Extra pure-python deps (orjson,
zstandard, safetensors) are in third_party/fl_pylib, added by fl_adapter/env.sh through PYTHONPATH; envs/evt untouched.
crforge: sim/crforge at a8faf6fe (github voonhous/crforge), schema 4, tables 16.635.8.

## 1. The service runs
smoke_serve.py: serve_policy --device cpu loads IL (checkpoint-step-00029396) and General (checkpoint-step-00000460)
in ~9 s, start ok, observe/act ok on a synthetic STANDARD_DECK observation (logs smoke_il.log, smoke_gen.log).
CPU, torch 1 thread: ~190-210 ms per act (first call ~1.2 s).  At one decision per 5 ticks a 180 s game is 720 acts,
i.e. ~2.5 min of CPU per FL seat per game.

## 2. What the tensorizer actually reads, and where crforge stands
Production build: build_episode_tensorizer_v4(..., reject_unknown_public_semantics=True).  Absent optional runtime
blocks (attack_state, movement_runtime, projectile_state, effect_states, capture/relocation/periodic/resource, causal_group)
are ACCEPTED (None -> zero features); what RAISES is: an entity whose archetype (native_data_global_id) or child kind
resolves to unknown; an effect_state whose effect_id is not in FL's effect vocabulary; an event type outside the V4
catalog; missing hand-slot mapping / form code / effective cost / effective_elixir; a tower kind other than
king/princess_left/princess_right or a non-competitive tower troop; a placement mask not [32][18].
crforge source = the seat observation (header 224 ints + 200 entity rows x 34, docs/environment.md) + tables.

E = exact in crforge, D = derivable (frame transform, name map, diff over ticks, table lookup), M = missing.

| ObservationV1 field (read by tensorizer) | crforge | note |
|---|---|---|
| tick, owner, tier, episode_id | E | |
| time.elapsed_ms / remaining_ms / elixir_multiplier, phase | E | time_ms, section_left_ms, full_bar_ms, overtime |
| own elixir_exact, crowns, enemy crowns | E | |
| own hand, next_card, deck, cycle | E | hand_card, next_card, deck, queue; ids by NAME (crforge names == Supercell CSV names) |
| hand_slot_by_card, hand_runtime_by_slot.form_code | E | hand_form |
| own evolution_runtime_states | D | deck_slot, deck_evolution + tables cycle need |
| own ability_runtime_states (champions/heroes) | D | champion rows (state, cooldown, charges) + ability-id map |
| enemy revealed_cards | E | enemy_seen |
| towers: kind, position, hp, max_hp, active, visible_target | E | entity rows kind 2 + awake flag; left/right by native x |
| towers: tower_troop_id | E | princess default 159000000 |
| towers: attack_state | D | attack_ms/load_ms/state -> windup/cooldown approx |
| towers/entities: effect_states (buffs) | D/M | 3 buff slots with time left; needs buff-name -> FL effect-id map; unknown ids RAISE, so must filter |
| entity_id, owner, position, velocity, visible_target | E | seat ids, side, x/y, dx/dy per decision, target |
| native_data_global_id (archetype) | E by name | identity_map.json: every FL node name but 5 exists in 16.635.8 with the same name; character gids identical (182); projectile/area keys by name (240) |
| entity_kind / child kind | D | kind code + building flag + FL catalog child_kind |
| card_id (source card of a unit) | D | own row == card for main units; sub-units / spawns need play attribution |
| hp, max_hp, shield | E own, D enemy | enemy hp -1 while bar hidden (unhurt HideHealthbar rows) -> max_hp |
| age_ms | D | first-seen tick |
| deployment_runtime (phase, remaining ms) | E | state 4 + deploy_ms |
| movement_runtime.effective_speed | D | speed_percent x table speed |
| movement_runtime.classic_charge_* | D/M | charged flag only, no progress |
| attack_state.phase / cooldown / phase_remaining | D | attack_ms, load_ms, hit speed from tables |
| attack_state.sequence_*, charge_stage, damage_multiplier, locked | M | inferno ramp, sparky charge etc. -> None |
| projectile_state: phase, target_position | E | aim_x/aim_y (enemy king spells -1 until landing) |
| projectile_state: damage, radius, homing, drag_stage | D | FL falls back to its archetype static values |
| visibility_state | D | hidden / invisible / underground flags |
| shield_state | D | shield field |
| causal_group (deploy groups) | D | heuristic play attribution; None accepted (singleton groups) |
| capture / threshold_relocation / periodic_attack_modifier / resource_states / evolution_state / ability_states | M | card-specific runtimes (Fisherman, evo/hero forms, spawn accumulators); None accepted |
| events: action_executed (both sides' plays, card, point, form) | E | own command run, enemy_play rows; drives FL's public tracker (enemy elixir interval, cycle) |
| events: spawn / death / despawn | D | entity diffs |
| events: damage / heal | D | hp diffs, NO source entity |
| events: target acquire/change/lose | D | target diffs |
| events: projectile launch/impact, effect apply/remove, shield, ability | D/M | approximations; FL trained on native hook events with exact sources |
| action_mask.hand_slots, placement_masks.row_major | E | crforge mask 576/slot (landing-tile rule), transformed to native frame |
| placement effective_cost, form_code, building footprint/subcell | E / static | hand_cost, hand_form; footprint from FL building_placement_profiles |
| action_mask.reasons.effective_elixir / reserved_elixir | E | elixir, elixir_reserved |
| action_mask.ability_sources | D | champion rows |
| pending_actions, opponent_belief, raster | not read | |

Counts over the 40 rows: E 19, D 17, M 4 (+ several D that are only partial).
Worst gaps:
1. TIMING.  crforge runs every play 20 ticks (1.0 s) after it is given (Standard1v1Battle.PLAY_DELAY_TICKS, a constant,
   the hand slot shows pending meanwhile); the main-branch FL checkpoints were trained with instant deploy.  Its
   defence placements will land 1 s late.  Also FL emits up to 2 micro-actions per turn with a sub-turn delay bin;
   crforge takes one play per seat per decision.
2. BALANCE.  FL's card features and archetype statics are 15.535; crforge plays 16.635.8 stats.
3. EVENTS.  FL's training events came from native hooks with exact sources; ours are synthesised from diffs.
4. MISSING card-specific runtimes (charge/ramp/sequence, capture, relocation, accumulators): zero features where the
   model was trained with real values.  Irrelevant for Hog 2.6 vs the beatdown trainer deck, important for some decks.
5. Unknown-archetype / unknown-effect rejection: crforge rows outside FL's 427 archetypes (decorations, newer rows)
   must be dropped by the adapter or the call raises.

## 3. Identity mapping and card coverage
crforge row names ARE the Supercell CSV row names, and the 16.635.8 tables carry each row's global_id, so cards and
entities map by name (card_coverage.py -> card_coverage.json, identity_map.py -> identity_map.json):
- cards: all 8 cards of Hog 2.6 and of all 10 decks in out/bsd/bsd_decks.json are in FL's 122-card support list
  (FL card id = Supercell id, e.g. HogRider 26000021).  None missing.
- forms: evo flags (1) all supported by FL form_availability; HERO forms of ElectroWizard (d0_bridge_spam) and
  IceWizard (d9_bait, user_gy_gobhut) are NOT supported by FL (form_availability 0): those 3 decks need the base form.
  Knight hero, Giant hero, Bowler hero, Goblins hero are supported.  7/10 decks fully supported incl. forms.
- entities: 182 FL character/building forms have the identical global id in 16.635.8; 240 projectile/area archetypes
  map by name (FL key gives the id to send); only 5 FL archetype names are absent from 16.635.8 (BattleHealerSpawnHeal,
  GoblinDrillDamage, IceGolemiteHero_Freeze_AEO, IceGolemiteHero_KnockBack_AEO, MegaMinionSpit_CrownTowerDamage).
  crforge rows unknown to FL that actually appeared in play: IceGolemiteDeathArea, BalloonBombExplosion (dropped by
  the adapter; they would otherwise RAISE).

## 4. Minimal adapter and games (fl_seat.py, fl_vs_trainer.py, run_bg.sh, analyze.py)
FL seat 0 plays Hog 2.6 (no forms), our TrainerBotV3 seat 1 plays the beatdown trainer deck; both level 11, crforge
decision every 5 ticks, FL one act per decision through PolicyService.handle (the serve_policy code path, JSON
round trip, deterministic unless FL_SAMPLE=1), trainer every 0.5 s.  No live constraints on either side.
Adapter v0 fills: towers, entities (archetype by name, kind, hp, velocity, target, deployment_runtime, projectile aim),
own private state, revealed enemy cards, clock, crforge placement masks, action_executed events for both sides' plays.
Not filled: attack_state, movement_runtime, effect_states, visibility/shield runtimes, causal groups, combat events.
FL's first play of a turn is sent; execute_offset_ticks is ignored (always non-zero); the play then runs 20 ticks later.

| run | games | FL W-L | crowns FL-tr | FL plays/min | leak/game (cap s) | elixir at play | Hog share | errors |
|---|---|---|---|---|---|---|---|---|
| General det (out/gen20, gen20b; seeds 2000-2019) | 20 | 20-0 | 22-0 | 12.0 | 13.2 (24.7 s) | 7.1 | 15/846 = 1.8 % | 0 |
| IL det (out/il4; seeds 2000-2003) | 4 | 4-0 | 7-0 | 10.5 | 11.0 (19.9 s) | 7.7 | 8/129 = 6 % | 0 |
| IL sampled (out/il_sample) | 2 | 1-1 | 2-2 | ~15 | 0.2 | ~3.5 | 5/127 | 0 |
| Hog specialist 2 det (out/spec2) | 1 | 1-0 | 2-0 | 10.8 | 7.6 | 7.2 | 4/33 | 0 |
| human Hog 2.6 (corpus part-000000, 30 games) | | | | 13.5 | n/a | n/a | 179/1290 = 14 % | |
CPU: 185 ms per act (1 thread), ~160-230 s wall per game; 0 adapter exceptions in 27 games after v0 fixes.
Unknown crforge rows dropped: IceGolemiteDeathArea (23), BalloonBombExplosion (10).

Sanity read: the play LOOKS like Clash Royale (cycle cards on defence near own towers, Log/Fireball on the right
targets, first play ~16 s, wins every game against the trainer at equal levels, mostly 1-0 including overtime), but it
is not Hog 2.6 as humans or FL's own description play it: the win condition is almost never played (General 1.8 %,
IL 6 % vs 14 % human), Musketeer is over-played, ~13 elixir leaked per game, 95 % of plays on its own half.  That is
the signature of a policy that sees a usable but shifted state (no attack/effect/event features, 1 s late deploys,
16.635 stats) rather than of a broken frame: frames were checked by probe_obs.py (own towers y 3000/6500, enemy
units walk towards -y, masks open y 2-13 for a building).

## 5. Estimate and how we would know it is faithful
Remaining work for a trustworthy adapter, ~6-9 working days:
- 2-3 d: fill attack_state (attack_ms/load_ms/hit speed), movement_runtime (speed units), visibility/shield, buff ->
  FL effect-id map, synthetic spawn/death/damage/target events, causal deploy groups by play attribution, evo/hero
  runtimes for the evo decks, aliases for renamed rows (IceGolemiteDeathArea, BalloonBombExplosion, ...).
- 1 d: timing.  Either accept the 20-tick command delay (both sides get it) or run FL with a crforge build whose
  PLAY_DELAY_TICKS is 0 for its seat (a crforge change, not done here); honour execute_offset / 2 micro-actions by
  stepping 1 tick.
- 2-3 d: the faithfulness test below, then iterate on whichever fields it shows matter.
The 15.535 -> 16.635.8 balance gap cannot be closed by the adapter; it caps faithfulness for cards that changed.
Evidence that would show FL plays as intended, not crippled:
1. Teacher-forced replay test (decisive): replay corpus Hog 2.6 battles in crforge (its replay start / labelling
   support), feed FL-IL the adapted observation at each 5-tick decision and score its likelihood / top-k of the human's
   actual next play (card, cell, timing).  Compare with FL-IL's own validation numbers on its native pipeline; a
   faithful adapter should be within a few points.  Ablating one filled field at a time shows which inputs the model
   really uses.
2. Free-play distribution match for IL: plays/min, card mix (Hog ~14 %), placement heatmaps, elixir at play and leak
   against the human Hog 2.6 corpus (today: Hog 1.8-6 %, leak 11-13: NOT matched).
3. Strength consistency: Hog specialist vs General vs IL ordering in crforge self-play should match FL's own reported
   ordering; our policy's win rate vs FL should move when the adapter improves only if the adapter was the limit.

## 6. EXHIBITION: pre_v3 (L10p) vs FirstLight through the v0 adapter (coordinator request, 2026-12-07)
READ THIS FIRST: FirstLight runs here through an UNVALIDATED adapter: it sees a shifted state (no attack / effect /
combat-event features, approximated runtimes), its plays run 1 s after it gives them (crforge's fixed command delay,
which it was not trained with), and the cards play with 16.635.8 balance (it was trained on 15.535).  This is NOT a
result against FirstLight as its authors run it; it is an exhibition of the checkpoints as they behave in our simulator.
Setup (fl_exhibition.py, run_exh.sh, exh_analyze.py): our pre_v3.pt card policy + frozen timing head
t_pre_bin_kin_init.pt, tau 0.08, lock 1.0 s, perfect opponent-play info, default latency 0.57 s / submit 0.83 s,
no shield, live legality (L10p of novision_jobs.sh), on CPU; driven by harness.ModelSeat logic every 0.1 s on the
observation 12 ticks old.  FL (General; 2_6hog_expert/hog26-specialist2) acts every 5 ticks, deterministic, first play
of its turn only.  Hog 2.6 both sides, level 11 both, our seat = game % 2, seeds 7000000 + g (same seeds for both FL
checkpoints).  crforge steps 1 tick.  nice 19, 1 torch thread per process, 2 processes.
Outputs: out/exh_general/games.jsonl, out/exh_spec2/games.jsonl; logs exh_general.log, exh_spec2.log (ALL_DONE).

### Results (exh_summary.txt; 0 adapter errors, 0 faults; Wilson 95 % interval on our win rate)
~~~
general: n 60  ours W/L/D 47/13/0  win 78% [95% 66, 87]  crowns for/against 0.78/0.22  mean t 281s  errors 0 faults 0
  ours plays/min 14.15  hog share 17.2%  leak/game 6.13  own-half share 87%
  fl   plays/min 12.84  hog share 1.4%  leak/game 37.17  own-half share 99%
  our seat 0: n 30 W/L/D 22/8/0
  our seat 1: n 30 W/L/D 25/5/0
spec2: n 60  ours W/L/D 35/25/0  win 58% [95% 46, 70]  crowns for/against 0.58/0.42  mean t 227s  errors 0 faults 0
  ours plays/min 12.74  hog share 17.7%  leak/game 2.79  own-half share 90%
  fl   plays/min 11.28  hog share 4.4%  leak/game 23.36  own-half share 99%
  our seat 0: n 30 W/L/D 14/16/0
  our seat 1: n 30 W/L/D 21/9/0
~~~
Every game ended with exactly one crown in total (General games average 281 s, i.e. mostly decided in overtime). FL leaks 23-37 elixir per game and plays 99 % on its own half with Hog at 1-4 % of its plays: it is mostly passive here, consistent with the adapter gaps above. AGAIN: exhibition only; not evidence about FirstLight as its authors run it.

## 7. 2026-12-08: why FirstLight was passive here, adapter v1, exhibitions re-run

Files (all in fl_adapter/): fl_seat2.py (FLSeat2 = v0 FLSeat + switchable observation fixes, env FL_FIX),
fl_exhibition.py (switches FL_FIX / FL_SAMPLE / FL_FORMS / FL_DIAG; all unset = exactly the 12-07 v0 run; the
12-07 file is kept as fl_exhibition_v0.py), fl_diag.py (per-decision log: gate logits, requested vs executed play,
match scalars, argmax card when the gate is forced to ACT), diag_analyze.py / diag_quick.py (summaries),
diag_header.py (raw crforge clock fields), corpus_ref.py (human Hog 2.6 reference from hf_firstlight, out/corpus_ref.txt),
run_set.sh (dev runs, out/dev/*), run_exh_v1.sh + merge_exh_v1.sh (exhibitions, out/exh_general_v1,
out/exh_spec2_v1, exh_summary_v1.txt).  out/exh_general_v1_aborted_ghost: an aborted first start (ignore).

### Causes, with evidence
1. The ACTION side is clean.  Diag of 5 v0 games (out/dev/A_v0, seeds 460000-4): 236 plays requested, 236 executed
   with the requested card on exactly the requested tile; 0 snapped, 0 refused, 0 card mismatches, 0 second
   micro-actions; Hog requested 8 times (5 at the bridge, all 5 executed there).  "offset_ignored" counts every play
   because FL's decoder always sets execute_offset_ticks = 1 + delay bin (>= 1); FL's own offline_agent.py overrides
   it to 1 as well, so it is not a cause.  The policy itself waited: 96 % of its decisions at full elixir were WAIT.
2. MAIN CAUSE: elixir multiplier 10x too low.  v0 sent time.elixir_multiplier = 2800 / full_bar_ms, but crforge's
   full_bar_ms is the time to fill the whole 10-elixir bar (28000 / 14000 / 9333 ms; diag_header.py), so FL read
   0.1 / 0.2 / 0.3 where native sends 1 / 2 / 3 (timeline.py phase(); match scalar 1 = mult / 3 averaged 0.054
   instead of ~0.5).  One-field ablation on the same 5 seeds (A_v0 -> B_mult): FL leak 32.6 -> 3.9 elixir per game,
   decisions taken at full elixir 17.7 % -> 1.7 %, gate P(act) at 10 elixir 0.24 -> 0.40, plays/min 11.5 -> 15.5,
   our W-L 4-1 -> 0-5.
3. The 1 s command delay shown as a state FL never saw.  While a crforge play waits its 20 ticks the card stays in
   the hand (pending), the elixir stays unspent and is listed as reserved; natively a play runs 1-5 ticks after the
   decision, so at the next decision the elixir is spent and the slot is empty.  16.6 % of v0 decisions had a play
   waiting.  Fix "pend" alone (C_pend, same seeds): leak 32.6 -> 26.2, our W-L 4-1 -> 1-4.
4. Empty event stream.  v0 sent only action_executed, which the V4 tensorizer ignores (IGNORED_EVENT_TYPES), so
   FL's event encoder always saw an empty window; native BattleEnvV1 itself derives spawn / damage /
   death_or_despawn / tower_damage / tower_destroyed / target_* events from snapshot diffs.  Fix "events" (about 2
   events per decision now, match scalar 8 0 -> 0.057).  Not ablated on its own.
5. Source card / causal group of the Skeleton, rolling-Log and Fireball rows was unknown in v0 (row name != card
   name).  Fix "cards".  Not ablated on its own.
6. Checked and NOT causes: frames for both seats (request == executed tile for owner 0 and 1 in every game),
   remaining_ms (300000 - 50 tick == native (6000 - tick) * 50), overtime flag, elixir units, the enemy-elixir
   tracker (its upper bound is within 0.04 elixir of crforge's enemy_elixir count on average), Hog placement masks.
7. The low Hog share is mostly the checkpoint's own choice.  Even when its gate is forced to ACT, General prefers the
   Hog only 4-8 % of the time with or without fixes; FL's training_history.md says General "still tended to wait",
   the specialists needed Hog-specific shaping, and specialist 2 is "the more passive" one.  Specialist 2 with the
   fixes asks for the Hog on 11.5 % of its plays (S20; human Hog 2.6: 12.8 %).
8. Specialist 2 was trained only with hero Musketeer, evo Cannon, evo Skeletons (checkpoints/README.md); the mirror
   plays it plain.  FL_FORMS=1 (5 games, its side with those forms, ours plain): Hog 12.9 %, leak 6.1, much like plain.

### Dev runs (seeds 460000+g, our pre_v3 L10p vs FL, Hog 2.6 mirror, argmax unless noted)
| run | n | ours W-L | FL leak/game | FL plays/min | FL Hog % | decisions at full elixir |
|---|---|---|---|---|---|---|
| General v0 (A_v0) | 5 | 4-1 | 32.6 | 11.5 | 3.4 | 17.7 % |
| General mult (B_mult) | 5 | 0-5 | 3.9 | 15.5 | 4.1 | 1.7 % |
| General pend (C_pend) | 5 | 1-4 | 26.2 | 12.7 | 3.3 | 13.2 % |
| General mult+pend+ghost (D_mpg) | 5 | 0-5 | 3.9 | 14.5 | 3.8 | 2.2 % |
| General all incl. ghost (E20)* | 20 | 0-20 | 2.4 | 13.9 | 5.3 | 1.9 % |
| General all, sampled (G_alls) | 5 | 0-5 | 0.7 | 13.9 | 6.8 | 0.3 % |
| Specialist 2 v0 (S_v0) | 5 | 4-1 | 29.1 | 11.3 | 4.3 | 18.5 % |
| Specialist 2 all incl. ghost (S20)* | 20 | 1-19 | 4.7 | 11.7 | 11.5 | 5.6 % |
| Specialist 2 all + trained forms (F_forms) | 5 | 1-4 | 6.1 | 11.4 | 12.9 | 7.1 % |
| IL sampled v0 (I10v0) | 10 | 5-5 | 0.0 | 15.8 | 7.3 | 0 % |
| IL sampled all incl. ghost (I10all)* | 10 | 10-0 | 0.0 | 16.0 | 6.6 | 0 % |
| IL sampled final set, no ghost (I10fin) | 10 | 9-1 | 0.0 | 15.7 | 6.2 | 0 % |
| IL sampled mult only (I10m) | 10 | 10-0 | 0.0 | 15.1 | 8.8 | 0 % |
* = runs made with ghost on (before it was dropped from the final set).
Human Hog 2.6 in the FL IL corpus (corpus_ref.py, 1141 sides): 13.6 plays/min, Hog 12.8 %, own half 94 %.
"ghost" (waiting own units shown as deploying entities) was dropped from the final set: its entities carry no hp
(the tensorizer reads them as 0-hp units), and D_mpg showed no gain over B_mult.  Final set for the exhibitions:
FL_FIX=mult,pend,events,cards,phase.

### Exhibitions re-run (same seeds 7000000+g, our seat g % 2, argmax, Hog 2.6 plain mirror, level 11)
FL_FIX=mult,pend,events,cards,phase, FL_DIAG=1 (logging only), argmax.  v0 = the 12-07 run (exh_summary.txt),
v1 = out/exh_*_v1 (exh_summary_v1.txt).  Win % is ours, Wilson 95 % interval.  Crowns are per game (for/against us).
| | general v0 | general v1 | spec2 v0 | spec2 v1 |
|---|---|---|---|---|
| ours W/L/D | 47/13/0 | 1/59/0 | 35/25/0 | 2/58/0 |
| ours win % [95 %] | 78 [66, 87] | 2 [0, 9] | 58 [46, 70] | 3 [1, 11] |
| crowns for/against | 0.78/0.22 | 0.02/1.03 | 0.58/0.42 | 0.03/0.97 |
| ours plays/min, Hog %, own half %, leak | 14.15, 17.2, 87, 6.13 | 13.27, 14.4, 89, 2.66 | 12.74, 17.7, 90, 2.79 | 12.23, 15.1, 92, 0.99 |
| FL plays/min, Hog %, own half %, leak | 12.84, 1.4, 99, 37.17 | 14.36, 5.2, 95, 2.86 | 11.28, 4.4, 99, 23.36 | 11.66, 11.2, 93, 4.28 |
v1 diag: requested == executed for all 3373 (general) and 2330 (spec2) FL plays; FL decisions at full elixir
1.8 % / 4.9 % (v0 dev: 17.7 %); per seat ours 1/29 + 0/30 (general), 1/29 + 1/29 (spec2), so no seat effect.
Reading: v0's 78 % / 58 % were wins over a handicapped FL (it saw its elixir rising 10x too slowly and leaked
23-37 elixir a game).  With the observation fixed, both FL checkpoints beat pre_v3 almost every game in crforge.

### What is still not faithful
- Balance: FL's card features / archetype statics are 15.535; crforge plays 16.635.8 stats.
- Timing: units still arrive 20 ticks after the decision (crforge's PLAY_DELAY_TICKS is a constant); "pend" hides
  the bookkeeping, not the delay.  FL main-branch checkpoints were trained with instant deploy; the yes-delay
  branch's Everlight was trained with the real 1 s delay and would be the matching FL for this simulator (not
  cloned; not downloaded per instructions).
- Missing runtimes: attack_state, movement_runtime, effect_states (Ice Spirit / Ice Golem slows), visibility;
  hook-ring events (attack_start/hit, projectile spawn/impact); IceGolemiteDeathArea dropped; no causal groups for
  unit projectiles.  Specialist forms only diagnostic (hero Musketeer's ability is not supported by the adapter).
- IL sampled does not reproduce the human card mix in either version (Musketeer 2-5 % vs 11 %, Hog 6-9 % vs 13 %).
  It loses more to pre_v3 once the multiplier is right (ours 5-5 in v0 -> 10-0 mult only, 9-1 final set, 10-0
  incl. ghost; n = 10 each).  So the change comes from the multiplier field alone; with 0.1x (out of its training
  range) IL kept more elixir in hand (elixir/10 0.31 vs 0.22-0.29) and played more Musketeer (29 vs 10-17 requests).
  The mechanism is not understood; IL is not a reference opponent here.
- No native reference run is possible here (FL's engine needs the Null's Royale APK in an Android VM), so
  faithfulness rests on contract checks and ablations, not on matching FL's native statistics.

## 8. 2026-12-09: FirstLight "Everlight" (yes-delay branch) through adapter v2

Select from code (other modules import these; fl_seat2.py is unchanged):
1. Put the yes-delay tree on the path: `source sim/fl_adapter/env_ev.sh` (FL_ROOT=third_party/FirstLight_CR_yes_delay).
2. `from fl_seat_ev import FLSeatEv, check_code_tree, everlight_selected`; call `check_code_tree()` once.
3. `seat = FLSeatEv(schema, vocab, seat, deck, opp_deck, flags, episode_id, seed)` (same args as FLSeat2; FL_FIX default mult,events,cards,phase; pend/ghost refused).
4. Policy: `load_policy_v4(CKPT, device=...)` from the yes-delay tree (CKPT = third_party/fl_everlight/v15-general-il100-kl5e-2-v80.pt; it applies delay_policy "earliest" itself).
5. Per decision `ob = seat.observation(o, mask)`; act; `seat.plan(actions, o, mask)`; EVERY tick `a, info, rec = seat.due(o, mask)`, after the step `seat.submitted(rec, accepted)`. Scripts: env FL_BRANCH=everlight with fl_exhibition.py (run_exh_ev.sh does it).

### What was fetched (user approval 2026-12-08 for the checkpoint, 2026-12-09 for the branch's Python code)
Source: github.com/Jaasssoooonnnnn/FirstLight_CR, branch yes-delay, commit d29716d57ee32a9d39ff92bf513aea1b0f3f1d23
(Apache-2.0, NOTICE: unaffiliated with Supercell; no APK / game resources in the repo).
- third_party/fl_everlight/: v15-general-il100-kl5e-2-v80.pt (67,338,476 bytes, sha256 39e3a6e9...adf12 = the
  branch's checkpoints/manifest.json), README.md, manifest.json, COMMIT, tree_d29716d.json (GitHub tree listing).
  Checkpoint: schema universal-card-actor-critic-checkpoint.v4, training_stage v4-ppo, update 80, 17.42 M parameters
  (4 transformer layers, LSTM 768, spatial 128, decoder 512), card_runtime_feature_dim 21, extra
  {delay_policy: earliest, inference_delay_offset_max_ms: 200, bins 0..200 ms}, neutralize_pending_ticks_remaining
  True, delay_aware_legality True.  torch.load(weights_only=True) works.
- third_party/FirstLight_CR_yes_delay/: sparse checkout of that commit, only LICENSE, NOTICE, README.md,
  pyproject.toml, docs/*.md, native_runner/**/*.py|json|gz|md (no C++, scripts, checkpoints).  Needed because the
  main tree refuses the checkpoint: load_policy_v4 -> "ValueError: checkpoint model/catalog contract does not match"
  (out/ev/probe_main.txt); with the yes-delay tree it loads (out/ev/probe_ev.txt).  third_party/FirstLight_CR untouched.
  The card / catalog data (native_runner/data) are identical in both branches (15.535 balance).

### What native yes-delay shows and what the adapter does (fl_seat_ev.py docstring has the details)
- Native: a touch at decision d runs at d + max(1, offset) + 20 (+ jitter 0..3 ticks in PPO training).  Until then
  the card stays in the hand, the elixir is unspent and listed as reserved, the slot is blocked; own in-flight
  commands are in observation.pending_actions (tensorizer card features 16-20: pending flag, ticks left [zeroed by
  the checkpoint config], target x, target y, ability flag); opponent commands are hidden until they run.  That is
  crforge's own picture, so v1's "pend" (which hid the in-flight play for the instant-deploy checkpoints) is OFF and
  refused here; FL_FIX = mult,events,cards,phase.
- Delay-aware legality: a slot is legal when affordable at some touch bin k = 0..4 (e0 = raw - reserved plus 1 tick
  of regeneration per bin); crforge opens only slots affordable now, so near-miss slots reuse the last landing tiles
  crforge showed for that card while towers / buildings are unchanged.
- Decoding "earliest": the bin is the first affordable one.  plan() queues the play; due() gives it to crforge at
  d + max(1, offset) + jitter (one command per tick); crforge runs it 20 ticks later = native execution tick.
  Jitter 0..3 (FL_EV_JITTER, default 3 = PPO training), seeded per game and seat.
- fl_exhibition.py: FL_BRANCH=everlight switch, resumable in that mode (finished games skipped, partial diag
  lines dropped).  Without the switch the code path is the v1 one (fl_exhibition_v1.py = file before the change).
- Files (all NEW except fl_exhibition.py): fl_seat_ev.py, fl_diag_ev.py, ev_diag_extra.py, env_ev.sh, run_exh_ev.sh,
  run_dev_ev.sh, run_exh_v2.sh (NOT run; for the coordinator), merge_exh_v2.sh, probes ev_probe_ckpt.py /
  ev_probe_cfg.py / ev_probe_mask.py / ev_probe_closed.py, ev_v1check.sh; outputs in out/ev/.
  fl_exhibition.py was edited in place at 01:58 UTC 12-09 (before the flt batch started at 02:45; fl_seat2.py,
  fl_seat.py, fl_diag.py untouched).  v1 unchanged check (ev_v1check.sh, General, v1 fixes, seed 460000): old and new
  file give identical games.jsonl (minus wall_s) and byte-identical diag.jsonl.

### Diagnostics and dev exhibition (out/ev/dev40, dev40_summary.txt; seeds 460000-460039, our seat g % 2)
pre_v3 L10p (tau 0.08, lock 1.0, opp_info perfect, abilities off) vs Everlight, Hog 2.6 plain mirror, level 11, argmax
(delay "earliest"), jitter 0..3.  Seeds differ from the v1 exhibitions (7000000+), so the v1 column is a reference,
not a paired comparison.
| | Everlight dev40 | v1 General exh | v1 spec2 exh |
|---|---|---|---|
| ours W/L/D (win % [Wilson 95 %]) | 0/40/0 (0 [0, 9]) | 1/59/0 | 2/58/0 |
| crowns for/against per game | 0.00/1.02 | 0.02/1.03 | 0.03/0.97 |
| FL leak per game (elixir) | 1.13 | 2.86 | 4.28 |
| FL plays/min, Hog %, own half % | 11.64, 11.8, 93 | 14.36, 5.2, 95 | 11.66, 11.2, 93 |
| FL decisions at full elixir / WAIT share there | 0.6 % / 91.5 % | 1.8 % / 86.4 % | 4.9 % / 93.5 % |
| ours plays/min, Hog %, leak | 11.82, 14.1, 0.79 | 13.27, 14.4, 2.66 | 12.23, 15.1, 0.99 |
FL requests (1430 decisions with a play): skel 234, spirit 218, golem 217, musk 186, cannon 183, hog 168, log 121,
fireball 103; Hog at the bridge 141 of 168, all executed there.  Action side: executed == requested cell and card for
every accepted play; 1 play dropped (crforge slot still closed 10 ticks after its touch tick), 0 refused by crforge.
P(act) by effective elixir 0.07 (0) ... 0.21 (8), 0.38 (9), 0.47 (10).  18.4 % of decisions show own pending_actions;
mean reserved/10 scalar 0.049 (v1 0: pend hid it).  Delay bins: 1460 at bin 0, 7 at bins 1-4 (near-miss slots were
open in 1.5 % of decisions: 333 slot-decisions with cached tiles, 260 left closed for lack of known tiles).
Decision -> crforge touch 1-4 ticks (1 + jitter), so units run 21-24 ticks after the decision, as in PPO training.
37 decisions had two plays (both given, one tick apart).  cf_closed_affordable (2375 slot-decisions) is crforge
closing every slot between the end of regulation (tick 3600) and the episode end (tick ~3681; ev_probe_closed.py):
not an adapter fault.  One game takes ~170 s wall on 1 CPU thread (Everlight 17.4 M params).

### Still not faithful (ranked by expected effect)
1. Balance: Everlight's card / archetype features are the 15.535 catalogs (identical in both branches); crforge
   plays 16.635.8.  No "card-stat refresh": the checkpoint contract pins catalog_ids (content hashes of the card,
   archetype, effect, mechanic catalogs); edited catalogs make load_policy_v4 refuse the checkpoint, and bypassing
   that would feed stats the network never trained on.  Left as is.
2. Missing runtimes and hook events (attack_state, movement_runtime, effect_states, visibility; attack/projectile
   events; IceGolemiteDeathArea dropped) - unchanged from section 7.
3. Near-miss legality is approximate: crforge does not give landing tiles for an unaffordable card, so cached tiles
   (same towers/buildings) are used; 44 % of near-miss slot-decisions stayed closed.
4. Timing details: jitter 0..3 is PPO-training behaviour (FL's own offline runner touches at +1, no jitter); our
   seat (opp_info perfect) learns of an FL play at crforge command time, as in v1.
5. Level 11 both sides and plain forms (Everlight is a general model; its training levels are not documented here).

### Coordinator: 60-game exhibition (seeds 7000000+g), not run by me
`bash ~/katacr-reproduction/sim/fl_adapter/run_exh_v2.sh` (4 processes x 15 games, ~45 min; ALL_DONE in
out/exh_everlight_v2/p0..3.log; rerun the same command after a restart, finished games are skipped), then
`bash ~/katacr-reproduction/sim/fl_adapter/merge_exh_v2.sh` -> exh_summary_v2.txt.  With the flt batch on 9 CPUs,
4 more processes exceed the 12 CPUs; run it after ALL_DONE_FLT or edit the loop to 3 processes.
