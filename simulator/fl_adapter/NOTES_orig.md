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
