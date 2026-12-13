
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
