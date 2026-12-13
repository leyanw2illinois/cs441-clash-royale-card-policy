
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
