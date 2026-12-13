"""Run the real LiveModelRuntime with ``--policy-backend event`` on a RECORDED game.  No phone, no WDA.

Cached frames of one of our own recorded games stand in for the MJPEG stream and the replay's own plays stand in
for confirmed actions (exactly like verify_live_runtime_flags.py).  Checks the whole chain
perception -> match clock -> opponent-play detector -> event policy -> suggestion, and reports

* clock: backend match time vs the replay clock;
* opponent plays: what the backend's detector fed to the policy vs RoyaleAPI truth (card within 3 s; cell error);
* decisions: for every play the human made, did the backend fire on time / early / never, with which card and cell
  (same definitions as event_policy/joint_eval.py, but through perception instead of ground-truth events);
* contract: every suggestion names the hand slot of the card the policy chose and a legal cell;
* latency of one policy decision.

With ``--session KEY`` (a recorded Training Camp run of perception_truth.B_PAIRS) the frames are the MJPEG frames
the live loop itself saw and the own plays are the bot's logged plays; there is no ground truth for the opponent
there, so only the chain, the contract, the fire rate and the latency are reported.

Usage: verify_event_backend.py --output OUT.json [--game STEM | --session KEY] [--every 2] [--frames N]
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

IOS = Path(__file__).resolve().parent
sys.path.insert(0, str(IOS))


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--game", default="09QPPRV99YVL_GoatedDude67")
  p.add_argument("--session", default=None, help="recorded Training Camp run (key of perception_truth.B_PAIRS)")
  p.add_argument("--hz", type=float, default=2.5, help="--session: frame rate to replay at")
  p.add_argument("--every", type=int, default=2, help="use every n-th cached 5 fps frame (2 = 2.5 fps, like live)")
  p.add_argument("--frames", type=int, default=100000)
  p.add_argument("--unit-postprocess", default="anchor_deck")
  p.add_argument("--event-tau", type=float, default=None)
  p.add_argument("--event-opp-plays", default="detector", choices=("detector", "detector+presence", "none"))
  p.add_argument("--blind-after-own", type=float, default=0.0,
                 help="emulate the live loop: for this many seconds after each own play the frame is not processed "
                      "(our play is being verified)")
  p.add_argument("--arena-looks", action="store_true", help="run the arena-only look on those frames (--event-arena-looks)")
  p.add_argument("--threat-shield", action="store_true", help="opt-in --event-threat-shield (ios/threat_shield.py)")
  p.add_argument("--output", type=Path, required=True)
  args = p.parse_args()
  import perception_extract as X
  import perception_truth as T
  X.offline_environment()
  import cv2
  import training_camp_live as live
  if args.session:
    _split, live_dir = T.B_PAIRS[args.session]
    w0, w1, bot = T.load_bot_plays(live_dir)
    own = sorted((q.place_wall, q.card, q.cell) for q in bot if q.cell and q.slot and q.card)
    opp_truth, game, source = [], None, args.session
    frames_iter = lambda: X.mjpeg_frames([str(T.PHONE_DATA / args.session)], w0, w1, fps=args.hz)
  else:
    games = {g.stem: g for g in T.load_user_games(with_sar=False)}
    game = games[args.game]
    source = T.U_GAMES[args.game][1]
    cache = T.DEFAULT_CACHE / f"frames_{source}"
    own = sorted((q.wall, q.card, q.cell) for q in game.team_plays() if q.cell is not None)
    opp_truth = sorted((q.t_sec, q.card, q.cell) for q in game.plays if q.side != "team")
    frames_iter = lambda: X.cached_frames(cache, game.walls[0] + 20, game.walls[-1], every=args.every)
  tau = live.DEFAULT_EVENT_TAU if args.event_tau is None else args.event_tau
  report = {"schema": "katacr.event_backend_offline/v1", "phone_used": False,
            "game": None if args.session else args.game, "source": source,
            "every": args.every, "tau": tau, "threat_shield": bool(args.threat_shield), "card_ckpt": str(live.DEFAULT_EVENT_CARD_CKPT),
            "timing_ckpt": str(live.DEFAULT_EVENT_TIMING_CKPT)}
  with live.LiveModelRuntime(
      source_root=live.DEFAULT_SOURCE_ROOT, checkpoint_root=live.DEFAULT_CHECKPOINT_ROOT,
      paddleocr_root=live.DEFAULT_PADDLEOCR_ROOT, policy_dir=live.DEFAULT_CHECKPOINT_ROOT / live.shadow.DEFAULT_POLICY_RELATIVE,
      policy_epoch=3, rtg=3.0, torch_device="auto", decision_stride=1, fast_hand_confirmation=True,
      policy_frame_cache=False, timer_ocr_schedule=True, hand_art_veto=True, unit_postprocess=args.unit_postprocess,
      policy_backend="event", event_arena_looks=args.arena_looks,
      event_policy={"card_ckpt": live.DEFAULT_EVENT_CARD_CKPT, "timing_ckpt": live.DEFAULT_EVENT_TIMING_CKPT,
                    "tau": tau, "allow_full_arena": False, "opp_plays": args.event_opp_plays,
                    "threat_shield": bool(args.threat_shield)}) as runtime:
    backend = runtime.policy
    report["runtime_policy_backend"] = runtime.runtime_info.get("policy_backend")
    warm = cv2.imread(str(live.DEFAULT_WARMUP_IMAGE), cv2.IMREAD_COLOR)
    report["prewarm"] = {k: v for k, v in runtime.prewarm(warm).items() if k in ("perception_ticks", "policy_jit_warmed")}
    runtime.reset_episode("event-backend-offline")
    runtime.sar.known_deck_card_corrector.verified_cycle = None     # human replay plays bypass begin/confirm
    t0 = time.monotonic()
    first_wall = None
    k = ready = 0
    reasons, ticks, bad_contract, policy_ms, clock_err = {}, [], [], [], []
    shield_kinds, shield_overrides, suggestions = {}, [], 0
    blind_frames, arena_looks = 0, []
    for i, (wall, image) in enumerate(frames_iter()):
      if i >= args.frames:
        break
      first_wall = wall if first_wall is None else first_wall
      now = t0 + (wall - first_wall)
      while k < len(own) and own[k][0] <= wall:
        if backend.clock.offset is not None:                         # plays before the first usable frame have no clock
          runtime.note_own_play(own[k][1], own[k][2], t0 + (own[k][0] - first_wall))
        k += 1
      frame = live.shadow.CapturedFrame(frame_id=i + 1, image=image, captured_monotonic=now, capture_ms=0.0)
      if args.blind_after_own > 0 and any(0 <= wall - w < args.blind_after_own for w, _c, _cell in own[:k]):
        blind_frames += 1
        look = runtime.observe_arena_only(frame)                     # None unless --arena-looks
        if look is not None:
          arena_looks.append(look)
        continue
      tick = runtime.process(frame)
      reason = runtime.last_perception_diagnostics.get("readiness_reason")
      reasons[reason] = reasons.get(reason, 0) + 1
      if tick is None:
        continue
      ready += 1
      started = time.perf_counter()
      _alignment, suggestion = runtime.append_and_suggest(tick)
      policy_ms.append((time.perf_counter() - started) * 1000.0)
      d = backend.last_decision
      true_t = game.game_time(wall) if game is not None else (d["t"] if d is not None else 0.0)
      if d is not None:
        if game is not None:
          clock_err.append(d["t"] - true_t)
        ticks.append({"t": true_t, "p": d["p_play"], "play": bool(d["play"]), "card": d["card"], "x": d["x"], "y": d["y"]})
        sh = d.get("threat_shield")
        if sh is not None:
          shield_kinds[sh["kind"]] = shield_kinds.get(sh["kind"], 0) + 1
      if suggestion is not None:
        suggestions += 1
        cards = list(tick.info["cards"])
        want = suggestion["threat_shield"]["card"] if "threat_shield" in suggestion else d["card"]
        if "threat_shield" in suggestion:
          shield_overrides.append({"t": round(true_t, 2), "card": want, "x": suggestion["x"], "y": suggestion["y"],
                                   "model_play": suggestion["threat_shield"]["model_play"],
                                   "model_card": suggestion["threat_shield"]["model_card"],
                                   "value": suggestion["threat_shield"]["value"], "lane": suggestion["threat_shield"]["lane"]})
        ok = (cards[int(suggestion["slot"])] == want and suggestion["delay"] == 0
              and 0 <= suggestion["x"] <= 17 and 0 <= suggestion["y"] <= 31
              and (suggestion["y"] >= live.MIN_LIVE_OWN_Y or want in live.ENEMY_HALF_TARGET_CARDS))
        if not ok:
          bad_contract.append({"t": true_t, "suggestion": {q: suggestion[q] for q in ("slot", "x", "y", "delay")}, "cards": cards})
    # ---- opponent plays: detector vs truth
    det = list(backend.opp_plays)
    used, hit, cell_err = set(), 0, []
    for t, card, x, y in det:
      j = next((j for j, (tt, tc, _c) in enumerate(opp_truth) if j not in used and tc == card and abs(tt - t) <= 3.0), None)
      if j is not None:
        used.add(j); hit += 1
        if opp_truth[j][2] is not None:
          cell_err.append(max(abs(opp_truth[j][2][0] - x), abs(opp_truth[j][2][1] - y)))
    in_window = [q for q in opp_truth if ticks and ticks[0]["t"] <= q[0] <= ticks[-1]["t"]]
    report["opponent_plays"] = {"truth_in_window": len(in_window), "detected": len(det), "matched": hit,
                                "precision": round(hit / max(len(det), 1), 3), "recall": round(hit / max(len(in_window), 1), 3),
                                "median_cell_error": statistics.median(cell_err) if cell_err else None}
    # ---- decisions vs the human's plays (first fire since the previous own play)
    plays = [(game.game_time(w), c, cell) for w, c, cell in own] if game is not None else \
            [(t, c, (x, y)) for t, c, x, y in backend.own_plays]
    report["detected_opponent_cards"] = sorted({c for _t, c, _x, _y in det})
    report["fired_cards"] = {c: sum(1 for q in ticks if q["play"] and q["card"] == c) for c in sorted({q["card"] for q in ticks if q["play"]})}
    out = {"plays": 0, "on_time_1s": 0, "on_time_2s": 0, "early_2s": 0, "late": 0, "card_right_when_on_time_2s": 0,
           "all_right_2s": 0}
    prev = ticks[0]["t"] if ticks else 0.0
    for t_play, card, cell in plays:
      seg = [q for q in ticks if prev < q["t"] <= t_play]
      if ticks and t_play > ticks[0]["t"] and seg:
        out["plays"] += 1
        fire = next((q for q in seg if q["play"]), None)
        if fire is None:
          out["late"] += 1
        else:
          lead = t_play - fire["t"]
          out["on_time_1s"] += lead <= 1.0
          if lead <= 2.0:
            out["on_time_2s"] += 1
            right = fire["card"] == card
            out["card_right_when_on_time_2s"] += right
            out["all_right_2s"] += right and max(abs(fire["x"] - cell[0]), abs(fire["y"] - cell[1])) <= 1
          else:
            out["early_2s"] += 1
      prev = t_play
    report["decisions_vs_human"] = out
    report["blind_emulation"] = {
      "seconds_after_own_play": args.blind_after_own, "frames_not_processed": blind_frames, "arena_looks": len(arena_looks),
      "arena_look_errors": sum(1 for q in arena_looks if "error" in q),
      "arena_look_ms_median": round(statistics.median(q["ms"] for q in arena_looks if "ms" in q), 1) if any("ms" in q for q in arena_looks) else None,
      "opponent_plays_from_arena_looks": sum(q.get("plays", 0) for q in arena_looks),
      "opponent_play_sources": dict(getattr(backend.opp_detector, "sources", {}))}
    report.update(
      frames=i + 1, ready=ready, readiness=reasons, decisions=len(ticks), fires=sum(q["play"] for q in ticks),
      suggestions=suggestions, threat_shield_kinds=shield_kinds, threat_shield_overrides=shield_overrides,
      own_plays_given_to_policy=len(backend.own_plays), own_plays_in_replay=len(own),
      contract_violations=bad_contract[:5], contract_violation_count=len(bad_contract),
      clock_error_seconds={"median": round(statistics.median(clock_err), 3), "min": round(min(clock_err), 3),
                           "max": round(max(clock_err), 3)} if clock_err else None,
      policy_ms={"median": round(statistics.median(policy_ms), 1), "max": round(max(policy_ms), 1)} if policy_ms else None)
  args.output.write_text(json.dumps(report, indent=1, default=str))
  print(json.dumps(report, default=str))
  assert report["contract_violation_count"] == 0, "a suggestion broke the slot / cell contract"


if __name__ == "__main__":
  main()
