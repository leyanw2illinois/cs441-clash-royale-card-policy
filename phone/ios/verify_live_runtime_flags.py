"""Exercise the real LiveModelRuntime with the opt-in perception flags offline.

No phone, no WDA: cached dev-game frames stand in for the MJPEG stream and
the replay's own plays stand in for confirmed actions.  Checks that prewarm,
per-frame process(), note_own_play(), policy observation/suggestion and the
hand veto run end to end with --hand-art-veto and --unit-postprocess, and
that policy units keep the author's format.
"""
import argparse
import json
import sys
import time
from pathlib import Path

IOS = Path(__file__).resolve().parent
sys.path.insert(0, str(IOS))


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--unit-postprocess", default="anchor_deck")
  p.add_argument("--policy-dir", type=Path, default=None)
  p.add_argument("--policy-epoch", type=int, default=3)
  p.add_argument("--frames", type=int, default=80)
  p.add_argument("--spell-targeting", default=None, choices=("fireball", "log", "both"))
  p.add_argument("--threat-release", default=None, choices=("timing", "lane"))
  p.add_argument("--output", type=Path, required=True)
  args = p.parse_args()
  import perception_extract as X
  import perception_truth as T
  X.offline_environment()
  import cv2
  import training_camp_live as live
  policy_dir = args.policy_dir or (live.DEFAULT_CHECKPOINT_ROOT / live.shadow.DEFAULT_POLICY_RELATIVE)
  game = [g for g in T.load_user_games(with_sar=False) if g.stem == "09QPPRV99YVL_GoatedDude67"][0]  # dev
  plays = sorted((p.wall, p.card, p.cell) for p in game.team_plays())
  report = {"schema": "katacr.live_runtime_flag_smoke/v1", "phone_used": False, "policy_dir": str(policy_dir),
            "unit_postprocess": args.unit_postprocess, "spell_targeting": args.spell_targeting,
            "threat_release": args.threat_release}
  with live.LiveModelRuntime(
      source_root=live.DEFAULT_SOURCE_ROOT, checkpoint_root=live.DEFAULT_CHECKPOINT_ROOT,
      paddleocr_root=live.DEFAULT_PADDLEOCR_ROOT, policy_dir=policy_dir, policy_epoch=args.policy_epoch,
      rtg=3.0, torch_device="auto", decision_stride=1, fast_hand_confirmation=True,
      policy_frame_cache=False, timer_ocr_schedule=True, hand_art_veto=True,
      unit_postprocess=args.unit_postprocess, spell_targeting=args.spell_targeting,
      threat_release=args.threat_release) as runtime:
    report["runtime_info"] = {k: runtime.runtime_info.get(k)
                              for k in ("hand_art_contradiction_veto", "unit_postprocess", "spell_targeting",
                                        "threat_release")}
    warm = cv2.imread(str(live.DEFAULT_WARMUP_IMAGE), cv2.IMREAD_COLOR)
    report["prewarm"] = {k: v for k, v in runtime.prewarm(warm).items() if k in ("perception_ticks", "policy_jit_warmed")}
    runtime.reset_episode("smoke")
    # The human's replay plays bypass the cycle's begin/confirm protocol, so
    # the verified deck cycle (not under test here) would rightly stop.
    runtime.sar.known_deck_card_corrector.verified_cycle = None
    t0 = time.monotonic()
    k = ready = suggestions = leaked = 0
    reasons = {}
    spell = {"decisions": 0, "actions": {}, "ms": [], "max_targets": 0}
    threat = {"checked": 0, "applied": 0, "reasons": {}, "lanes_seen": 0}
    frames = X.cached_frames(T.DEFAULT_CACHE / "frames_rec1", game.walls[0] + 20, game.walls[-1], every=2)
    first_wall = None
    for i, (wall, image) in enumerate(frames):
      if i >= args.frames:
        break
      first_wall = first_wall if first_wall is not None else wall
      now = t0 + (wall - first_wall)
      while k < len(plays) and plays[k][0] <= wall:
        runtime.note_own_play(plays[k][1], plays[k][2], t0 + (plays[k][0] - first_wall))
        k += 1
      captured = live.shadow.CapturedFrame(frame_id=i + 1, image=image, captured_monotonic=now, capture_ms=0.0)
      tick = runtime.process(captured)
      reason = runtime.last_perception_diagnostics.get("readiness_reason")
      reasons[reason] = reasons.get(reason, 0) + 1
      if tick is None:
        continue
      ready += 1
      leaked += any(set(u) - {"xy", "cls", "bel", "body", "bar1", "bar2"} for u in tick.state["unit_infos"])
      _alignment, suggestion = runtime.append_and_suggest(tick)
      suggestions += suggestion is not None
      if runtime.threat_rule is not None and suggestion is not None:
        # the decision loop applies the rule to the real live-format candidate
        card = list(tick.info["cards"])[int(suggestion["slot"])]
        released, proof = runtime.threat_rule.apply(suggestion, card, live_delay_bound=8, now=now)
        threat["checked"] += 1
        threat["applied"] += bool(proof["applied"])
        threat["lanes_seen"] += bool(proof.get("lanes"))
        threat["reasons"][proof.get("reason")] = threat["reasons"].get(proof.get("reason"), 0) + 1
        assert released["slot"] == suggestion["slot"] and (not proof["applied"] or released["delay"] == 0)
      if runtime.spell_rule is not None:
        # the decision loop asks right after the policy; same clock as capture
        for card, cell, min_y in (("fireball", (14, 9), 0), ("the-log", (14, 17), 17)):
          if runtime.spell_rule.applies(card):
            started = time.perf_counter()
            d = runtime.spell_rule.decide(card, cell, decision_monotonic=now + 0.4, min_y=min_y)
            spell["ms"].append((time.perf_counter() - started) * 1000.0)
            spell["decisions"] += 1
            spell["actions"][f"{card}:{d.action}"] = spell["actions"].get(f"{card}:{d.action}", 0) + 1
            spell["max_targets"] = max(spell["max_targets"], d.targets)
            assert d.cell is None or d.cell[1] >= min_y
    report.update(frames=i, ready=ready, suggestions=suggestions, readiness=reasons,
                  policy_units_with_extra_keys=leaked,
                  unit_postprocess_stats=dict(runtime.unit_pp.pp.stats) if runtime.unit_pp else None,
                  corrector_veto=runtime.sar.known_deck_card_corrector.art_contradiction_veto)
    if spell["ms"]:
      ms = sorted(spell.pop("ms"))
      spell["decide_ms_median"] = round(ms[len(ms) // 2], 2)
      spell["decide_ms_max"] = round(ms[-1], 2)
      report["spell_targeting_decisions"] = spell
    if threat["checked"]:
      report["threat_release_decisions"] = threat
  args.output.write_text(json.dumps(report, indent=1, default=str))
  print(json.dumps(report, default=str))


if __name__ == "__main__":
  main()
