"""Summarise the overnight Training Camp A/B games per arm (read-only).

Per game, from the live runner's events.jsonl (local, non-synced folder):
battle length (last game time), executed plays, plays per minute, share of
decisions at full elixir, lane-entry response (same definition as
``analyze_policy_reactivity.py``: an enemy troop newly on our side of a
lane, answered by our play in that lane on our half; play time = decision
frame + 1.31 s), and how often each opt-in rule acted.  Writes JSON + a short
Markdown table.  No phone, no network.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

IOS = Path(__file__).resolve().parent
sys.path.insert(0, str(IOS))

import analyze_policy_reactivity as A  # noqa: E402
import perception_truth as T  # noqa: E402

TAP_S = 1.31


def game_metrics(live_dir: Path) -> Dict[str, Any]:
  path = live_dir / "events.jsonl"
  out: Dict[str, Any] = {"events": path.exists()}
  if not path.exists():
    return out
  ticks = []
  skipped = Counter()
  for line in path.open():
    try:
      e = json.loads(line)
    except json.JSONDecodeError:
      continue
    if e.get("event") == "decision_tick" and e.get("captured_at"):
      ticks.append(e)
    elif e.get("event") == "frame_skipped":
      skipped[((e.get("card_correction") or {}).get("reason")) or e.get("readiness_reason") or "other"] += 1
  out["frames_skipped"] = dict(skipped)
  # "stuck": the hand corrector refused most frames (bot could not play)
  out["stuck"] = sum(skipped.values()) > 2 * max(1, len(ticks))
  if not ticks:
    out["decision_ticks"] = 0
    return out
  timeline, plays = [], []
  full_elixir = 0
  spell = Counter()
  threat_applied = 0
  threat_reasons = Counter()
  rejected = Counter()
  cards = Counter()
  for e in ticks:
    t = T.iso(e["captured_at"])
    units = [(u.get("name"), int(u.get("bel", 1)), float(u["xy_cell"][0]), float(u["xy_cell"][1]))
             for u in (e.get("opponent_perception") or {}).get("policy_units", [])
             if not u.get("is_tower") and u.get("xy_cell")]
    timeline.append((t, A.threats(units)))
    full_elixir += int(e.get("elixir") or 0) >= 10
    if e.get("execution"):
      c = e.get("effective_candidate") or e.get("raw_candidate")
      card = e["cards"][int(c["slot"])]
      cards[card] += 1
      plays.append((t + TAP_S, card, float(c["x"]), float(c["y"])))
    if e.get("candidate_rejected"):
      rejected[e["candidate_rejected"]] += 1
    st_ = e.get("spell_targeting")
    if st_:
      spell[st_.get("action", "error")] += 1
    tr = e.get("threat_release")
    if tr:
      if tr.get("applied"):
        threat_applied += 1
      else:
        threat_reasons[tr.get("reason") or "error"] += 1
  minutes = max(1e-6, (T.iso(ticks[-1]["captured_at"]) - T.iso(ticks[0]["captured_at"])) / 60)
  out.update(decision_ticks=len(ticks), last_game_time=ticks[-1].get("game_time"), executed=len(plays),
             plays_per_min=round(len(plays) / minutes, 2), full_elixir_share=round(full_elixir / len(ticks), 3),
             cards=dict(cards), rejected=dict(rejected), spell_actions=dict(spell),
             threat_released=threat_applied, threat_not_released=dict(threat_reasons),
             lane_entry=A.onset_responses(timeline, plays))
  return out


def summarise(ledger: Path, live_root: Path) -> Dict[str, Any]:
  rows = [json.loads(line) for line in ledger.open() if line.strip()]
  games = [r for r in rows if r.get("game")]
  per_arm: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
  for r in games:
    m = game_metrics(live_root / r["game"])
    per_arm[r["arm"]].append({**{k: r.get(k) for k in ("game", "status", "error", "ok", "battle_played")}, **m})
  out: Dict[str, Any] = {"games": len(games), "stopped": [r for r in rows if r.get("event") == "driver_stopped"],
                         "arms": {}}
  for arm, gs in per_arm.items():
    played = [g for g in gs if (g.get("decision_ticks") or 0) >= 5 and not g.get("stuck")]
    onsets = sum(g["lane_entry"]["onsets"] for g in played)
    def pooled(key):
      num = sum(round((g["lane_entry"][key] or 0) * g["lane_entry"]["onsets"]) for g in played if g["lane_entry"]["onsets"])
      return round(num / onsets, 3) if onsets else None
    lengths = [g["last_game_time"] for g in played if g.get("last_game_time") is not None]
    out["arms"][arm] = {
      "games": len(gs), "battles": len(played),
      "stuck_hand_rejected": sum(bool(g.get("stuck")) for g in gs),
      "failed_closed": sum(g.get("status") == "failed_closed" for g in gs),
      "battle_length_s_median": st.median(lengths) if lengths else None,
      "battle_length_s_mean": round(st.mean(lengths), 1) if lengths else None,
      "plays_per_min_mean": round(st.mean(g["plays_per_min"] for g in played), 2) if played else None,
      "full_elixir_share_mean": round(st.mean(g["full_elixir_share"] for g in played), 3) if played else None,
      "lane_entries": onsets,
      "answered_within_2s": pooled("answered_within_2s"),
      "answered_within_4s": pooled("answered_within_4s"),
      "answered_within_8s": pooled("answered_within_8s"),
      "threat_released_total": sum(g.get("threat_released", 0) for g in played),
      "spell_actions_total": dict(sum((Counter(g.get("spell_actions", {})) for g in played), Counter())),
      "musketeer_plays_per_game": round(sum(g["cards"].get("musketeer", 0) for g in played) / len(played), 2) if played else None,
    }
  out["per_game"] = {arm: gs for arm, gs in per_arm.items()}
  return out


def markdown(s: Dict[str, Any]) -> str:
  lines = ["| 组 | 局数 | 卡死局 | 有效对局 | 时长中位(s) | 每分钟出牌 | 满圣水占比 | 进路 4 s 内应对 | 8 s 内 | 放行次数 | 法术规则 | 火枪手/局 |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
  for arm, a in s["arms"].items():
    lines.append(f"| {arm} | {a['games']} | {a['stuck_hand_rejected']} | {a['battles']} | {a['battle_length_s_median']} | {a['plays_per_min_mean']} | "
                 f"{a['full_elixir_share_mean']} | {a['answered_within_4s']} | {a['answered_within_8s']} | "
                 f"{a['threat_released_total']} | {a['spell_actions_total']} | {a['musketeer_plays_per_game']} |")
  return "\n".join(lines)


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--ledger", type=Path, default=IOS / "test_out/overnight_20261109/ledger.jsonl")
  p.add_argument("--live-root", type=Path, default=Path("/Users/leyanwang/tools/KataCR-phone-data/overnight_20261109/live"))
  p.add_argument("--output", type=Path, default=IOS / "test_out/overnight_20261109/SUMMARY.json")
  args = p.parse_args(argv)
  s = summarise(args.ledger, args.live_root)
  args.output.write_text(json.dumps(s, indent=1))
  print(markdown(s))
  print(json.dumps({"games": s["games"], "stopped": s["stopped"]}))


if __name__ == "__main__":
  main()
