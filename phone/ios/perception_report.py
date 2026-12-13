"""Render a perception benchmark JSON as a short Chinese Markdown report."""
from __future__ import annotations

from typing import Any, Dict, List


def _pct(v) -> str:
  return "—" if v is None else f"{100 * v:.1f}%"


def _num(v, nd=0) -> str:
  if v is None:
    return "—"
  return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def _table(header: List[str], rows: List[List[str]]) -> str:
  out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
  out += ["| " + " | ".join(r) + " |" for r in rows]
  return "\n".join(out)


def _hand_section(result: Dict[str, Any]) -> str:
  lines = ["## 手牌", "",
           "真值：U = 回放出牌序列推算的 8 张循环手牌；B = 机器人两次出牌之间多数严格读数（这段时间手牌不可能变）。",
           "L = 实测每次出牌存下的 before/between/after 全分辨率截图，真值取该次出牌的已验证卡序（出牌前手牌 / 确认后手牌）。",
           "阶段：steady = 正常；held = 出牌前（人拖牌 2 秒 / 机器人选中 0.8 秒 / L 的 between 截图）；refill = 己方出牌后 1.5 秒（该格本来就会是空/动画）。",
           "\"读成空\"在 steady 阶段才算误读；误接受 = 严格接受但四张可出手牌与真值不同。", ""]
  rows = []
  for key, fam in result["hand"].items():
    variant, split = key.split(":")
    for name, label in (("user_games_U", "U 用户对局"), ("bot_recordings_B", "B 机器人录像"),
                        ("live_screenshots_L", "L 实测截图")):
      m = fam.get(name) or {}
      for phase in ("steady", "held", "refill"):
        p = m.get(phase)
        if not p:
          continue
        rows.append([variant, split, label, phase, _num(p["frames"]), _pct(p["accept_rate"]),
                     _pct(p["raw_empty_frame_rate"]), _pct(p["raw_duplicate_rate"]),
                     f"{p['false_accept_hand']} ({_pct(p['false_accept_rate_of_accepted'])})"])
  lines.append(_table(["方案", "划分", "数据", "阶段", "帧", "严格接受", "任一格读成空", "重复读", "误接受（占接受）"], rows))
  lines.append("")
  rows = []
  for key, fam in result["hand"].items():
    variant, split = key.split(":")
    for name, label in (("user_games_U", "U"), ("bot_recordings_B", "B")):
      m = fam.get(name) or {}
      r = m.get("recovery_after_own_play") or {}
      acc = m.get("steady_slot_raw_accuracy") or []
      if not r.get("plays"):
        continue
      rows.append([variant, split, label, _num(r.get("plays")), _num(r.get("recovered")), _num(r.get("p50"), 2),
                   _num(r.get("p90"), 2), _pct(r.get("within_2.0s")), " / ".join(_pct(a) for a in acc)])
  lines.append(_table(["方案", "划分", "数据", "己方出牌", "恢复", "恢复 p50 秒", "p90 秒", "2 秒内",
                       "steady 每格原始准确率（Next, 1–4）"], rows))
  return "\n".join(lines)


def _unit_section(result: Dict[str, Any]) -> str:
  lines = ["## 场上单位（用户对局，回放出牌为真值；实战同款配置，2.5 Hz）", "",
           "部署召回：回放每次出牌后 3 秒内（法术/矿工等更长），出牌格附近（2.5 格，单位开始移动后 4 格）是否检测到任意单位 / 正确类别 / 正确类别且归属方正确。",
           "卡组一致性：我方单位只能来自我方 8 张卡；对局双方卡组已知，所以只属于一方卡组的类别可用来检查归属方（假设类别对）。", ""]
  rows = []
  for key, u in result["units"].items():
    variant, split = key.split(":")
    d = u["deploy_events"]
    for side, label in (("team", "我方"), ("opponent", "对方")):
      s = d[side]
      rows.append([variant, split, label, _num(s["events"]), _pct(s["near_any_recall"]), _pct(s["class_recall"]),
                   _pct(s["class_and_side_recall"]), _pct(s["side_accuracy_of_class_matched_obs"])])
  lines.append(_table(["方案", "划分", "出牌方", "事件", "附近有单位", "类别对", "类别+归属对", "类别对时归属方准确率（逐帧）"], rows))
  lines.append("")
  rows = []
  for key, u in result["units"].items():
    variant, split = key.split(":")
    c, t = u["deck_consistency"], u["track_stability"]
    rows.append([variant, split, _pct(c["side_accuracy_on_deck_identifiable_units(unit-weighted)"]),
                 _pct(c["our_only_units_seen_as_opponent_rate(unit-weighted)"]),
                 _pct(c["side0_implausible_rate(unit-weighted)"]), _pct(c["side1_implausible_rate(unit-weighted)"]),
                 f"{t['tracks_changing_class']}/{t['tracks']}", _pct(t["obs_disagreeing_with_track_majority_class"])])
  lines.append(_table(["方案", "划分", "可判归属单位的归属准确率", "我方专有单位被判对方", "我方单位类别不在我方卡组",
                       "对方单位类别不在对方卡组", "中途改类别的跟踪", "与跟踪多数类别不同的观测"], rows))
  ub = result.get("units_bot_recordings") or {}
  if ub:
    lines += ["", "机器人自己打的 10 月录像（实战同款 MJPEG 画面；真值只有机器人自己的出牌：卡、格子、放置时间）：", ""]
    rows = []
    for key, u in ub.items():
      variant, split = key.split(":")
      t = u["team"]
      rows.append([variant, split, _num(t["events"]), _pct(t["class_recall"]), _pct(t["class_and_side_recall"]),
                   _pct(t["side_accuracy_of_class_matched_obs"]), _pct(u["side0_implausible_rate(unit-weighted)"]),
                   _num(u["side0_units"])])
    lines.append(_table(["方案", "划分", "己方出牌", "类别对", "类别+归属对", "类别对时归属方准确率", "我方单位类别不在我方卡组", "我方单位数"], rows))
  for key, u in result["units"].items():
    if key.startswith("baseline:"):
      c = u["deck_consistency"]
      lines += ["", f"`{key}` 我方侧最常见的不可能类别：{c['top_implausible_side0']}",
                f"`{key}` 对方侧最常见的不可能类别：{c['top_implausible_side1']}"]
      conf = u["deploy_events"]["confusion_expected_vs_most_common_near"]
      lines += ["", f"`{key}` 主要类别混淆（期望 → 出牌格附近最常见类别）："]
      for exp, preds in conf.items():
        if sum(preds.values()) >= 4:
          lines.append(f"- {exp}: {preds}")
  return "\n".join(lines)


def _other_section(result: Dict[str, Any]) -> str:
  lines = ["## 圣水、计时、速度", ""]
  rows = []
  for split, o in result["elixir_timer_speed"].items():
    e, t = o["elixir"], o["timer"]
    rows.append([split, _num(o["frames"]), _pct(e["single"]["consistent_rate"]), _pct(e["double"]["consistent_rate"]),
                 _pct(e["all"]["gross_error_rate(>=2)"]), _pct(e["all"]["unreadable_rate"]),
                 _pct(t["correct_rate(<=1s)"]), _pct(t["wrong_rate(>2s)"]), _pct(t["unreadable_rate"])])
  lines.append(_table(["划分", "帧", "圣水一致（单倍）", "圣水一致（双倍）", "圣水差≥2", "圣水读不出",
                       "计时正确(≤1秒)", "计时错(>2秒)", "计时读不出"], rows))
  lines += ["", "圣水真值：回放己方出牌 + 已知卡费，按 2.8 秒/点（120 秒后双倍、240 秒后三倍）推算，±0.5 秒对齐容差；起始值 6.0 和三倍开始时间都在开发集上拟合。",
            "计时真值：每局计时读数拟合的单一时钟偏移（与回放出牌时间一致 ±1 秒），逐帧对照。", ""]
  for split, o in result["elixir_timer_speed"].items():
    rows = [[k, _num(v["n"]), _num(v["p50"], 1), _num(v["p90"], 1), _num(v["mean"], 1)] for k, v in o["speed_ms"].items()]
    lines += [f"本机每阶段耗时（{split}，毫秒）：", "", _table(["阶段", "帧", "p50", "p90", "均值"], rows), ""]
  return "\n".join(lines)


def _live_section(result: Dict[str, Any]) -> str:
  lines = ["## 训练营实测日志（无图像真值，只统计）", ""]
  rows = []
  for run, m in result["live_runs"].items():
    lw = m["log_warnings"]
    rows.append([run.replace("training_camp_live_", ""), m["split"], _num(m["frames_perceived"]),
                 _pct(m["skipped_rate_of_perceived"]), _pct(m["skipped_during_battle_rate"]),
                 f"{lw['duplicate_card_warning']}（哨兵 {lw['duplicate_card_is_corrector_sentinel']}）",
                 _num(lw["author_bel_correction"]), f"{lw['bar_body_class_mismatch']}/{lw['bar_body_side_mismatch']}",
                 _num(m["opponent_raw_distinct_classes"]), str(m["our_deck_classes_as_opponent_raw_boxes"]),
                 _num(m["verification"]["verification_ms"]["p50"], 0)])
  lines.append(_table(["实测", "划分", "感知帧", "整帧作废", "其中对局中", "\"两张同卡\"警告", "归属方纠正",
                       "血条/身体 类别/归属 不一致", "对方原始类别数", "我方卡组类别被判对方（原始框次数）", "出牌确认 p50 毫秒"], rows))
  return "\n".join(lines)


def render(result: Dict[str, Any]) -> str:
  head = [f"# 离线感知基准（{result.get('generated_at', '')}）", "",
          "完全离线：未连接手机/WDA/网络，未修改原始权重或作者源码。划分固定在 `perception_truth.py`，"
          "开发集用于调参，留出集只用于最终报告。", ""]
  parts = head
  if result.get("hand"):
    parts += [_hand_section(result), ""]
  if result.get("units"):
    parts += [_unit_section(result), ""]
  if result.get("elixir_timer_speed"):
    parts += [_other_section(result), ""]
  if result.get("live_runs"):
    parts += [_live_section(result), ""]
  return "\n".join(parts)
