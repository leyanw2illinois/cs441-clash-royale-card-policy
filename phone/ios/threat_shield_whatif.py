"""Offline what-if of the threat shield (ios/threat_shield.py) on the logged Training Camp games of 2026-11-14.

For every logged decision tick (a tick exists only when the bot was free to act, so each tick is an opportunity) the
shield is fed the logged enemy units, hand, elixir and the model's card probabilities, and its decision is compared
with what the log shows.  PER-TICK COUNTERFACTUAL with the enemy trajectory held fixed: the opponent did not react to
the shield's plays, our towers did not change, and after a shield play the bot would have been blind for ~4 s.
Nothing here measures outcomes (tower damage, wins); do not read the numbers as gains.

Threat episodes and big pushes follow analysis_night_20261114/q3_q5_q6_threats.py: units of the 7 trainer classes
seen on >= 2 ticks of the game, ticks with such a unit at y >= 14.5, merged when < 3 s apart (or the next tick right
after an own play); episode cost = sum of the classes' costs (bats 0); big push = cost >= 9.

  threat_shield_whatif.py [--root test_out/night_20261114] [--out test_out/threat_shield_whatif_20261115]
"""
from __future__ import annotations

import argparse
import collections
import datetime
import glob
import json
import math
import os
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import threat_shield as ts  # noqa: E402

COST_Q3 = {"giant": 5, "balloon": 5, "night-witch": 4, "dark-prince": 4, "electro-wizard": 4, "firecracker": 3,
           "bat": 0, "bat-evolution": 0}
CANON = {"bat-evolution": "bat"}
THREAT_Y, MERGE_GAP, BIG = 14.5, 3.0, 9
BLIND_S = 4.0
TRAINER = {"giant", "balloon", "night-witch", "dark-prince", "electro-wizard", "firecracker", "bats"}
EXAMPLES = [("b5_r3_looks", 46, 58), ("b3_r2_pres", 63, 85), ("b2_r3_looks", 88, 104), ("b4_r4_looks", 34, 54),
            ("b4_r6_tlo", 79, 98)]


def _ts(s):
  return datetime.datetime.fromisoformat(s).timestamp()


def load_game(d):
  """decision ticks of one game (same fields and time base as analysis_night_20261114/parse_games.py)."""
  ticks = []
  for line in open(os.path.join(d, "events.jsonl")):
    e = json.loads(line)
    if e.get("event") != "decision_tick":
      continue
    dec = e.get("event_policy_decision") or {}
    cards = e.get("cards") or []
    op = e.get("opponent_perception") or {}
    units = [(u["name"], float(u["xy_cell"][0]), float(u["xy_cell"][1])) for u in op.get("policy_units", [])
             if u.get("side") == "opponent" and not u.get("is_tower")]
    x = e.get("execution")
    exe = None
    if x:
      exe = {"card": x["recognized_card"], "cost": x["recognized_elixir_cost"], "x": x["action"][1], "y": x["action"][2]}
    ticks.append({"cap": _ts(e["captured_at"]), "gt": e.get("game_time"), "tsrc": e.get("timer_source"),
                  "elixir": e.get("elixir"), "hand": cards[1:5], "next": cards[0] if cards else None,
                  "p": dec.get("p_play"), "play": dec.get("play"), "reason": dec.get("reason"), "card": dec.get("card"),
                  "x": dec.get("x"), "y": dec.get("y"), "probs": dec.get("card_probs") or {}, "dec_t": dec.get("t"),
                  "rej": e.get("candidate_rejected"), "units": units, "exe": exe})
  offs = [t["cap"] - t["gt"] for t in ticks if t["gt"] is not None and t["tsrc"] == "ocr"]
  off = statistics.median(offs) if offs else (ticks[0]["cap"] if ticks else 0.0)
  for t in ticks:
    t["t"] = round(t["cap"] - off, 3)
  return ticks


def q3_units(t, game_ok):
  out = []
  for nm, x, y in t["units"]:
    nm = CANON.get(nm, nm)
    if nm in COST_Q3 and nm in game_ok:
      out.append((nm, x, y))
  return out


def episodes_of(T):
  cnt = collections.Counter()
  for t in T:
    for nm in set(CANON.get(u[0], u[0]) for u in t["units"]):
      cnt[nm] += 1
  game_ok = {k for k, v in cnt.items() if v >= 2}
  thr = [i for i, t in enumerate(T) if any(u[2] >= THREAT_Y for u in q3_units(t, game_ok))]
  groups = []
  for i in thr:
    if groups and (T[i]["t"] - T[groups[-1][-1]]["t"] < MERGE_GAP or i == groups[-1][-1] + 1 and T[groups[-1][-1]]["exe"]):
      groups[-1].append(i)
    else:
      groups.append([i])
  eps = []
  for g in groups:
    tu = [u for i in g for u in q3_units(T[i], game_ok) if u[2] >= THREAT_Y]
    cls = collections.Counter(u[0] for u in tu)
    eps.append({"i0": g[0], "i1": g[-1], "idx": g, "t0": T[g[0]]["t"], "t1": T[g[-1]]["t"], "n": len(g),
                "cost": sum(COST_Q3[c] for c in cls), "lane": "left" if np.median([u[1] for u in tu]) < 9 else "right"})
  return eps, game_ok


def ref_threat(t, game_ok):
  return [u for u in q3_units(t, game_ok) if u[2] >= THREAT_Y]


def cell_metrics(x, y, thr, lane):
  if not thr or x is None:
    return None
  d = min(math.hypot(x + 0.5 - u[1], y + 0.5 - u[2]) for u in thr)
  return {"d": d, "same_lane": (x < 9) == (lane == "left")}


def tick_lane(thr):
  return "left" if np.median([u[1] for u in thr]) < 9 else "right"


def q(v):
  v = [float(a) for a in v if a is not None]
  if not v:
    return {"n": 0}
  return {"n": len(v), "median": round(float(np.median(v)), 2), "p25": round(float(np.percentile(v, 25)), 2),
          "p75": round(float(np.percentile(v, 75)), 2), "mean": round(float(np.mean(v)), 2)}


def logged_kind(t):
  if t["exe"]:
    return "executed"
  if t["play"]:
    return "model_play_not_executed"
  return "model_wait"


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--root", type=Path, default=HERE / "test_out/night_20261114")
  ap.add_argument("--out", type=Path, default=HERE / "test_out/threat_shield_whatif_20261115")
  ap.add_argument("--lane-rule", default="value", choices=("value", "mean_x"),
                  help="threat_shield lane rule (default 'value'; 'mean_x' = the original spec)")
  a = ap.parse_args()
  a.out.mkdir(parents=True, exist_ok=True)
  dirs = sorted(d for d in glob.glob(str(a.root / "b*_r*_*")) if os.path.isfile(os.path.join(d, "events.jsonl")))
  scopes = {"all": collections.defaultdict(list), "big_push": collections.defaultdict(list)}
  cross = {"all": collections.Counter(), "big_push": collections.Counter()}
  push_rows, examples, false_cards = [], {}, collections.Counter()
  n_games = 0
  for d in dirs:
    name = os.path.basename(d.rstrip("/"))
    T = load_game(d)
    if not T:
      continue
    n_games += 1
    eps, game_ok = episodes_of(T)
    ep_of = {}
    for k, e in enumerate(eps):
      for i in range(e["i0"], e["i1"] + 1):
        ep_of[i] = k
    sh = ts.ThreatShield(lane_rule=a.lane_rule)
    S = []
    for t in T:
      sh.observe(t["units"], t["dec_t"])
      el = int(t["elixir"]) if t["elixir"] is not None else 0
      S.append(sh.decide(t["hand"], el, t["probs"], t["dec_t"]))
    # ---- per-tick comparison
    for i, (t, s) in enumerate(zip(T, S)):
      k = ep_of.get(i)
      big = k is not None and eps[k]["cost"] >= BIG
      thr = ref_threat(t, game_ok)
      lane = tick_lane(thr) if thr else None
      for scope in (("all", "big_push") if big else ("all",)):
        R = scopes[scope]
        R["ticks"].append(1)
        R["kind_" + s["kind"]].append(1)
        cross[scope][(s["kind"], logged_kind(t))] += 1
        if s["kind"] in ("play", "wait_for"):
          single = k is None or eps[k]["n"] == 1
          R["active_ticks"].append(1)
          R["active_no_episode"].append(int(k is None))
          R["active_single_tick_episode"].append(int(k is not None and eps[k]["n"] == 1))
          R["active_non_trainer_only"].append(int(not set(s["threat_cards"]) & TRAINER))
          R["active_with_non_trainer"].append(int(bool(set(s["threat_cards"]) - TRAINER)))
          if single and scope == "all":
            false_cards[tuple(s["threat_cards"])] += 1
        if s["kind"] == "play":
          R["shield_play_gated"].append(int(t["rej"] == "minimum_action_interval"))
          R["shield_cards"].append(s["card"])
          R["logged_on_shield_ticks"].append(t["exe"]["card"] if t["exe"] else ("(model play, not executed)" if t["play"] else "(waited)"))
          m = cell_metrics(s["x"], s["y"], thr, lane)
          if m:
            R["shield_d"].append(m["d"]); R["shield_lane"].append(m["same_lane"])
          if t["exe"]:
            m2 = cell_metrics(t["exe"]["x"], t["exe"]["y"], thr, lane)
            if m and m2:                                   # same ticks, both played
              R["both_shield_d"].append(m["d"]); R["both_logged_d"].append(m2["d"])
              R["both_shield_lane"].append(m["same_lane"]); R["both_logged_lane"].append(m2["same_lane"])
              R["both_same_card"].append(s["card"] == t["exe"]["card"])
        if t["exe"]:
          R["logged_cards"].append(t["exe"]["card"])
          m2 = cell_metrics(t["exe"]["x"], t["exe"]["y"], thr, lane)
          if m2:
            R["logged_d"].append(m2["d"]); R["logged_lane"].append(m2["same_lane"])
    # ---- first 3 opportunities of each big push (shield replay with a 4 s blind window after each of its plays)
    for e in eps:
      if e["cost"] < BIG:
        continue
      idx = list(range(e["i0"], e["i1"] + 1))
      log3 = idx[:3]
      logged_el = sum(T[i]["exe"]["cost"] for i in log3 if T[i]["exe"])
      logged_cards = [T[i]["exe"]["card"] for i in log3 if T[i]["exe"]]
      logged_plays_all = [T[i]["exe"]["card"] for i in idx if T[i]["exe"]]
      logged_first3_plays_el = sum(ts.card_cost(c) for c in logged_plays_all[:3])
      busy, opp, sh_el, sh_cards, log_spent, waits, sh_first = -1e9, 0, 0.0, [], 0.0, 0, None
      log_first = next((T[i]["t"] - e["t0"] for i in idx if T[i]["exe"]), None)
      sh2 = ts.ThreatShield(lane_rule=a.lane_rule)
      for i in range(0, e["i1"] + 1):                      # replay persistence counts from the game start
        sh2.observe(T[i]["units"], T[i]["dec_t"])
        if i < e["i0"]:
          continue
        t = T[i]
        if opp < 3 and t["t"] >= busy:
          opp += 1
          el = int(t["elixir"] or 0) + log_spent - sh_el     # counterfactual elixir: same regeneration, other spend
          el = int(max(0, min(10, round(el))))
          s = sh2.decide(t["hand"], el, t["probs"], t["dec_t"])
          if s["kind"] == "play":
            sh_el += ts.card_cost(s["card"]); sh_cards.append(s["card"]); busy = t["t"] + BLIND_S
            sh_first = t["t"] - e["t0"] if sh_first is None else sh_first
          elif s["kind"] == "wait_for":
            waits += 1
        if t["exe"]:
          log_spent += float(t["exe"]["cost"])
      push_rows.append({"game": name, "t0": e["t0"], "t1": e["t1"], "cost": e["cost"], "lane": e["lane"],
                        "logged_el_first3_ticks": logged_el, "logged_cards_first3_ticks": logged_cards,
                        "logged_el_first3_plays": logged_first3_plays_el, "logged_first3_plays": logged_plays_all[:3],
                        "shield_first_play_s": sh_first, "logged_first_play_s": log_first,
                        "shield_el_first3_opps": sh_el, "shield_cards_first3_opps": sh_cards, "shield_waits": waits})
    # ---- examples
    for g, lo, hi in EXAMPLES:
      if g != name:
        continue
      rows = []
      for t, s in zip(T, S):
        if lo <= t["t"] <= hi:
          thr = sorted({(u[0], round(u[1]), round(u[2])) for u in t["units"] if u[2] >= THREAT_Y})
          rows.append({"t": round(t["t"], 1), "el": t["elixir"], "hand": t["hand"], "threat_units": thr,
                       "logged": {"p": None if t["p"] is None else round(t["p"], 2), "model": t["reason"],
                                  "card": t["card"], "cell": [t["x"], t["y"]],
                                  "executed": None if not t["exe"] else [t["exe"]["card"], t["exe"]["x"], t["exe"]["y"]],
                                  "rejected": t["rej"]},
                       "shield": {"kind": s["kind"], "card": s["card"], "cell": [s["x"], s["y"]], "value": s["value"],
                                  "lane": s["lane"], "reason": s["reason"],
                                  "top": sorted(s["scores"].items(), key=lambda kv: -kv[1])[:2]}})
      examples[f"{g} {lo}-{hi}s"] = rows
  # ---- summary
  out = {"schema": "katacr.threat_shield_whatif/v1", "games": n_games, "lane_rule": a.lane_rule,
         "caveat": "per-tick counterfactual with the enemy trajectory held fixed (the opponent does not react, our "
                   "towers do not change, the 4 s post-play blind window is only modelled in the first-3-opportunities "
                   "replay); no outcome gains are claimed", "scopes": {}}
  for scope, R in scopes.items():
    n = len(R["ticks"])
    cr = cross[scope]
    S_ = {"ticks": n, "shield_kinds": {k: len(R["kind_" + k]) for k in ("play", "wait_for", "pass", "inactive")},
          "logged_kinds": dict(collections.Counter(lk for (_sk, lk), c in cr.items() for _ in range(c))),
          "cross_shield_x_logged": {f"{sk} | {lk}": c for (sk, lk), c in sorted(cr.items())},
          "shield_play_card_mix": dict(collections.Counter(R["shield_cards"]).most_common()),
          "logged_on_shield_play_ticks": dict(collections.Counter(R["logged_on_shield_ticks"]).most_common()),
          "logged_executed_card_mix": dict(collections.Counter(R["logged_cards"]).most_common()),
          "shield_cell_dist_nearest_threat": q(R["shield_d"]),
          "shield_cell_same_lane": round(float(np.mean(R["shield_lane"])), 3) if R["shield_lane"] else None,
          "logged_cell_dist_nearest_threat": q(R["logged_d"]),
          "logged_cell_same_lane": round(float(np.mean(R["logged_lane"])), 3) if R["logged_lane"] else None,
          "both_played_same_ticks": {"n": len(R["both_shield_d"]), "shield_d": q(R["both_shield_d"]),
                                     "logged_d": q(R["both_logged_d"]),
                                     "shield_same_lane": round(float(np.mean(R["both_shield_lane"])), 3) if R["both_shield_lane"] else None,
                                     "logged_same_lane": round(float(np.mean(R["both_logged_lane"])), 3) if R["both_logged_lane"] else None,
                                     "same_card": round(float(np.mean(R["both_same_card"])), 3) if R["both_same_card"] else None},
          "shield_plays_on_ticks_the_runner_gated_minimum_action_interval": int(sum(R["shield_play_gated"])),
          "active_ticks": len(R["active_ticks"]),
          "active_outside_any_episode": int(sum(R["active_no_episode"])),
          "active_in_single_tick_episode": int(sum(R["active_single_tick_episode"])),
          "active_threat_only_non_trainer_classes": int(sum(R["active_non_trainer_only"])),
          "active_threat_includes_non_trainer_class": int(sum(R["active_with_non_trainer"]))}
    out["scopes"][scope] = S_
  out["false_activation_threat_cards_top"] = [[list(k), v] for k, v in false_cards.most_common(10)]
  out["big_push_first3"] = {
    "pushes": len(push_rows),
    "logged_elixir_first3_ticks": q([r["logged_el_first3_ticks"] for r in push_rows]),
    "logged_elixir_first3_plays": q([r["logged_el_first3_plays"] for r in push_rows]),
    "shield_elixir_first3_opportunities": q([r["shield_el_first3_opps"] for r in push_rows]),
    "push_cost": q([r["cost"] for r in push_rows]),
    "shield_first_play_after_push_start_s": q([r["shield_first_play_s"] for r in push_rows]),
    "logged_first_play_after_push_start_s": q([r["logged_first_play_s"] for r in push_rows]),
    "pushes_shield_never_plays_in_first3": sum(1 for r in push_rows if not r["shield_cards_first3_opps"]),
    "shield_cards": dict(collections.Counter(c for r in push_rows for c in r["shield_cards_first3_opps"]).most_common()),
    "logged_cards_first3_plays": dict(collections.Counter(c for r in push_rows for c in r["logged_first3_plays"]).most_common()),
    "rows": push_rows}
  out["examples"] = examples
  (a.out / "summary.json").write_text(json.dumps(out, indent=1, default=str))
  # ---- text
  L = [f"threat shield what-if on {n_games} logged games ({a.root.name}), lane rule {a.lane_rule}",
       "CAVEAT: " + out["caveat"], ""]
  for scope, S_ in out["scopes"].items():
    L.append(f"== {scope} ticks: {S_['ticks']}")
    L.append(f"  shield kinds: {S_['shield_kinds']}")
    L.append(f"  logged: {S_['logged_kinds']}")
    L.append(f"  shield x logged: {S_['cross_shield_x_logged']}")
    L.append(f"  shield play card mix: {S_['shield_play_card_mix']}")
    L.append(f"  shield plays on ticks where the runner's minimum_action_interval gate rejected the model's play "
             f"(would be rejected too): {S_['shield_plays_on_ticks_the_runner_gated_minimum_action_interval']}")
    L.append(f"  logged on those ticks: {S_['logged_on_shield_play_ticks']}")
    L.append(f"  logged executed card mix (all executed ticks in scope): {S_['logged_executed_card_mix']}")
    L.append(f"  dist to nearest threat unit: shield {S_['shield_cell_dist_nearest_threat']}  logged {S_['logged_cell_dist_nearest_threat']}")
    L.append(f"  same lane as threat: shield {S_['shield_cell_same_lane']}  logged {S_['logged_cell_same_lane']}")
    L.append(f"  ticks where both played: {S_['both_played_same_ticks']}")
    L.append(f"  active (play/wait_for) ticks {S_['active_ticks']}: outside any q3 episode {S_['active_outside_any_episode']}, "
             f"in a single-tick episode {S_['active_in_single_tick_episode']}; threat made only of classes the trainer "
             f"never plays {S_['active_threat_only_non_trainer_classes']}, including one "
             f"{S_['active_threat_includes_non_trainer_class']}")
    L.append("")
  L.append(f"false-activation threat cards (top): {out['false_activation_threat_cards_top']}")
  b = out["big_push_first3"]
  L.append(f"== big pushes (q3 cost >= {BIG}): {b['pushes']}; push cost {b['push_cost']}")
  L.append(f"  elixir committed on the first 3 opportunities: shield (4 s blind after each own play, counterfactual elixir) "
           f"{b['shield_elixir_first3_opportunities']}")
  L.append(f"  logged: on the first 3 ticks {b['logged_elixir_first3_ticks']}; first 3 executed plays {b['logged_elixir_first3_plays']}")
  L.append(f"  first play after push start (s): shield {b['shield_first_play_after_push_start_s']}  logged "
           f"{b['logged_first_play_after_push_start_s']}; pushes with no shield play in its first 3 opportunities "
           f"{b['pushes_shield_never_plays_in_first3']}")
  L.append(f"  shield cards {b['shield_cards']}")
  L.append(f"  logged first-3 cards {b['logged_cards_first3_plays']}")
  L.append("")
  for k, rows in examples.items():
    L.append(f"== example {k}")
    for r in rows:
      lg, s = r["logged"], r["shield"]
      ex = f"EXEC {lg['executed']}" if lg["executed"] else ("rej " + str(lg["rejected"]) if lg["rejected"] else lg["model"])
      L.append(f"  t {r['t']:5.1f} el {r['el']} hand {','.join(c[:6] for c in r['hand'])} | log p {lg['p']} "
               f"{lg['card']}@{lg['cell']} {ex} | shield {s['kind']} {s['card'] or ''}@{s['cell']} v {s['value']} "
               f"{s['lane'] or ''} {s['reason']} | threat {r['threat_units']}")
    L.append("")
  (a.out / "summary.txt").write_text("\n".join(L))
  print("\n".join(L[:60]))


if __name__ == "__main__":
  main()
