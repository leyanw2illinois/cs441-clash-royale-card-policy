"""Phase 3 B: the same statistics for the 90 phone games and for simulated games, through the same lens.

The lens is the bot's own decision ticks: a tick exists only when the bot is free to decide (none during the ~4 s
lock after each own play), with the enemy units it saw at that tick.  Trainer "instances" are a class re-appearing
after > 6 s absence (the phone analysis' proxy for a deploy).

  phone:  python calib_stats.py phone  [--raw]      (reads katacr_phone_io/ios/analysis_night_20261114/games.json;
                                                      --raw also reads test_out/night_20261114/*/events.jsonl for
                                                      the model's history length)
  sim:    python calib_stats.py sim out/arm_a_v3/games.jsonl          (the arm must be run with tick logging)
Writes <out>/calib_<name>.json and prints a compact table."""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRAINER = {"giant": 5, "balloon": 5, "night-witch": 4, "dark-prince": 4, "electro-wizard": 4, "firecracker": 3,
           "bat": 0, "bat-evolution": 0}
CANON = {"bat-evolution": "bat"}
RIVER_Y = 15.0                      # units with y < 15 are on the trainer's half (cells; river rows 15-16)
WINDOW = 8.0
ABSENT = 6.0


def q(v, nd=2):
  v = np.asarray([x for x in v if x is not None], float)
  if len(v) == 0:
    return None
  return [round(float(np.median(v)), nd), round(float(np.percentile(v, 25)), nd), round(float(np.percentile(v, 75)), nd),
          round(float(np.mean(v)), nd), int(len(v))]


# ------------------------------------------------------------------------------------------------- loaders
def load_phone(raw=False):
  root = HERE.parent / "katacr_phone_io" / "ios"
  G = json.load(open(root / "analysis_night_20261114" / "games.json"))
  out = []
  for name, g in G.items():
    res = g["res"] or {}
    hist = None
    if raw:
      hist = []
      p = root / "test_out" / "night_20261114" / name / "events.jsonl"
      for line in open(p):
        if '"decision_tick"' not in line:
          continue
        e = json.loads(line)
        if e.get("event") == "decision_tick":
          hist.append((e.get("event_policy_decision") or {}).get("history"))
    ticks = []
    for i, t in enumerate(g["ticks"]):
      x = t.get("exe")
      ticks.append({"t": t["t"], "elixir": t["elixir"], "units": [(CANON.get(n, n), ux, uy) for n, ux, uy in t["units"]],
                    "exe": None if not x else {"card": x["card"], "x": x["action"][1], "y": x["action"][2],
                                               "cost": x["cost"], "lat": x["src2place"] / 1000.0},
                    "p": t["p"], "reason": t["reason"],
                    "hist": hist[i] if hist is not None and i < len(hist) else None})
    out.append({"name": name, "end": res.get("end"), "dmg": res.get("dmg"), "own": res.get("own"), "opp": res.get("opp"),
                # natural end = result overlay seen or the battle anchor disappeared (q4_towers.py); the rest are
                # the bot's fail-closed stops (their "end" is the stop time)
                "failed": not ((g["cfg"].get("stop") or "") == "result_overlay" or "anchor" in (g["cfg"].get("error") or "")),
                "status": g["cfg"].get("status"),
                "arm": g["cfg"]["arm"], "tau": g["cfg"]["tau"], "ticks": ticks})
  return out


def load_sim(path):
  out = []
  for line in open(path):
    g = json.loads(line)
    if g["winner"] not in (0, 1, 2) or "ticks" not in g:
      continue
    tw = g["towers_end"]
    ticks = []
    for t, el, hist, units, exe, p in g["ticks"]:
      ticks.append({"t": t, "elixir": el, "units": [tuple(u) for u in units],
                    "exe": None if exe is None else {"card": exe[0], "x": exe[1], "y": exe[2], "cost": exe[3], "lat": exe[4]},
                    "p": p, "reason": None, "hist": hist})
    out.append({"name": str(g["g"]), "end": g["t_end"],
                "dmg": (g["enemy_princess_max"] - tw["enemy_left_hp"]) + (g["enemy_princess_max"] - tw["enemy_right_hp"]),
                "own": g["crowns_for"], "opp": g["crowns_against"], "failed": False, "status": "completed", "arm": "sim",
                "tau": None, "ticks": ticks, "true_opp_plays": g["opp_plays"], "true_leak": g["leak"],
                "true_cap_s": g.get("cap_s"), "first_own_tower_t": g.get("first_own_tower_t")})
  return out


# ------------------------------------------------------------------------------------------------- statistics
def instances(g):
  """Trainer-class instances: (t, cls, x, y) at the first tick after > ABSENT s without that class."""
  cnt = collections.Counter()
  for t in g["ticks"]:
    for nm in {u[0] for u in t["units"]}:
      cnt[nm] += 1
  ok = {k for k, v in cnt.items() if v >= 2 and k in TRAINER}
  last, inst = {}, []
  for t in g["ticks"]:
    present = {}
    for nm, x, y in t["units"]:
      if nm in ok:
        present.setdefault(nm, (x, y))
    for nm, (x, y) in present.items():
      ls = last.get(nm)
      if ls is None or t["t"] - ls > ABSENT:
        inst.append((t["t"], nm, x, y))
      last[nm] = t["t"]
  return inst, ok


def threat_episodes(g, okc, threat_y=14.5, merge_gap=3.0):
  """Threat episodes as in q3_q5_q6_threats.py: runs of ticks with a trainer unit at y >= 14.5 (gaps < 3 s merged);
  cost = sum of the card costs of the distinct classes seen in the run."""
  T = g["ticks"]
  idx = [i for i, t in enumerate(T) if any(nm in okc and y >= threat_y for nm, x, y in t["units"])]
  groups = []
  for i in idx:
    if groups and (T[i]["t"] - T[groups[-1][-1]]["t"] < merge_gap or (i == groups[-1][-1] + 1 and T[groups[-1][-1]]["exe"])):
      groups[-1].append(i)
    else:
      groups.append([i])
  out = []
  for gi in groups:
    tu = [(nm, x, y) for i in gi for nm, x, y in T[i]["units"] if nm in okc and y >= threat_y]
    cls = {u[0] for u in tu}
    lane = "L" if np.median([u[1] for u in tu]) < 9 else "R"
    t0, t1 = T[gi[0]]["t"], T[gi[-1]]["t"]
    plays = []
    for t in T:                                    # own plays from the episode start to its end + 1 s (as q3)
      if t["exe"] and t0 <= t["t"] <= t1 + 1.0:
        x, y = t["exe"]["x"], t["exe"]["y"]
        cur = [u for u in t["units"] if u[0] in okc and u[2] >= threat_y] or tu
        plays.append({"card": t["exe"]["card"], "same_lane": (x < 9) == (lane == "L"),
                      "d_threat": min(math.hypot(x + .5 - u[1], y + .5 - u[2]) for u in cur), "cost": t["exe"]["cost"] or 0})
    out.append({"t0": t0, "t1": t1, "cost": sum(TRAINER[c] for c in cls), "lane": lane, "plays": plays})
  return out


def stats(games, label):
  G = [g for g in games if g["end"]]
  ok = [g for g in G if not g["failed"]]
  S = {"label": label, "n_games": len(G), "n_failed_closed": len(G) - len(ok), "n_used": len(ok)}
  n_all = len(ok)
  S["lost"] = float(np.mean([g["opp"] > g["own"] for g in ok]))
  S["lost_0_3"] = float(np.mean([g["opp"] == 3 and g["own"] == 0 for g in ok]))
  S["crowns_for"] = float(np.mean([g["own"] for g in ok])); S["crowns_against"] = float(np.mean([g["opp"] for g in ok]))
  S["end_s"] = q([g["end"] for g in ok], 1)
  S["dmg_princess"] = q([g["dmg"] for g in ok], 0)
  S["dmg_princess_incl_failed"] = q([g["dmg"] for g in G], 0)
  cards = collections.Counter(); hog_n, ppm, first_play, first_tick = [], [], [], []
  el_tick, waste, waste_pm, frac10, spent_pm = [], [], [], [], []
  inst_pm, inst_cls = [], collections.Counter()
  zone = collections.Counter()
  opp_known_pm = []
  resp = collections.Counter(); resp_cls = collections.Counter(); resp_pos = collections.Counter()
  base = collections.Counter()
  bridge = collections.Counter()
  dt_first_seen = []
  first_inst, ep_n, ep_cost, ep_big, first_big_t, first_lane, lanes4, ep_dur = [], [], [], [], [], [], [], []
  big_plays, big_elixir, same_lane, d_thr, all_same = [], [], [], [], []
  inst_k, inst_ky, inst_gaps, onhalf = [[] for _ in range(5)], [[] for _ in range(5)], [], []
  for g in ok:
    T = g["ticks"]; end = g["end"]
    ex = [t for t in T if t["exe"]]
    cards.update(t["exe"]["card"] for t in ex)
    hogs = [t for t in ex if t["exe"]["card"] == "hog-rider"]
    hog_n.append(len(hogs)); ppm.append(len(ex) / (end / 60))
    first_play.append(ex[0]["t"] if ex else None); first_tick.append(T[0]["t"] if T else None)
    # elixir through the tick lens (the phone method of q1_q2_throughput_elixir.py)
    w = d10 = 0.0
    for i, t in enumerate(T):
      if t["elixir"] is None:
        continue
      el_tick.append(t["elixir"])
      nxt = T[i + 1]["t"] if i + 1 < len(T) else end
      dt = max(0.0, nxt - t["t"])
      if t["elixir"] >= 10:
        dt_w = t["exe"]["lat"] if t["exe"] else dt
        w += dt_w * (1 / 2.8 if t["t"] < 120 else 1 / 1.4)
        d10 += dt
    waste.append(w); waste_pm.append(w / (end / 60)); frac10.append(d10 / end)
    spent_pm.append(sum(t["exe"]["cost"] or 0 for t in ex) / (end / 60))
    inst, okc = instances(g)
    first_inst.append(inst[0][0] if inst else None)
    nb = [i_ for i_ in inst if i_[1] != "bat"]
    for k_ in range(min(5, len(nb))):
      inst_k[k_].append(nb[k_][0]); inst_ky[k_].append(nb[k_][3])
    inst_gaps.extend(np.diff([i_[0] for i_ in nb]).tolist())
    onhalf.append(sum(1 for x_ in T if any(u[0] in TRAINER and u[2] >= 14.5 for u in x_["units"])) / max(len(T), 1))
    eps = [e for e in threat_episodes(g, okc) if e["cost"] >= 3]
    for e in eps:
      if e["cost"] >= 9:
        big_plays.append(len(e["plays"])); big_elixir.append(sum(pl["cost"] for pl in e["plays"]))
        for pl in e["plays"]:
          if pl["card"] not in ("hog-rider", "fireball", "the-log"):
            same_lane.append(pl["same_lane"]); d_thr.append(pl["d_threat"])
          all_same.append(pl["same_lane"])
    ep_n.append(len(eps)); ep_cost += [e["cost"] for e in eps]; ep_dur += [e["t1"] - e["t0"] for e in eps]
    big = [e for e in eps if e["cost"] >= 8]
    ep_big += [e["cost"] for e in eps if e["cost"] >= 9]
    if big:
      first_big_t.append(big[0]["t0"]); first_lane.append(big[0]["lane"])
    if len(eps) >= 4:
      lanes4.append("".join(e["lane"] for e in eps[:4]))
    inst_pm.append(len(inst) / (end / 60))
    inst_cls.update(c for _, c, _, _ in inst)
    for _, c, x, y in inst:
      zone["back y<5" if y < 5 else "mid 5-11" if y < 11 else "bridge 11-15" if y < RIVER_Y else "our half"] += 1
    # opponent plays known to the model (history length minus own plays), while the 40-event window is not full
    kn = [(t["t"], t["hist"] - sum(1 for e in ex if e["t"] < t["t"])) for t in T if t["hist"] is not None and t["hist"] < 40]
    if kn and kn[-1][0] > 30:
      opp_known_pm.append(kn[-1][1] / (kn[-1][0] / 60))

    def window_stat(t0, lane_left, C):
      win = [t for t in T if t0 < t["t"] <= t0 + WINDOW]
      C["n"] += 1
      if not win:
        C["no_tick"] += 1
        return
      seen = [(nm, x, y) for t in win for nm, x, y in t["units"] if nm in okc and y < RIVER_Y]
      seen_lane = [u for u in seen if (u[1] < 9) == lane_left]
      C["none_seen_trainer_half"] += not seen
      C["seen_in_lane"] += bool(seen_lane)
      new = [(tt, nm, x, y) for tt, nm, x, y in inst if t0 < tt <= t0 + WINDOW and y < RIVER_Y]
      new_lane = [u for u in new if (u[2] < 9) == lane_left]
      C["new_inst_trainer_half"] += bool(new)
      C["new_inst_in_lane"] += bool(new_lane)
      C["new_inst_in_lane_near_tower"] += any(y < 11 for _, _, _, y in new_lane)
      return new_lane, win

    for h in hogs:
      left = h["exe"]["x"] < 9
      r = window_stat(h["t"], left, resp)
      if r:
        new_lane, win = r
        for tt, nm, x, y in new_lane:
          resp_cls[nm] += 1
          resp_pos["y<5" if y < 5 else "5-8" if y < 8 else "8-11" if y < 11 else "11-15"] += 1
          dt_first_seen.append(tt - h["t"])
    # baseline: the same statistic at times that are NOT within 8 s after a Hog play (every 8 s from 20 s on)
    t0 = 20.0
    k = 0
    while t0 + WINDOW < end:
      if not any(0 <= t0 - h["t"] < WINDOW or 0 <= h["t"] - t0 < WINDOW for h in hogs):
        window_stat(t0, bool(k % 2), base)
      t0 += WINDOW; k += 1
    for b in ex:
      if b["exe"]["card"] in ("ice-golem", "ice-spirit", "skeletons", "musketeer") and b["exe"]["y"] <= 18:
        window_stat(b["t"], b["exe"]["x"] < 9, bridge)
  n = len(ok)
  S["plays_per_min"] = q(ppm); S["hog_plays_per_game"] = q(hog_n); S["hog_plays_per_min"] = float(np.sum(hog_n) / (np.sum([g["end"] for g in ok]) / 60))
  S["cards_per_game"] = {c: round(k / n, 2) for c, k in cards.most_common()}
  S["first_decision_tick_s"] = q(first_tick); S["first_own_play_s"] = q(first_play)
  E = np.array(el_tick, float)
  S["elixir_at_ticks"] = {"median": float(np.median(E)), "share_10": float(np.mean(E >= 10)), "share_ge9": float(np.mean(E >= 9)),
                          "share_ge7": float(np.mean(E >= 7))}
  S["leak_phone_method_per_game"] = q(waste); S["leak_phone_method_per_min"] = q(waste_pm); S["time_share_at_10_ticklens"] = q(frac10, 3)
  S["elixir_spent_per_min"] = q(spent_pm)
  S["trainer_instances_per_min"] = q(inst_pm)
  S["trainer_instances_per_game_by_class"] = {c: round(k / n, 2) for c, k in inst_cls.most_common()}
  tot = sum(zone.values()) or 1
  S["trainer_instance_first_seen_zone_share"] = {k: round(v / tot, 3) for k, v in zone.items()}
  S["opp_plays_known_to_model_per_min"] = q(opp_known_pm)
  S["first_trainer_instance_s"] = q(first_inst, 1)
  S["nonbat_instance_k_time_median"] = [round(float(np.median(v)), 1) if v else None for v in inst_k]
  S["nonbat_instance_k_y_median"] = [round(float(np.median(v)), 1) if v else None for v in inst_ky]
  S["nonbat_instance_gap_s"] = q(inst_gaps, 1)
  S["nonbat_instance_gap_share_lt3"] = float(np.mean(np.array(inst_gaps) < 3)) if inst_gaps else None
  S["share_of_ticks_with_trainer_unit_on_our_half"] = q(onhalf, 3)
  S["threat_episodes_ge3_per_game"] = q(ep_n); S["threat_episode_cost_ge3"] = q(ep_cost, 1)
  S["threat_episode_cost_ge9"] = q(ep_big, 1); S["threat_episode_share_ge9"] = float(np.mean(np.array(ep_cost) >= 9)) if ep_cost else None
  S["threat_episode_duration_s"] = q(ep_dur, 1)
  S["big_push_own_plays"] = q(big_plays); S["big_push_own_elixir"] = q(big_elixir)
  S["big_push_plays_same_lane_all"] = float(np.mean(all_same)) if all_same else None
  S["big_push_troop_plays_same_lane"] = float(np.mean(same_lane)) if same_lane else None
  S["big_push_troop_plays_d_threat"] = q(d_thr)
  S["first_push_ge8_start_s"] = q(first_big_t, 1)
  S["first_push_ge8_right_share"] = float(np.mean([l == "R" for l in first_lane])) if first_lane else None
  L4 = collections.Counter(lanes4)
  S["first4_episodes_RRRR_LLLL_share_of_games"] = [round(L4.get("RRRR", 0) / n_all, 3), round(L4.get("LLLL", 0) / n_all, 3), len(lanes4)]

  def rates(C):
    m = C["n"] - C["no_tick"]
    return {"n": C["n"], "no_tick_in_8s": round(C["no_tick"] / max(C["n"], 1), 3),
            **{k: round(C[k] / max(m, 1), 3) for k in ("none_seen_trainer_half", "seen_in_lane", "new_inst_trainer_half",
                                                        "new_inst_in_lane", "new_inst_in_lane_near_tower")}}
  S["after_hog"] = rates(resp); S["baseline_windows"] = rates(base); S["after_bridge_troop"] = rates(bridge)
  S["after_hog_new_in_lane_class"] = dict(resp_cls.most_common())
  S["after_hog_new_in_lane_y"] = dict(resp_pos)
  S["after_hog_new_in_lane_delay_s"] = q(dt_first_seen)
  if "true_leak" in ok[0]:
    S["sim_true_leak_per_game"] = q([g["true_leak"] for g in ok]); S["sim_true_cap_time_share"] = q([g["true_cap_s"] / g["end"] for g in ok], 3)
    S["sim_first_own_tower_t"] = q([g["first_own_tower_t"] for g in ok], 1)
    kinds = collections.Counter(p[4] for g in ok for p in g["true_opp_plays"])
    S["sim_true_trainer_plays_per_game_by_kind"] = {k: round(v / n, 2) for k, v in kinds.items()}
    S["sim_true_trainer_plays_per_min"] = float(np.sum([len(g["true_opp_plays"]) for g in ok]) / (np.sum([g["end"] for g in ok]) / 60))
  return S


def main():
  p = argparse.ArgumentParser()
  p.add_argument("src", choices=["phone", "sim"])
  p.add_argument("path", nargs="?")
  p.add_argument("--raw", action="store_true")
  p.add_argument("--name", default=None)
  p.add_argument("--out", default=str(HERE / "out"))
  a = p.parse_args()
  if a.src == "phone":
    games = load_phone(a.raw); name = a.name or "phone"
  else:
    games = load_sim(a.path); name = a.name or ("sim_" + Path(a.path).parent.name)
  S = stats(games, name)
  if a.src == "phone":
    by = {}
    for arm in sorted({g["arm"] for g in games}):
      sub = [g for g in games if g["arm"] == arm and g["end"] and not g["failed"]]
      if sub:
        by[arm] = {"n": len(sub), "tau": sub[0]["tau"], "dmg_mean": float(np.mean([g["dmg"] for g in sub])),
                   "hog_per_game": float(np.mean([sum(1 for t in g["ticks"] if t["exe"] and t["exe"]["card"] == "hog-rider") for g in sub])),
                   "end_median": float(np.median([g["end"] for g in sub]))}
    S["by_arm"] = by
    S["failed_closed_games"] = sorted(g["name"] for g in games if g["failed"])
  os.makedirs(a.out, exist_ok=True)
  json.dump(S, open(Path(a.out) / f"calib_{name}.json", "w"), indent=1)
  print(json.dumps(S, indent=1))


if __name__ == "__main__":
  main()
