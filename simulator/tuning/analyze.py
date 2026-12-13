"""Summaries of the arm runs: per-arm table, validation vs phone, opponent deploy statistics, paired bootstrap diffs.
  python analyze.py [--out out] [--arms a,b,...] [--boot 2000]
Writes out/summary.json and out/summary.txt (small, copied back to the Mac)."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "vendor" / "event_policy"))
from data import COST                                                       # noqa: E402

PHONE = {"loss_rate": 89 / 90, "loss_0_3": 89 / 90, "first_tower_median": 56, "first_tower_iqr": (46, 80),
         "t_end_range": (110, 170), "opp_princess_damage_mean": (2600, 2800), "plays_per_min": 8.5,
         "locked_frac": 0.57, "spent_frac": 0.81, "leak": 0.44, "below_tau": 0.735}
OPP_TARGET = {"first_troop_s": "26-28", "first_push8_s": "~30", "push_median": 13, "push_iqr_ge3": "8-17 (median 8)",
              "spend_single_per_min": ">= 23.5", "first_push_right": 0.68, "RRRR": 22 / 90, "LLLL": 9 / 90,
              "per_game": {"giant": 2, "balloon": 1, "night-witch": 2, "dark-prince": 2.5, "electro-wizard": 1,
                           "firecracker": 2}}


INVALID = {}


def load(out, arm, prefix="arm"):
  """Games of one run by game index; faulted / truncated games (no result) are dropped and counted in INVALID."""
  p = out / f"{prefix}_{arm}" / "games.jsonl"
  if not p.is_file():
    return None
  G = [json.loads(l) for l in open(p)]
  bad = [g for g in G if g["winner"] not in (0, 1, 2)]
  INVALID[f"{prefix}_{arm}"] = {"n_total": len(G), "fault": sum(1 for g in bad if g.get("fault")),
                                "truncated": sum(1 for g in bad if g.get("truncated") and not g.get("fault")),
                                "fault_texts": dict(Counter(g.get("fault_text", "")[:120] for g in bad if g.get("fault")).most_common(5))}
  return {g["g"]: g for g in G if g["winner"] in (0, 1, 2)}


def cost(c):
  return float(COST.get(c, 3))


def per_game(g):
  tw = g["towers_end"]
  pm, km, epm, ekm = g["princess_max"], g["king_max"], g["enemy_princess_max"], g["enemy_king_max"]
  T = g["t_end"]
  spent = sum(cost(p[1]) for p in g["plays"])
  avail = spent + g["leak"] + g["elixir_end"]
  ft = g["first_own_tower_t"]
  return {
    "win": float(g["winner"] == 0), "draw": float(g["winner"] == 2), "loss": float(g["winner"] == 1),
    "loss03": float(g["crowns_for"] == 0 and g["crowns_against"] == 3),
    "crowns_for": g["crowns_for"], "crowns_against": g["crowns_against"],
    "first_tower": ft if ft is not None else np.inf, "first_tower_censored": ft is None,
    "first_tower_c180": min(ft if ft is not None else 180.0, 180.0),      # censored at 180 s (restricted mean)
    "own_hp_lost": (pm - tw["own_left_hp"]) + (pm - tw["own_right_hp"]) + (km - tw["own_king_hp"]),
    "opp_princess_damage": (epm - tw["enemy_left_hp"]) + (epm - tw["enemy_right_hp"]),
    "opp_damage_total": (epm - tw["enemy_left_hp"]) + (epm - tw["enemy_right_hp"]) + (ekm - tw["enemy_king_hp"]),
    "t_end": T, "plays_per_min": len(g["plays"]) / (T / 60), "spent": spent, "leak": g["leak"],
    "leak_per_min": g["leak"] / (T / 60), "spent_frac": spent / max(avail, 1e-9), "locked_frac": g["locked_s"] / T,
    "below_tau": g["below_tau"] / max(g["decisions"], 1), "mask_reject": g["mask_reject"], "submit_fail": g["submit_fail"],
    "shield_plays": sum(1 for p in g["plays"] if p[4] == "shield"),
    "hand_wait": g.get("hand_wait", 0), "overtime": float(T > 180.5), "cap_frac": g.get("cap_s", 0.0) / T,
    "crown_diff": g["crowns_for"] - g["crowns_against"], "hog_plays": sum(1 for p in g["plays"] if p[1] == "hog-rider"),
    "elixir_per_play": spent / max(len(g["plays"]), 1),
  }


def med_iqr(x):
  """Median and quartiles; inf (censored: no tower lost) stays inf instead of turning into nan."""
  x = np.sort(np.asarray(x, float))
  q = lambda f: float(x[min(len(x) - 1, int(round(f * (len(x) - 1))))])
  return q(0.5), q(0.25), q(0.75)


def summarize(G):
  M = [per_game(g) for g in G.values()]
  col = lambda k: np.array([m[k] for m in M], float)
  ft = col("first_tower")
  cards = Counter()
  for g in G.values():
    cards.update(p[1] for p in g["plays"])
  shield = Counter()
  for g in G.values():
    shield.update(g["shield"])
  n = len(M)
  s = {"n": n, "win": col("win").mean(), "draw": col("draw").mean(), "loss": col("loss").mean(),
       "loss_0_3": col("loss03").mean(), "crowns_for": col("crowns_for").mean(), "crowns_against": col("crowns_against").mean(),
       "first_tower_median_iqr": med_iqr(ft), "first_tower_censored": float(np.isinf(ft).mean()),
       "first_tower_c180_mean": col("first_tower_c180").mean(),
       "own_hp_lost_mean": col("own_hp_lost").mean(), "opp_princess_damage_mean": col("opp_princess_damage").mean(),
       "opp_princess_damage_median": float(np.median(col("opp_princess_damage"))),
       "opp_damage_total_mean": col("opp_damage_total").mean(),
       "t_end_median_iqr": med_iqr(col("t_end")), "t_end_p10_p90": (float(np.percentile(col("t_end"), 10)),
                                                                    float(np.percentile(col("t_end"), 90))),
       "plays_per_min": col("plays_per_min").mean(), "spent_per_game": col("spent").mean(),
       "spent_frac": col("spent_frac").mean(), "leak_per_game": col("leak").mean(), "leak_per_min": col("leak_per_min").mean(),
       "locked_frac": col("locked_frac").mean(), "below_tau": col("below_tau").mean(),
       "mask_reject_per_game": col("mask_reject").mean(), "submit_fail_per_game": col("submit_fail").mean(),
       "cap_time_frac": col("cap_frac").mean(), "elixir_per_play": col("elixir_per_play").mean(),
       "rejects_by_card": dict(Counter(r[0] + ("/shield" if r[1] == "shield" else "") for g in G.values() for r in g.get("rejects", [])).most_common(10)),
       "submit_fails": dict(sum((Counter(g.get("fails", {})) for g in G.values()), Counter())),
       "shield_plays_per_game": col("shield_plays").mean(), "overtime_share": col("overtime").mean(),
       "t_end_mean": col("t_end").mean(), "own_hp_lost_median": float(np.median(col("own_hp_lost"))),
       "unmapped_units": dict(sum((Counter(g.get("unmapped", {})) for g in G.values()), Counter())),
       "card_mix_per_game": {c: round(k / n, 2) for c, k in cards.most_common()},
       "shield_kinds_per_game": {c: round(k / n, 1) for c, k in shield.most_common()}}
  return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}


def opp_stats(G):
  first_troop, first8, first8_reach, pushes, pushes_all, spend, lanes4, first_lane = [], [], [], [], [], [], [], []
  cards = Counter()
  spend_fp, plays_pm, kinds = [], [], Counter()
  first_y = {"night-witch": [], "balloon": [], "electro-wizard": [], "giant": []}
  n = 0
  for g in G.values():
    P = g["opp_plays"]
    n += 1
    cards.update(p[1] for p in P)
    troops = [p for p in P if p[1] != "arrows"]
    if troops:
      first_troop.append(troops[0][0])
    seen = set()
    for p in P:
      if p[1] in first_y and p[1] not in seen:
        seen.add(p[1]); first_y[p[1]].append(p[3])
    eps, cur = [], []
    for p in P:
      if cur and p[0] - cur[-1][0] > 5.0:
        eps.append(cur); cur = []
      cur.append(p)
    if cur:
      eps.append(cur)
    E = [(e[0][0], sum(cost(q[1]) for q in e), e) for e in eps]
    pushes_all += [c for _, c, _ in E if c >= 3]
    big = [x for x in E if x[1] >= 8]
    pushes += [c for _, c, _ in big]
    if big:
      first8.append(big[0][0])
      acc = 0.0
      for q in big[0][2]:
        acc += cost(q[1])
        if acc >= 8:
          first8_reach.append(q[0]); break
      xs = [q[2] for q in big[0][2] if q[1] != "arrows"]
      first_lane.append("R" if np.mean(xs) >= 9 else "L")
    seq = []
    for _, c, e in E:
      if c >= 3:
        xs = [q[2] for q in e if q[1] != "arrows"]
        if xs:
          seq.append("R" if np.mean(xs) >= 9 else "L")
    lanes4.append("".join(seq[:4]))
    T1 = min(g["t_end"], 120.0)
    spend.append(sum(cost(p[1]) for p in P if p[0] < 120.0) / (T1 / 60))
    if P and T1 - P[0][0] > 20:
      spend_fp.append(sum(cost(p[1]) for p in P if p[0] < 120.0) / ((T1 - P[0][0]) / 60))
    plays_pm.append(len(P) / (g["t_end"] / 60))
    kinds.update(p[4] for p in P)
  L4 = Counter(lanes4)
  return {"n": n, "first_troop_cmd_s": med_iqr(first_troop), "first_push8_start_s": med_iqr(first8),
          "first_push8_reach8_s": med_iqr(first8_reach), "push_ge8_elixir": med_iqr(pushes),
          "episodes_ge3_elixir": med_iqr(pushes_all),
          "spend_single_per_min": med_iqr(spend), "spend_single_per_min_from_first_play": med_iqr(spend_fp),
          "plays_per_min": float(np.mean(plays_pm)), "plays_by_kind_per_game": {k: round(c / n, 2) for k, c in kinds.items()},
          "first_push_right": float(np.mean([l == "R" for l in first_lane])),
          "RRRR": L4.get("RRRR", 0) / n, "LLLL": L4.get("LLLL", 0) / n,
          "cards_per_game": {c: round(k / n, 2) for c, k in cards.most_common()},
          "first_seen_y_median": {c: (float(np.median(v)) if v else None) for c, v in first_y.items()},
          "note": "times are the play command; the unit appears 1.0 s later. y in our cell frame (0 = its king, "
                  "~14 = its bridge edge)"}


def clean(x):
  """inf / nan -> None so the summaries are strict JSON (None in a first-tower time = no tower lost)."""
  if isinstance(x, dict):
    return {k: clean(v) for k, v in x.items()}
  if isinstance(x, (list, tuple)):
    return [clean(v) for v in x]
  if isinstance(x, (float, np.floating)):
    return float(x) if np.isfinite(x) else None
  if isinstance(x, np.integer):
    return int(x)
  return x


def boot_paired(A, B, key, stat="mean", n_boot=2000, seed=0):
  ids = sorted(set(A) & set(B))
  a = np.array([per_game(A[i])[key] for i in ids], float)
  b = np.array([per_game(B[i])[key] for i in ids], float)
  rng = np.random.default_rng(seed)
  f = (lambda x: np.mean(x)) if stat == "mean" else (lambda x: med_iqr(x)[0])
  with np.errstate(invalid="ignore"):
    point = f(b) - f(a)
  bs = []
  for _ in range(n_boot):
    k = rng.integers(0, len(ids), len(ids))
    with np.errstate(invalid="ignore"):
      bs.append(f(b[k]) - f(a[k]))
  bs = np.array(bs)
  fin = np.isfinite(bs)
  lo, hi = (np.percentile(bs[fin], [2.5, 97.5]) if fin.mean() > 0.95 else (np.nan, np.nan))
  r = lambda z: round(float(z), 3) if np.isfinite(z) else None
  return {"n": len(ids), "diff": r(point), "ci95": [r(lo), r(hi)]}


def by_archetype(G):
  out = {}
  for arch in sorted({g["tag"]["archetype"] for g in G.values()}):
    sub = {k: g for k, g in G.items() if g["tag"]["archetype"] == arch}
    M = [per_game(g) for g in sub.values()]
    col = lambda k: float(np.mean([m[k] for m in M]))
    out[arch] = {"n": len(M), "win": round(col("win"), 3), "draw": round(col("draw"), 3), "loss": round(col("loss"), 3),
                 "crowns_for": round(col("crowns_for"), 2), "crowns_against": round(col("crowns_against"), 2),
                 "own_hp_lost": round(col("own_hp_lost")), "opp_damage_total": round(col("opp_damage_total"))}
  return out


def pool_main(out, n_boot):
  R = {"arms": {}, "by_archetype": {}, "paired_vs_a": {}, "paired_vs_d": {}, "sanity": {}, "invalid": INVALID}
  data = {}
  for arm in ("a", "d", "e", "h", "i"):
    G = load(out, arm, "pool")
    if G:
      data[arm] = G
      R["arms"][arm] = summarize(G)
      R["by_archetype"][arm] = by_archetype(G)
      m = out / f"pool_{arm}" / "meta.json"
      if m.is_file():
        mm = json.load(open(m)); R["arms"][arm]["games_per_s"] = mm["games_per_s"]; R["arms"][arm]["wall_s"] = mm["wall_s"]
  for name in ("mirror", "scripted_trainer", "scripted_hog"):
    G = load(out, name, "sanity")
    if G:
      S = summarize(G)
      R["sanity"][name] = {k: S[k] for k in ("n", "win", "draw", "loss", "crowns_for", "crowns_against", "plays_per_min",
                                             "t_end_median_iqr", "own_hp_lost_mean", "opp_damage_total_mean",
                                             "below_tau", "spent_frac", "leak_per_game")}
      opp = [len(g["opp_plays"]) / (g["t_end"] / 60) for g in G.values()]
      R["sanity"][name]["opp_plays_per_min"] = round(float(np.mean(opp)), 2)
      n = S["n"]; pw = (S["win"] + 0.5 * S["draw"])
      R["sanity"][name]["score_win_plus_half_draw"] = round(pw, 3)
      R["sanity"][name]["se"] = round(float(np.sqrt(max(pw * (1 - pw), 1e-9) / n)), 3)
  keys = [("win", "mean"), ("crowns_against", "mean"), ("crowns_for", "mean"), ("own_hp_lost", "mean")]
  for ref, slot in (("a", "paired_vs_a"), ("d", "paired_vs_d")):
    if ref in data:
      for arm, G in data.items():
        if arm != ref:
          R[slot][arm] = {k: boot_paired(data[ref], G, k, st, n_boot) for k, st in keys}
  json.dump(clean(R), open(out / "pool_summary.json", "w"), indent=1, default=float)
  L = ["POOL (tune split, level 11): arm n win draw loss cr_for cr_ag ownHP oppDmg t_end ppm games/s"]
  for arm, s in R["arms"].items():
    L.append(f"{arm} {s['n']} {s['win']:.3f} {s['draw']:.3f} {s['loss']:.3f} {s['crowns_for']:.2f} {s['crowns_against']:.2f} "
             f"{s['own_hp_lost_mean']:.0f} {s['opp_damage_total_mean']:.0f} {s['t_end_median_iqr'][0]:.0f} "
             f"{s['plays_per_min']:.2f} {s.get('games_per_s')}")
  for arm, B in R["by_archetype"].items():
    L.append(f"by archetype {arm}: " + "; ".join(f"{k} n{v['n']} W{v['win']} D{v['draw']} L{v['loss']} cf{v['crowns_for']} "
                                                  f"ca{v['crowns_against']} hp{v['own_hp_lost']}" for k, v in B.items()))
  for slot in ("paired_vs_a", "paired_vs_d"):
    for arm, d in R[slot].items():
      L.append(f"{slot} {arm}: " + "  ".join(f"{k} {v['diff']} [{v['ci95'][0]},{v['ci95'][1]}]" for k, v in d.items()))
  L.append("sanity: " + json.dumps(R["sanity"]))
  L.append("invalid: " + json.dumps(INVALID))
  open(out / "pool_summary.txt", "w").write("\n".join(L) + "\n")
  print("\n".join(L))


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--out", default=str(HERE / "out"))
  p.add_argument("--arms", default="a,b,c,d,e,f,g,h,i,j,k")
  p.add_argument("--boot", type=int, default=2000)
  p.add_argument("--tag", default="")
  p.add_argument("--pool", action="store_true")
  a = p.parse_args()
  out = Path(a.out)
  if a.pool:
    return pool_main(out, a.boot)
  R = {"phone": PHONE, "opp_target": OPP_TARGET, "arms": {}, "paired_vs_a": {}, "paired_vs_d": {}, "invalid": INVALID}
  data = {}
  for arm in a.arms.split(","):
    G = load(out, arm + (f"_{a.tag}" if a.tag else ""))
    if G:
      data[arm] = G
      R["arms"][arm] = summarize(G)
      meta = out / (f"arm_{arm}" + (f"_{a.tag}" if a.tag else "")) / "meta.json"
      if meta.is_file():
        m = json.load(open(meta))
        R["arms"][arm]["games_per_s"] = m["games_per_s"]; R["arms"][arm]["wall_s"] = m["wall_s"]
  if "a" in data:
    R["opp_stats_arm_a"] = opp_stats(data["a"])
  keys = [("win", "mean"), ("crowns_against", "mean"), ("first_tower", "median"), ("first_tower_c180", "mean"),
          ("own_hp_lost", "mean"), ("crowns_for", "mean")]
  for ref, slot in (("a", "paired_vs_a"), ("d", "paired_vs_d")):
    if ref not in data:
      continue
    for arm, G in data.items():
      if arm == ref:
        continue
      R[slot][arm] = {k: boot_paired(data[ref], G, k, st, a.boot) for k, st in keys}
  sfx = f"_{a.tag}" if a.tag else ""
  json.dump(clean(R), open(out / f"summary{sfx}.json", "w"), indent=1, default=float)
  lines = []
  hdr = f"{'arm':3} {'n':>4} {'win':>5} {'draw':>5} {'cr_for':>6} {'cr_ag':>5} {'1stTow med[IQR] cens':>24} " \
        f"{'ownHP':>6} {'oppPrDmg':>8} {'t_end med':>9} {'ppm':>5} {'spent%':>6} {'leak/g':>6} {'lock%':>5} {'<tau':>5} {'rej':>4}"
  lines.append(hdr)
  for arm, s in R["arms"].items():
    m, q1, q3 = s["first_tower_median_iqr"]
    lines.append(f"{arm:3} {s['n']:4d} {s['win']:5.3f} {s['draw']:5.3f} {s['crowns_for']:6.2f} {s['crowns_against']:5.2f} "
                 f"{m:7.1f} [{q1:5.1f},{q3:6.1f}] {s['first_tower_censored']:4.2f} {s['own_hp_lost_mean']:6.0f} "
                 f"{s['opp_princess_damage_mean']:8.0f} {s['t_end_median_iqr'][0]:9.1f} {s['plays_per_min']:5.2f} "
                 f"{s['spent_frac']:6.3f} {s['leak_per_game']:6.2f} {s['locked_frac']:5.2f} {s['below_tau']:5.3f} "
                 f"{s['mask_reject_per_game']:4.2f}")
  for slot in ("paired_vs_a", "paired_vs_d"):
    lines.append(slot)
    for arm, d in R[slot].items():
      lines.append(f"  {arm}: " + "  ".join(f"{k} {v['diff']} [{v['ci95'][0]},{v['ci95'][1]}]" for k, v in d.items()))
  if "opp_stats_arm_a" in R:
    lines.append("opponent (arm a): " + json.dumps(R["opp_stats_arm_a"]))
  for arm, s in R["arms"].items():
    lines.append(f"cards {arm}: {s['card_mix_per_game']} shield {s['shield_kinds_per_game']}")
  lines.append("invalid: " + json.dumps(INVALID))
  open(out / f"summary{sfx}.txt", "w").write("\n".join(lines) + "\n")
  print("\n".join(lines))


if __name__ == "__main__":
  main()
