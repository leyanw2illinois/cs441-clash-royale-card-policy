"""Phase 3 tables: every configuration against the trainer and the pool, paired differences with bootstrap 95 %
intervals, and the two rankings used for the selection.

  python analyze_p3.py --tag C12 --cfgs t040,t060,t080,t100,t1256,S0,... --ref t1256,t080 [--heldout]
Reads <outdir>/<cfg>__trainer and <cfg>__pool[_heldout]; writes <outdir>/summary_<tag>.{json,txt}."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A                                                        # noqa: E402

KEYS = [("win", "mean"), ("crowns_against", "mean"), ("first_tower_c180", "mean"), ("own_hp_lost", "mean"),
        ("opp_damage_total", "mean"), ("crowns_for", "mean"), ("crown_diff", "mean")]


def load(outdir, name, opp, heldout=False):
  p = outdir / (f"{name}__{opp}" + ("_heldout" if heldout else "")) / "games.jsonl"
  if not p.is_file():
    return None
  G = [json.loads(l) for l in open(p)]
  return {g["g"]: g for g in G if g["winner"] in (0, 1, 2)}, len(G)


def metrics(G, n_total, meta):
  M = [A.per_game(g) for g in G.values()]
  col = lambda k: np.array([m[k] for m in M], float)
  ft = col("first_tower")
  out = {"n": len(M), "n_invalid": n_total - len(M), "win": col("win").mean(), "draw": col("draw").mean(), "loss": col("loss").mean(),
         "loss_0_3": col("loss03").mean(), "crowns_for": col("crowns_for").mean(), "crowns_against": col("crowns_against").mean(),
         "crown_diff": col("crown_diff").mean(), "first_tower_median": A.med_iqr(ft)[0], "first_tower_iqr": list(A.med_iqr(ft)[1:]),
         "first_tower_c180": col("first_tower_c180").mean(), "no_tower_lost": float(np.isinf(ft).mean()),
         "own_hp_lost": col("own_hp_lost").mean(), "dmg_dealt": col("opp_damage_total").mean(),
         "dmg_princess": col("opp_princess_damage").mean(), "hog_plays": col("hog_plays").mean(),
         "plays_per_min": col("plays_per_min").mean(), "t_end_median": float(np.median(col("t_end"))),
         "locked": col("locked_frac").mean(), "below_tau": col("below_tau").mean(), "spent_frac": col("spent_frac").mean(),
         "leak_true": col("leak").mean(), "mask_reject": col("mask_reject").mean(), "submit_fail": col("submit_fail").mean(),
         "shield_plays": col("shield_plays").mean() + float(np.mean([sum(1 for p in g["plays"] if p[4] == "shield_place") for g in G.values()])),
         "games_per_s": (meta or {}).get("games_per_s"), "wall_s": (meta or {}).get("wall_s")}
  sh = {}
  for g in G.values():
    for k, v in g.get("shield", {}).items():
      sh[k] = sh.get(k, 0) + v
  out["shield_kinds_per_game"] = {k: round(v / len(M), 1) for k, v in sh.items()}
  return A.clean({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()})


def run(outdir, cfgs, refs, tag, heldout=False, boot=2000, opps=("trainer", "pool")):
  R = {"tag": tag, "cfgs": cfgs, "table": {}, "paired": {}, "rank": {}}
  data = {}
  for opp in opps:
    for c in cfgs:
      L = load(outdir, c, opp, heldout and opp == "pool")
      if L is None:
        continue
      mp = outdir / (f"{c}__{opp}" + ("_heldout" if heldout and opp == "pool" else "")) / "meta.json"
      meta = json.load(open(mp)) if mp.is_file() else None
      data[(c, opp)] = L[0]
      R["table"].setdefault(opp, {})[c] = metrics(L[0], L[1], meta)
  for opp in opps:
    for ref in refs:
      if (ref, opp) not in data:
        continue
      for c in cfgs:
        if c != ref and (c, opp) in data:
          R["paired"].setdefault(opp, {}).setdefault(ref, {})[c] = {k: A.boot_paired(data[(ref, opp)], data[(c, opp)], k, st, boot) for k, st in KEYS}
  # rankings
  tr, po = R["table"].get("trainer", {}), R["table"].get("pool", {})
  r_tr = sorted(tr, key=lambda c: (-tr[c]["win"], -tr[c]["crown_diff"]))
  r_po = sorted(po, key=lambda c: (-po[c]["crown_diff"], -po[c]["win"]))
  comb = {c: (r_tr.index(c) if c in r_tr else len(cfgs)) + (r_po.index(c) if c in r_po else len(cfgs)) for c in cfgs}
  R["rank"] = {"trainer_by_win": r_tr, "pool_by_crown_diff": r_po,
               "combined_rank_sum": sorted(comb, key=lambda c: (comb[c], -(tr.get(c) or {"win": 0})["win"])), "rank_sum": comb}
  json.dump(A.clean(R), open(outdir / f"summary_{tag}.json", "w"), indent=1, default=float)
  L = [f"== {tag} =="]
  for opp in opps:
    T = R["table"].get(opp, {})
    if not T:
      continue
    L.append(f"-- vs {opp}{' (HELD-OUT)' if heldout and opp == 'pool' else ''}: cfg n win draw cr_for cr_ag crdiff 1stTow(med) c180 ownHP dmg hog ppm lock <tau g/s")
    for c in cfgs:
      if c in T:
        m = T[c]
        ftm = "never" if m["first_tower_median"] is None else f"{m['first_tower_median']:.0f}"
        L.append(f"{c:14s} {m['n']:4d} {m['win']:.3f} {m['draw']:.3f} {m['crowns_for']:.2f} {m['crowns_against']:.2f} {m['crown_diff']:+.2f} "
                 f"{ftm:>5s} {m['first_tower_c180']:.0f} {m['own_hp_lost']:.0f} {m['dmg_dealt']:.0f} {m['hog_plays']:.2f} "
                 f"{m['plays_per_min']:.2f} {m['locked']:.2f} {m['below_tau']:.3f} {m['games_per_s']}")
    for ref, D in R["paired"].get(opp, {}).items():
      L.append(f"paired vs {ref} ({opp}): cfg | win | crowns_against | first_tower_c180 | own_hp_lost | dmg_dealt | crown_diff")
      for c, d in D.items():
        f = lambda k: f"{d[k]['diff']} [{d[k]['ci95'][0]},{d[k]['ci95'][1]}]"
        L.append(f"  {c:14s} | {f('win')} | {f('crowns_against')} | {f('first_tower_c180')} | {f('own_hp_lost')} | {f('opp_damage_total')} | {f('crown_diff')}")
  L.append("rank trainer by win: " + " > ".join(R["rank"]["trainer_by_win"]))
  L.append("rank pool by crown diff: " + " > ".join(R["rank"]["pool_by_crown_diff"]))
  L.append("combined (rank sum): " + " > ".join(f"{c}({R['rank']['rank_sum'][c]})" for c in R["rank"]["combined_rank_sum"]))
  open(outdir / f"summary_{tag}.txt", "w").write("\n".join(L) + "\n")
  return R


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--tag", required=True)
  p.add_argument("--cfgs", required=True)
  p.add_argument("--ref", default="t1256")
  p.add_argument("--heldout", action="store_true")
  p.add_argument("--boot", type=int, default=2000)
  p.add_argument("--outdir", default=str(HERE / "out" / "p3"))
  p.add_argument("--opps", default="trainer,pool")
  a = p.parse_args()
  R = run(Path(a.outdir), a.cfgs.split(","), a.ref.split(","), a.tag, a.heldout, a.boot, tuple(a.opps.split(",")))
  print(open(Path(a.outdir) / f"summary_{a.tag}.txt").read())
