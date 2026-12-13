"""Tables for ghost runs (gh_, 2026-12-07), in the style of analyze_p3.py.

  python gh_analyze.py --tag G1 --cfgs pre_v3_t080,si_r20_t055 --ref pre_v3_t080 [--deck hog26 --min_rate 0.95]

Reads <outdir>/<cfg>__ghost_<deck>/games.jsonl.  A game is in the MAIN table when the ghost delivered >= min_rate of
its scheduled plays (and crforge dealt the ghost deck as reconstructed, when --need_deal); the rest are listed in a
separate LOW-RATE table and never mixed in.  Paired differences use (ghost, rep) pairs that are main in BOTH runs; the
95 % interval resamples ghosts (each ghost's reps averaged first).  Primary metrics: crown difference and tower-HP
difference (enemy tower HP lost - own tower HP lost); win rate is also reported.
"after-script crown share" = our crowns taken more than 2 s after the ghost's last scheduled play / all our crowns
(an exploit check: winning only once the ghost has stopped playing).
Writes <outdir>/summary_gh_<tag>.{json,txt}."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A             # noqa: E402
import gh_core as gc            # noqa: E402

PAIRED = ("crown_diff", "tower_hp_diff", "win", "crowns_for", "crowns_against", "own_hp_lost", "opp_damage_total")


def due_rate(gh):
  """Ghost delivery among the plays that came due: delivered / (delivered + dropped).  Plays that never came due because
  the game ended before the replay did (three crowns, or a crown lead at 3:00 where the original went to overtime) are a
  different outcome, not a delivery failure, so they do not count (changed 2026-12-08 after the second smoke test; the
  stored gh["rate"] still divides by all scheduled plays)."""
  due = gh["n_delivered"] + gh["n_dropped"]
  return gh["n_delivered"] / due if due else None


def per_game(g):
  m = A.per_game(g)
  m["tower_hp_diff"] = m["opp_damage_total"] - m["own_hp_lost"]
  gh = g["gh"]
  r = due_rate(gh)
  m["ghost_rate"] = r if r is not None else 1.0
  m["script_share"] = (gh["n_delivered"] + gh["n_dropped"]) / gh["n_sched"] if gh.get("n_sched") else 1.0
  m["crowns_after_script"] = gh["crowns_for_after_script"]
  m["ended_by_cut"] = float(g.get("ended_by") == "cut")
  return m


def load(outdir, cfg, deck):
  p = outdir / f"{cfg}__ghost_{deck}" / "games.jsonl"
  if not p.is_file():
    return None, None
  with open(p) as f:
    G = [json.loads(l) for l in f]
  meta_p = p.parent / "meta.json"
  return {(g["ghost"], g["rep"]): g for g in G}, (json.load(open(meta_p)) if meta_p.is_file() else None)


def is_main(g, min_rate, need_deal):
  r = due_rate(g["gh"])
  ok = (r is None or r >= min_rate) and g["winner"] in (0, 1, 2) and not g.get("fault")
  return ok and (g["gh"].get("deal_match") or not need_deal)


def table(G):
  if not G:
    return None
  M = [per_game(g) for g in G.values()]
  col = lambda k: np.array([m[k] for m in M], float)
  cf = col("crowns_for")
  aft = col("crowns_after_script")
  out = {"n": len(M), "n_ghosts": len({k[0] for k in G}), "win": col("win").mean(), "draw": col("draw").mean(),
         "loss": col("loss").mean(), "crowns_for": cf.mean(), "crowns_against": col("crowns_against").mean(),
         "crown_diff": col("crown_diff").mean(), "own_hp_lost": col("own_hp_lost").mean(),
         "dmg_dealt": col("opp_damage_total").mean(), "tower_hp_diff": col("tower_hp_diff").mean(),
         "plays_per_min": col("plays_per_min").mean(), "t_end_median": float(np.median(col("t_end"))),
         "ghost_rate": col("ghost_rate").mean(), "ended_by_cut": col("ended_by_cut").mean(),
         "after_script_crown_share": float(aft.sum() / cf.sum()) if cf.sum() > 0 else None,
         "deal_match": float(np.mean([bool(g["gh"].get("deal_match")) for g in G.values()]))}
  return A.clean({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()})


def run(outdir, cfgs, ref, tag, deck, min_rate=0.95, need_deal=False, boot=2000):
  R = {"tag": tag, "deck": deck, "cfgs": cfgs, "ref": ref, "min_rate": min_rate, "need_deal": need_deal,
       "main": {}, "low_rate": {}, "paired": {}, "drop_reasons": {}, "refusals": {}}
  data = {}
  for c in cfgs:
    G, meta = load(outdir, c, deck)
    if G is None:
      continue
    main = {k: g for k, g in G.items() if is_main(g, min_rate, need_deal)}
    low = {k: g for k, g in G.items() if k not in main}
    data[c] = main
    R["main"][c] = dict(table(main) or {"n": 0}, games_per_s=(meta or {}).get("games_per_s"), n_total=len(G))
    R["low_rate"][c] = table(low) or {"n": 0}
    dr, rf = {}, {}
    for g in G.values():
      for k, n in g["gh"]["drop_reasons"].items():
        dr[k] = dr.get(k, 0) + n
      for k, n in g["gh"].get("refusals", {}).items():
        rf[k] = rf.get(k, 0) + n
    R["drop_reasons"][c] = dr
    R["refusals"][c] = rf
  if ref in data:
    for c in cfgs:
      if c == ref or c not in data:
        continue
      a = {k: per_game(g) for k, g in data[ref].items()}
      b = {k: per_game(g) for k, g in data[c].items()}
      R["paired"][c] = {m: gc.cluster_boot_paired({k: v[m] for k, v in a.items()}, {k: v[m] for k, v in b.items()},
                                                  boot) for m in PAIRED}
  (outdir / f"summary_gh_{tag}.json").write_text(json.dumps(A.clean(R), indent=1, default=float))
  L = [f"== ghost {tag} (deck {deck}; main = ghost delivery >= {min_rate}{', deal matched' if need_deal else ''}) =="]
  hdr = "cfg n ghosts win draw cr_for cr_ag crdiff ownHP dmg towerdiff ppm ghost_rate cut after_script deal g/s"
  for name, T in (("MAIN", R["main"]), ("LOW-RATE (not in MAIN, not paired)", R["low_rate"])):
    L.append(f"-- {name}: {hdr}")
    for c in cfgs:
      m = T.get(c)
      if not m or not m.get("n"):
        L.append(f"{c:16s} 0")
        continue
      aft = "-" if m["after_script_crown_share"] is None else f"{m['after_script_crown_share']:.3f}"
      L.append(f"{c:16s} {m['n']:4d} {m['n_ghosts']:4d} {m['win']:.3f} {m['draw']:.3f} {m['crowns_for']:.2f} "
               f"{m['crowns_against']:.2f} {m['crown_diff']:+.2f} {m['own_hp_lost']:.0f} {m['dmg_dealt']:.0f} "
               f"{m['tower_hp_diff']:+.0f} {m['plays_per_min']:.2f} {m['ghost_rate']:.3f} {m['ended_by_cut']:.2f} "
               f"{aft} {m['deal_match']:.2f} {m.get('games_per_s')}")
  if R["paired"]:
    L.append(f"paired vs {ref} ((ghost, rep) main in both; 95 % CI by ghost): cfg | n pairs / ghosts | "
             + " | ".join(PAIRED))
    for c, d in R["paired"].items():
      f = lambda k: f"{d[k]['diff']} [{d[k]['ci95'][0]},{d[k]['ci95'][1]}]"
      L.append(f"  {c:16s} | {d['crown_diff']['n']} / {d['crown_diff']['n_ghosts']} | " + " | ".join(f(k) for k in PAIRED))
  for c in cfgs:
    if c in R["drop_reasons"]:
      L.append(f"ghost drops {c}: {R['drop_reasons'][c]}  engine refusals: {R['refusals'][c]}")
  (outdir / f"summary_gh_{tag}.txt").write_text("\n".join(L) + "\n")
  return R


if __name__ == "__main__":
  p = argparse.ArgumentParser(allow_abbrev=False)
  p.add_argument("--tag", required=True)
  p.add_argument("--cfgs", required=True)
  p.add_argument("--ref", required=True)
  p.add_argument("--deck", default="hog26")
  p.add_argument("--min_rate", type=float, default=0.95)
  p.add_argument("--need_deal", action="store_true", help="also require crforge's deal to match the reconstruction")
  p.add_argument("--boot", type=int, default=2000)
  p.add_argument("--outdir", default=str(HERE / "out" / "gh"))
  a = p.parse_args()
  run(Path(a.outdir), a.cfgs.split(","), a.ref, a.tag, a.deck, a.min_rate, a.need_deal, a.boot)
  print(open(Path(a.outdir) / f"summary_gh_{a.tag}.txt").read())
