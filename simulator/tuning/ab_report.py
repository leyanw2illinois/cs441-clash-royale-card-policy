"""ab_ evaluation table (2026-12-07): per hero deck, checkpoint with abilities ON vs the same checkpoint with abilities
OFF (mirror: same deck both sides, both seat orders, same seeds), from runs <dir>/m_<ck>_d<k>.s<0|1>__vs.

  python ab_report.py --dir out/ab/eval --cks ab_r0,ab_r3

Per deck and checkpoint: games, ability-side score (win 1, draw 0.5) with Wilson 95 % interval, crown difference
(ability side) with 95 % normal interval, abilities fired per game (ability side; OFF side must be 0), hero / champion
deployments per game and fires per deployment, taps dropped / refused.  Writes ab_report.txt and ab_report.json in --dir.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import simcore as sc            # noqa: E402

DECKS = json.load(open(HERE / "out" / "bsd" / "bsd_decks.json"))["decks"]
CHAMPS = {"ArcherQueen", "GoldenKnight", "SkeletonKing", "MightyMiner", "Monk", "LittlePrince", "Goblinstein", "BossBandit"}


def hero_cards(k):
  d = DECKS[k]
  out = set()
  for cf, f in zip(d["cf"], d["flags"]):
    if int(f) & 2 or cf in CHAMPS:
      try:
        out.add(sc.card_k(cf))
      except Exception:
        pass
  return out


def wilson(p, n, z=1.96):
  if n == 0:
    return (float("nan"), float("nan"))
  c = (p + z * z / (2 * n)) / (1 + z * z / n)
  h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
  return (c - h, c + h)


def rows(d, k):
  f = d / "games.jsonl"
  info = json.loads((d / "ab_run.json").read_text()) if (d / "ab_run.json").is_file() else {}
  me = 1 if info.get("swap") else 0
  hc = hero_cards(k)
  out = []
  if not f.is_file():
    return out
  for line in open(f):
    g = json.loads(line)
    if g.get("fault"):
      continue
    w = g["winner"]
    s = 1.0 if w == me else (0.0 if w in (0, 1) else 0.5)
    cd = g["crowns_for"] - g["crowns_against"]
    plays = g["plays"] if me == 0 else g.get("opp_plays_model", [])
    dep = sum(1 for q in plays if q[1] in hc)
    ab = g.get("abl", [[], []])
    out.append({"seed": g["seed"], "s": s, "cd": -cd if me else cd, "fires": len(ab[me]), "fires_off": len(ab[1 - me]),
                "dep": dep, "drop": g.get("abl_dropped", [0, 0])[me], "ref": g.get("abl_refused", [0, 0])[me]})
  return out


def summ(R):
  n = len(R)
  if not n:
    return None
  s = np.array([r["s"] for r in R]); cd = np.array([r["cd"] for r in R], float)
  fi = np.array([r["fires"] for r in R], float); de = np.array([r["dep"] for r in R], float)
  lo, hi = wilson(s.mean(), n)
  se = cd.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
  return {"games": n, "score": round(float(s.mean()), 4), "score_ci": [round(lo, 4), round(hi, 4)],
          "crown_diff": round(float(cd.mean()), 3), "crown_diff_ci": [round(cd.mean() - 1.96 * se, 3), round(cd.mean() + 1.96 * se, 3)],
          "fires_per_game": round(float(fi.mean()), 3), "fires_off_side": int(sum(r["fires_off"] for r in R)),
          "deploys_per_game": round(float(de.mean()), 3), "fires_per_deploy": round(float(fi.sum() / max(de.sum(), 1)), 3),
          "dropped": int(sum(r["drop"] for r in R)), "refused": int(sum(r["ref"] for r in R))}


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--dir", default=str(HERE / "out" / "ab" / "eval"))
  p.add_argument("--cks", required=True)
  a = p.parse_args()
  d0 = Path(a.dir)
  res, lines = {}, []
  hdr = "| ck | deck | games | ability-side score [95%] | crown diff [95%] | fires/game | deploys/game | fires/deploy |"
  lines += ["ab_ mirror: abilities ON vs the same checkpoint with abilities OFF (same deck, both seat orders)", "", hdr,
            "|" + "---|" * 8]
  for ck in a.cks.split(","):
    allr = []
    for k in range(len(DECKS)):
      R = []
      for s in (0, 1):
        R += rows(d0 / f"m_{ck}_d{k}.s{s}__vs", k)
      if not R:
        continue
      allr += R
      S = summ(R)
      res[f"{ck}|d{k}"] = S
      lines.append(f"| {ck} | {k} {DECKS[k]['name']} | {S['games']} | {S['score']:.3f} [{S['score_ci'][0]:.3f}, {S['score_ci'][1]:.3f}] | "
                   f"{S['crown_diff']:+.3f} [{S['crown_diff_ci'][0]:+.3f}, {S['crown_diff_ci'][1]:+.3f}] | {S['fires_per_game']:.2f} | "
                   f"{S['deploys_per_game']:.2f} | {S['fires_per_deploy']:.2f} |")
    if allr:
      S = summ(allr)
      res[f"{ck}|all"] = S
      lines.append(f"| {ck} | ALL hero decks | {S['games']} | {S['score']:.3f} [{S['score_ci'][0]:.3f}, {S['score_ci'][1]:.3f}] | "
                   f"{S['crown_diff']:+.3f} [{S['crown_diff_ci'][0]:+.3f}, {S['crown_diff_ci'][1]:+.3f}] | {S['fires_per_game']:.2f} | "
                   f"{S['deploys_per_game']:.2f} | {S['fires_per_deploy']:.2f} |")
  lines += ["", "Reference (RESULTS_BS.md, bsh_ rule 'fire when any enemy is near', bs_r0, deck 8): score 0.355 [0.292, 0.423], "
            "9.5 fires/game.  Humans (FirstLight, ABILITY_DATA): ~1.45 hero activations per hero-deck side and game."]
  txt = "\n".join(lines)
  print(txt)
  (d0 / "ab_report.txt").write_text(txt + "\n")
  (d0 / "ab_report.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
  main()
