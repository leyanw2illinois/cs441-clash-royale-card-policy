"""Opponent-play detector vs RoyaleAPI truth on the user's recorded games (perception units -> detected plays).

Truth: opponent_plays_by_step of ios/test_out/dataset_20261107 episodes (RoyaleAPI replay bound to frames).
A detection matches an unused truth play of the same card whose time is within [-1, +3] s of the detection's
first-seen time.  Misses are split into "units never seen" (perception) and "seen but not detected" (logic);
false positives into "card not in that opponent's deck" (unit mis-recognition), "duplicate of a matched play"
and "other".
Usage: eval_opp_detector.py [--version 1|2] [--katacr PATH] [--episodes GLOB] [--json OUT]
"""
import argparse
import glob
import io
import json
import lzma
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import opp_features as of  # noqa: E402

FPS = 5.0


def norm_truth(card):
  for suf in ("-ev1", "-ev2", "-hero"):
    if card.endswith(suf):
      card = card[: -len(suf)]
  return card


def load_episode(f):
  d = np.load(io.BytesIO(lzma.open(f).read()), allow_pickle=True).item()
  frames = []
  for i, s in enumerate(d["state"]):
    cls, bel, xy = [], [], []
    for u in s["unit_infos"] or ():
      p = u.get("xy")
      if p is None or len(p) != 2:
        continue
      cls.append(u["cls"] if u["cls"] is not None else -1); bel.append(1 if u["bel"] == 1 else 0); xy.append(p)
    frames.append((i / FPS, np.array(cls, np.int64), np.array(bel, np.int64), np.array(xy, np.float32).reshape(-1, 2)))
  truth = [(st / FPS, norm_truth(p["card"])) for st, ps in d["opponent_plays_by_step"].items() for p in ps
           if p.get("card") and not p.get("is_ability") and p["card"] != "_invalid"]
  return frames, sorted(truth)


def units_for_card(card, names):
  extra = {"goblin-barrel": {"goblin"}, "goblin-gang": {"goblin", "spear-goblin"}, "battle-ram": {"barbarian"},
           "skeleton-barrel": {"skeleton"}, "graveyard": {"skeleton"}, "skeleton-army": {"skeleton"}}
  return {k for k, n in enumerate(names) if of.card_of(n) == card or n == card or n in extra.get(card, ())}


def evaluate(files, names, version):
  tot = Counter(); per_card = defaultdict(Counter); fp_card = Counter(); lag = []
  per_game = []
  for f in files:
    frames, truth = load_episode(f)
    det = of.make_detector(names, version=version)
    ev = []
    for fr in frames:
      ev += det.update(*fr)
    deck = {c for _, c in truth}
    used, matched_at = set(), defaultdict(list)
    tp = 0
    for _, t0, c in ev:
      m = [k for k, (tg, cg) in enumerate(truth) if k not in used and cg == c and -1.0 <= t0 - tg <= 3.0]
      if m:
        used.add(m[0]); tp += 1; lag.append(t0 - truth[m[0]][0]); matched_at[c].append(t0)
        per_card[c]["tp"] += 1
      else:
        if c not in deck:
          kind = "fp_not_in_deck"
        elif any(abs(t0 - t) <= 8.0 for t in matched_at[c]):
          kind = "fp_duplicate"
        else:
          kind = "fp_other"
        tot[kind] += 1; fp_card[(c, kind)] += 1
    for k, (tg, cg) in enumerate(truth):
      per_card[cg]["truth"] += 1
      if k in used:
        continue
      cand = units_for_card(cg, names)
      seen = any(np.isin(fr[1][fr[2] == 1], list(cand)).any() for fr in frames[int(tg * FPS): int((tg + 4.0) * FPS) + 1]) if cand else False
      kind = "miss_seen" if seen else "miss_never_seen"
      tot[kind] += 1; per_card[cg][kind] += 1
    tot["det"] += len(ev); tot["truth"] += len(truth); tot["tp"] += tp
    per_game.append((Path(f).name[:24], len(ev), len(truth), tp))
  rep = {"version": version, "detections": tot["det"], "truth": tot["truth"], "tp": tot["tp"],
         "precision": round(tot["tp"] / max(1, tot["det"]), 3), "recall": round(tot["tp"] / max(1, tot["truth"]), 3),
         "lag_median_s": round(float(np.median(lag)), 2) if lag else None,
         "fp": {k: tot[k] for k in ("fp_not_in_deck", "fp_duplicate", "fp_other")},
         "miss": {k: tot[k] for k in ("miss_seen", "miss_never_seen")},
         "fp_top": [(f"{c} ({k[3:]})", n) for (c, k), n in fp_card.most_common(15)],
         "per_card_truth_top": sorted(((c, dict(v)) for c, v in per_card.items() if v["truth"]), key=lambda kv: -kv[1]["truth"])[:20],
         "per_game": per_game}
  return rep


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--version", type=int, default=1)
  p.add_argument("--katacr", default="/Users/leyanwang/tools/KataCR")
  p.add_argument("--episodes", default=str(HERE.parent / "test_out/dataset_20261107/episodes/*.npy.xz"))
  p.add_argument("--json")
  args = p.parse_args()
  sys.path.insert(0, args.katacr)
  from katacr.constants.label_list import unit_list
  rep = evaluate(sorted(glob.glob(args.episodes)), list(unit_list), args.version)
  for k, v in rep.items():
    if k not in ("per_card_truth_top", "per_game", "fp_top"):
      print(k, v)
  print("fp_top", rep["fp_top"])
  for c, v in rep["per_card_truth_top"]:
    print(f"  {c:18s} {v}")
  if args.json:
    Path(args.json).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
  main()
