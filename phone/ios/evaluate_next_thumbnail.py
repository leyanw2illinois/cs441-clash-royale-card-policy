"""Leave-one-game-out test of the Next-thumbnail matcher; writes the exemplars.

Input: ``build_next_thumbnail_set.py`` output (local cache).  Labelled frames
(``strict`` reads and cycle ``elimination`` windows) are scored with
exemplars from the *other* games only, choosing among every deck card outside
the read hand (the hardest, battle-start case).  The gap threshold is the
smallest gap above every wrong choice, times a safety factor.  Unlabelled
stall / battle-start frames are then scored for coverage, and a contact
sheet is written for a visual check.  No phone, no network.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

IOS = Path(__file__).resolve().parent
sys.path.insert(0, str(IOS))

import next_thumbnail as N  # noqa: E402

CACHE = Path("/Users/leyanwang/tools/KataCR-perception-cache/20261109/next_thumbs")
DECK = ("cannon", "musketeer", "ice-golem", "the-log", "hog-rider", "skeletons", "ice-spirit", "fireball")


def build_exemplars(feats, meta, idx, per_card, rng):
  import numpy as np
  by_card = defaultdict(list)
  for i in idx:
    by_card[meta[i]["label"]].append(i)
  chosen = []
  for card, items in sorted(by_card.items()):
    items = list(items)
    rng.shuffle(items)
    chosen += items[:per_card]
  return N.NextThumbnailMatcher(feats[chosen], [meta[i]["label"] for i in chosen]), chosen


def main(argv=None):
  import numpy as np
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--per-card", type=int, default=80)
  p.add_argument("--safety", type=float, default=1.5)
  p.add_argument("--output", type=Path, default=IOS / "test_out/overnight_20261109/next_deduction/NEXT_THUMBNAIL_EVAL.json")
  p.add_argument("--exemplars", type=Path, default=N.DEFAULT_EXEMPLARS)
  args = p.parse_args(argv)
  crops = np.load(CACHE / "crops.npz")["crops"]
  meta = [json.loads(line) for line in (CACHE / "meta.jsonl").open()]
  feats = np.stack([N.feature(c) for c in crops])
  labelled = [i for i, m in enumerate(meta) if m["label"] in DECK and m["source"] in ("strict", "elimination")]
  games = sorted({meta[i]["game"] for i in labelled})
  rng = np.random.default_rng(0)
  rows = []
  for g in games:
    train = [i for i in labelled if meta[i]["game"] != g]
    matcher, _ = build_exemplars(feats, meta, train, args.per_card, rng)
    for i in labelled:
      if meta[i]["game"] != g:
        continue
      hand = [c for c in (meta[i].get("hand") or []) if c in DECK]
      cands = [c for c in DECK if c not in hand] if len(hand) == 4 else list(DECK)
      if meta[i]["label"] not in cands:
        continue
      sims = matcher.similarities(crops[i])
      best, gap = N.choose(sims, cands)
      rows.append({"i": i, "game": g, "source": meta[i]["source"], "label": meta[i]["label"],
                   "pred": best, "gap": gap, "ncand": len(cands)})
  wrong = [r for r in rows if r["pred"] != r["label"]]
  worst_wrong = max((r["gap"] for r in wrong), default=0.0)
  min_gap = max(0.02, worst_wrong * args.safety)
  acc = [r for r in rows if r["gap"] >= min_gap]
  by_source = defaultdict(Counter)
  for r in rows:
    k = by_source[f"{r['source']}:{r['label']}"]
    k["n"] += 1
    k["correct"] += r["pred"] == r["label"]
    k["accepted"] += r["gap"] >= min_gap
    k["accepted_wrong"] += r["gap"] >= min_gap and r["pred"] != r["label"]
  # final exemplars from every labelled frame; unlabelled windows scored with them
  final, chosen = build_exemplars(feats, meta, labelled, args.per_card, np.random.default_rng(1))
  unl = defaultdict(Counter)
  sheet = defaultdict(list)
  for i, m in enumerate(meta):
    if m["source"] not in ("stall", "start_failure"):
      continue
    own = [j for j in chosen if meta[j]["game"] == m["game"]]
    matcher = final if not own else build_exemplars(
      feats, meta, [j for j in labelled if meta[j]["game"] != m["game"]], args.per_card, np.random.default_rng(1))[0]
    hand = [c for c in (m.get("hand") or []) if c in DECK]
    cands = m.get("candidates") or ([c for c in DECK if c not in hand] if len(hand) == 4 else list(DECK))
    best, gap = N.choose(matcher.similarities(crops[i]), cands)
    key = f"{m['source']}:{m['game']}"
    unl[key]["frames"] += 1
    if gap is not None and gap >= min_gap:
      unl[key]["accepted:" + best] += 1
    if len(sheet[key]) < 1:
      sheet[key].append((i, best, gap))
  np.savez_compressed(args.exemplars, features=feats[chosen].astype(np.float32),
                      labels=np.array([meta[j]["label"] for j in chosen]), min_gap=np.float32(min_gap))
  # contact sheet: one crop per unlabelled window, predicted label in the file
  import cv2
  tiles = []
  for key, items in sorted(sheet.items()):
    i, best, gap = items[0]
    tile = cv2.resize(cv2.cvtColor(crops[i], cv2.COLOR_RGB2BGR), (60, 72), interpolation=cv2.INTER_NEAREST)
    tiles.append(tile)
  if tiles:
    cols = 10
    while len(tiles) % cols:
      tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
    cv2.imwrite(str(args.output.parent / "unlabelled_next_contact_sheet.png"), grid)
  out = {"schema": "katacr.next_thumbnail_eval/v1", "phone_used": False,
         "labelled_frames": len(rows), "games": len(games),
         "wrong_choices": len(wrong), "worst_wrong_gap": worst_wrong, "min_gap": min_gap,
         "accepted": len(acc), "accepted_wrong": sum(r["pred"] != r["label"] for r in acc),
         "by_source_label": {k: dict(v) for k, v in sorted(by_source.items())},
         "wrong_examples": sorted(wrong, key=lambda r: -r["gap"])[:15],
         "unlabelled_windows": {k: dict(v) for k, v in sorted(unl.items())},
         "contact_sheet_order": sorted(sheet),
         "exemplars": {"path": str(args.exemplars), "count": len(chosen),
                       "per_card": dict(Counter(meta[j]["label"] for j in chosen))}}
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(out, indent=1, default=float))
  print(json.dumps({k: out[k] for k in ("labelled_frames", "games", "wrong_choices", "worst_wrong_gap", "min_gap",
                                        "accepted", "accepted_wrong", "by_source_label")}, indent=1, default=float))


if __name__ == "__main__":
  main()
