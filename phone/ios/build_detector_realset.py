"""Real-frame detector fine-tune set from the user's 8 RoyaleAPI-bound games (2026-11-10).

Offline only (recorded videos, no phone, no network).  Per game:

* decode the battle at ``--fps`` (same HDR->SDR decoding as extract_demo_sar),
  crop the arena (``process_part(image, 2)``) and run both author YOLO
  detectors raw (no tracker, conf floor 0.1);
* teacher labels: every box with conf >= ``--teacher-conf``;
* truth relabel: every opponent play of a single-unit troop/building card
  (RoyaleAPI card, time, cell) is followed from its cell for up to
  ``--track-s`` seconds by nearest-box association; the followed boxes get the
  true unit class (Hero versions -> base unit) and belong=enemy.  A candidate
  box is taken only if its class is the true unit or a class that cannot come
  from either deck (never steal a plausible unit, e.g. tombstone skeletons);
* frame dropped when (a) a confident enemy/own troop box has a class that no
  deck card can produce, or (b) a followed unit should be visible (0.6-3 s
  after its play) but has no box -- so missed units are not taught as
  background.

Split: first ``--train-fraction`` of each game's frames -> train, the rest ->
test (held out; frames within 4 s of the split are dropped from both).
Output: ``images/{train,test}/*.jpg`` + YOLO label txt next to each image in the
author's format (global unit idx, cx, cy, w, h, belong; normalised),
``manifest.jsonl``, ``SUMMARY.json`` and relabel contact sheets.
"""
from __future__ import annotations

import argparse
import io
import json
import lzma
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

IOS = Path(__file__).resolve().parent
sys.path.insert(0, str(IOS))

VIDEOS = [
  ("/Users/leyanwang/Downloads/ScreenRecording_11-07-2026 13-33-39_1.MP4", "2026-11-07T19:33:39+00:00", 378.54),
  ("/Users/leyanwang/Downloads/ScreenRecording_11-07-2026 13-40-56_1.MP4", "2026-11-07T19:40:56+00:00", 1191.25),
]
SDR_WHITE_NITS = 203.0

OUR_DECK = ["hog-rider", "musketeer", "ice-golem", "cannon", "skeletons-ev1", "ice-spirit-ev1", "the-log", "fireball"]
# card -> units it can put on the arena (beyond its own name)
EXTRA_UNITS = {
  "hog-rider": {"hog"}, "skeletons": {"skeleton"}, "skeleton-army": {"skeleton"}, "guards": {"guard"},
  "archers": {"archer"}, "elite-barbarians": {"elite-barbarian"}, "barbarians": {"barbarian"},
  "goblin-gang": {"goblin", "spear-goblin"}, "goblin-barrel": {"goblin"}, "skeleton-barrel": {"skeleton"},
  "barbarian-barrel": {"barbarian"}, "battle-ram": {"barbarian"}, "witch": {"skeleton"},
  "tombstone": {"skeleton"}, "graveyard": {"skeleton"}, "furnace": {"fire-spirit"},
  "royal-delivery": {"royal-recruit"}, "giant-skeleton": {"bomb"}, "balloon": {"bomb"}, "miner": {"dirt"},
  "lumberjack": {"rage"}, "little-prince": {"royal-guardian"}, "electro-wizard": set(), "ice-golem": set(),
}
# cards whose play puts exactly one main unit with the card's own class on the arena
SINGLE_UNIT = {
  "wizard", "miner", "balloon", "giant-skeleton", "mini-pekka", "cannon", "ice-golem", "dart-goblin", "pekka",
  "firecracker", "little-prince", "dark-prince", "musketeer", "bomb-tower", "witch", "tombstone", "ice-wizard",
  "knight", "lumberjack", "furnace", "bandit", "electro-wizard", "hog-rider",
}
NON_TROOP = None  # filled from the author's lists at runtime


def base_card(card: str) -> tuple[str, str]:
  for suf, kind in (("-ev1", "evo"), ("-ev2", "evo"), ("-hero", "hero")):
    if card.endswith(suf):
      return card[: -len(suf)], kind
  return card, ""


def deck_units(deck, unit2idx) -> set:
  out = set()
  for card in deck:
    base, kind = base_card(card)
    names = {base, base.rstrip("s")} | EXTRA_UNITS.get(base, set())
    for n in list(names):
      names.add(n + "-evolution")
    out |= {n for n in names if n in unit2idx}
  return out


def load_episode(path):
  import numpy as np
  return np.load(io.BytesIO(lzma.open(path).read()), allow_pickle=True).item()


def video_for(wall0, wall1):
  for path, start, dur in VIDEOS:
    s = datetime.fromisoformat(start).timestamp()
    if s <= wall0 and wall1 <= s + dur + 1:
      return path, s
  return None, None


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--episodes", type=Path, default=IOS / "test_out/dataset_20261107/episodes")
  p.add_argument("--output-dir", type=Path, default=Path("/Users/leyanwang/tools/KataCR-perception-cache/20261110/detector_realset"))
  p.add_argument("--fps", type=float, default=2.5)
  p.add_argument("--teacher-conf", type=float, default=0.5)
  p.add_argument("--candidate-conf", type=float, default=0.1)
  p.add_argument("--track-s", type=float, default=20.0)
  p.add_argument("--train-fraction", type=float, default=0.6)
  p.add_argument("--max-games", type=int, default=99)
  p.add_argument("--games", default=None, help="slice start:end over the sorted episode files")
  args = p.parse_args(argv)
  out = args.output_dir
  if out.exists() and any(out.iterdir()):
    raise FileExistsError(f"fresh output directory required: {out}")
  for split in ("train", "test"):
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
  (out / "sheets").mkdir(exist_ok=True)
  os.environ.update(JAX_PLATFORMS="cpu", KATACR_CONTROL="none", KATACR_TAP_MODE="dry")
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS", None)

  import cv2
  import numpy as np
  import training_camp_live as live
  from extract_bbd_states import video_frames
  live._prepare_full_katacr(live.DEFAULT_SOURCE_ROOT)
  summary = Counter()
  relabel_by_card = defaultdict(Counter)
  manifest = (out / "manifest.jsonl").open("w")
  with live.shadow.KataCRRuntimePatches(live.DEFAULT_CHECKPOINT_ROOT, live.DEFAULT_PADDLEOCR_ROOT):
    from katacr.yolov8.combo_detect import ComboDetector, path_detectors
    from katacr.build_dataset.utils.split_part import process_part
    from katacr.policy.perceptron.utils import pixel2cell, cell2pixel
    from katacr.constants import label_list as L
    idx2unit, unit2idx = L.idx2unit, L.unit2idx
    non_troop = set(L.spell_unit_list) | set(L.other_unit_list) | set(L.background_item_list) | \
      set(L.object_unit_list) | set(L.tower_unit_list) | {"dirt", "bomb", "selected", "padding_0"}
    ui = set(L.other_unit_list) | set(L.tower_unit_list)
    det = ComboDetector(path_detectors, tracker=None, conf=args.candidate_conf)
    our_units = deck_units(OUR_DECK, unit2idx)
    files = sorted(args.episodes.glob("*.npy.xz"))
    if args.games:
      a, b = (int(x) if x else None for x in args.games.split(":"))
      files = files[a:b]
    files = files[: args.max_games]
    for ep_path in files:
      game = ep_path.name.split(".")[0]
      ep = load_episode(ep_path)
      flags = ep["frame_flags"]
      wall0, wall1 = flags[0]["wall"], flags[-1]["wall"]
      video, vstart = video_for(wall0, wall1)
      if video is None:
        summary["games_without_video"] += 1
        continue
      opp_deck = ep["meta"]["opponent_deck"]
      opp_units = deck_units(opp_deck, unit2idx)
      # every opponent unit class is allowed for mirror/clone; plays in wall time
      plays = []
      for step, ps in ep["opponent_plays_by_step"].items():
        for pl in ps:
          if not pl.get("card") or pl.get("is_ability") or pl["card"] == "_invalid" or pl.get("xy") is None:
            continue
          base, kind = base_card(pl["card"])
          deck_kind = next((base_card(c)[1] for c in opp_deck if base_card(c)[0] == base), "")
          plays.append({"wall": flags[step]["wall"], "card": pl["card"], "base": base, "kind": kind or deck_kind,
                        "cell": np.asarray(pl["xy"], float) + 0.5})
      plays.sort(key=lambda d: d["wall"])
      # trackable plays: single-unit card, not an evolution deck slot (evo appearance per play unknown)
      tracks = []
      for pl in plays:
        if pl["base"] in SINGLE_UNIT and pl["kind"] != "evo" and pl["base"] in unit2idx:
          tracks.append({**pl, "cls": unit2idx[pl["base"]], "pos": pl["cell"].copy(), "last_seen": None,
                         "done": False, "boxes": 0})
      n_frames = int((wall1 - wall0) * args.fps)
      split_wall = wall0 + args.train_fraction * (wall1 - wall0)
      frame_rows = []
      for k, (pts, image) in enumerate(video_frames(Path(video), wall0 - vstart, wall1 - wall0, fps=args.fps,
                                                    sdr_white_nits=SDR_WHITE_NITS)):
        wall = vstart + pts
        arena = process_part(image, 2)
        h, w = arena.shape[:2]
        data = det.infer(arena).get_data()
        boxes = []
        for b in data:
          x0, y0, x1, y1 = [float(v) for v in b[:4]]
          boxes.append({"xyxy": (x0, y0, x1, y1), "conf": float(b[-3]), "cls": int(b[-2]), "bel": int(b[-1]),
                        "cell": pixel2cell(np.array([(x0 + x1) / 2, (y0 + y1) / 2])), "taken": None})
        drop = None
        badges = [b for b in boxes if idx2unit[b["cls"]] in ("bar", "bar-level") and b["conf"] >= 0.3]

        def badge_side(bx):
          x0, y0, x1, y1 = bx["xyxy"]
          bh = y1 - y0
          sides = {b["bel"] for b in badges
                   if x0 - 5 <= (b["xyxy"][0] + b["xyxy"][2]) / 2 <= x1 + 5
                   and y0 - 0.6 * bh <= (b["xyxy"][1] + b["xyxy"][3]) / 2 <= y0 + 0.35 * bh}
          return 1 if sides == {1} else (0 if 0 in sides else None)
        # (b) follow truth units
        for tr in tracks:
          if tr["done"] or wall < tr["wall"] - 0.2:
            continue
          age = wall - tr["wall"]
          if age > args.track_s:
            tr["done"] = True
            continue
          radius = 1.2 if tr["last_seen"] is None else 1.2 + 1.5 * (wall - tr["last_seen"])
          best, best_d = None, None
          for bx in boxes:
            name = idx2unit[bx["cls"]]
            if bx["taken"] is not None or bx["conf"] < args.candidate_conf or name in ui:
              continue
            if bx["bel"] != 1 and bx["cls"] != tr["cls"] and badge_side(bx) != 1:
              continue  # our-side box: only if a red (enemy) bar/level badge sits on it and no blue one
            plausible_other = (name in opp_units or name in our_units) and bx["cls"] != tr["cls"]
            if plausible_other or name in non_troop and bx["cls"] != tr["cls"]:
              continue
            d = float(np.linalg.norm(bx["cell"] - tr["pos"]))
            if d <= radius and (best is None or d < best_d):
              best, best_d = bx, d
          if best is not None:
            best["taken"] = tr
            tr["pos"], tr["last_seen"] = best["cell"], wall
            tr["boxes"] += 1
          else:
            if 0.6 <= age <= 3.0:
              drop = drop or f"truth_unit_without_box:{tr['base']}"
            if tr["last_seen"] is not None and wall - tr["last_seen"] > 1.0:
              tr["done"] = True
        labels, relabels = [], []
        for bx in boxes:
          name = idx2unit[bx["cls"]]
          tr = bx["taken"]
          if tr is not None:
            if bx["cls"] != tr["cls"]:
              relabels.append((tr["base"], name, round(bx["conf"], 2)))
            labels.append((tr["cls"], bx["xyxy"], 1))
            continue
          if bx["conf"] < args.teacher_conf:
            continue
          if name not in non_troop:
            allowed = opp_units if bx["bel"] == 1 else our_units
            if name not in allowed:
              drop = drop or f"implausible_{'enemy' if bx['bel'] == 1 else 'own'}:{name}"
          labels.append((bx["cls"], bx["xyxy"], bx["bel"]))
        if abs(wall - split_wall) < 4.0:
          drop = drop or "split_margin"
        split = "train" if wall < split_wall else "test"
        row = {"game": game, "k": k, "wall": round(wall, 2), "split": split, "labels": len(labels),
               "relabels": relabels, "drop": drop}
        summary["frames"] += 1
        if drop:
          summary["dropped:" + drop.split(":")[0]] += 1
          manifest.write(json.dumps(row) + "\n")
          continue
        name = f"{game}_{k:05d}"
        cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), arena, [cv2.IMWRITE_JPEG_QUALITY, 95])
        with (out / "images" / split / f"{name}.txt").open("w") as fh:
          for cls, (x0, y0, x1, y1), bel in labels:
            x0, x1 = max(0.0, x0), min(float(w), x1)
            y0, y1 = max(0.0, y0), min(float(h), y1)
            if x1 - x0 < 2 or y1 - y0 < 2:
              continue
            fh.write(f"{cls} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} "
                     f"{(y1 - y0) / h:.6f} {bel}\n")
        summary[f"kept_{split}"] += 1
        summary["relabeled_boxes"] += len(relabels)
        for base, old, _ in relabels:
          relabel_by_card[base][old] += 1
        if relabels and summary["sheets"] < 60:
          vis = arena.copy()
          for cls, (x0, y0, x1, y1), bel in labels:
            col = (0, 0, 255) if bel else (255, 0, 0)
            cv2.rectangle(vis, (int(x0), int(y0)), (int(x1), int(y1)), col, 1)
          for bx in boxes:
            if bx["taken"] is not None:
              x0, y0, x1, y1 = [int(v) for v in bx["xyxy"]]
              cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 255), 2)
              cv2.putText(vis, f"{bx['taken']['base']} (was {idx2unit[bx['cls']]} {bx['conf']:.2f})",
                          (x0, max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
          cv2.imwrite(str(out / "sheets" / f"{name}.jpg"), vis)
          summary["sheets"] += 1
        manifest.write(json.dumps(row) + "\n")
        if k % 100 == 0:
          print(json.dumps({"game": game, "k": k, "of": n_frames, **{x: summary[x] for x in ("kept_train", "kept_test", "relabeled_boxes")}}), flush=True)
      summary["games"] += 1
      summary["tracks"] += len(tracks)
      summary["tracks_with_boxes"] += sum(t["boxes"] > 0 for t in tracks)
  manifest.close()
  result = {"schema": "katacr.detector_realset/v1", "phone_used": False, "args": {k: str(v) for k, v in vars(args).items()},
            "summary": dict(summary), "relabel_by_card": {c: dict(v) for c, v in relabel_by_card.items()}}
  (out / "SUMMARY.json").write_text(json.dumps(result, indent=1))
  print(json.dumps(result, indent=1))


if __name__ == "__main__":
  main()
