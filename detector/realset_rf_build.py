"""Build the full-class real-frame fine-tuning set for the KataCR unit detectors (detector1/2_v0.7.13) from the
Roboflow InkGamesArrow 'Clash royale' v27 export (CC BY 4.0).  2026-11-17.

Input frames: the 1,408 full-screen 2.16-aspect frames kept by eval_detector_roboflow.py, with the grouped split of
addon_prep.py (~/tools/datasets/addon_det/split.json: train 985 / val 141 / test 282).  Frames not in the split are
reported and left out.

Image: the arena crop exactly as live.  Live, VisualFusion.process (katacr/policy/visualization/visual_fusion.py) calls
process_part(frame, 2) (katacr/build_dataset/utils/split_part.py) on the BGR frame and feeds the result to
ComboDetector.infer.  process_part crops with int() pixel edges from split_bbox_params['part2_2.16'] and resizes to
part_sizes['part2'] = (576, 896) with cv2.resize(image, target_size, cv2.INTER_CUBIC); that third positional argument
is cv2's `dst`, not `interpolation`, so the resize is really the default INTER_LINEAR.  We call the same function, so
the pixels are identical; saved as JPEG quality 95.

Labels (KataCR layout, one line per box): global_class_idx cx cy w h bel, normalised to the 576x896 crop, bel 1 = enemy.
  GT     : every Roboflow object whose class maps (realset_rf_classmap_corrected.json) to a KataCR class held by
           detector1 or detector2.  Polygons -> bounding box.  Box clipped to the crop; dropped if < 50 % of its area is
           inside or the clipped box is < 3 px wide / high.
  pseudo : base-detector predictions saved in det_v0713_inkgames_v27.jsonl (ComboDetector, conf floor 0.1), kept at
           conf >= 0.5 for pseudo classes only = KataCR classes Roboflow never labels (bars, clock, emote, symbols,
           some spells / projectiles), minus evolutions of cards Roboflow labels (NOT_PSEUDO) and minus classes whose
           boxes were mostly wrong when viewed (PSEUDO_UNRELIABLE); PSEUDO_STRICT classes need conf >= 0.7.
           Dropped: IoU >= 0.5 with any GT box (mapped or not); non-bar boxes >= 50 % inside an unmapped unit;
           static artefacts (same pixel box in >= 10 frames of >= 4 groups, see static_fp).
  unmapped units (new_card: true, post-2024 cards, unknown card) are not labelled; the frame gets has_unmapped.

Output (--out, default ~/tools/datasets/realset_rf_20261117):
  images/part2/{train,val,test}/<stem>.jpg + <stem>.txt     (path contains /images/part2/ as CRDataset needs)
  {train,val,test}.txt        absolute image paths
  manifest.jsonl              one line per frame
  class_counts.csv / .json    per class x split x side: gt and pseudo boxes
  build_summary.json          totals, flags, pseudo classes, crop-transform check
Usage: python -I realset_rf_build.py [--out DIR] [--check-n 200]
"""
import argparse, collections, csv, json, random, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KATACR = Path.home() / "tools/KataCR"
DATA = Path.home() / "tools/datasets/roboflow_inkgames_v27"
RUN = Path.home() / "tools/datasets/eval_out/det_v0713_inkgames_v27.jsonl"
SPLIT = Path.home() / "tools/datasets/addon_det/split.json"
PSEUDO_CONF, PSEUDO_IOU, MIN_INSIDE, MIN_PX = 0.5, 0.5, 0.5, 3.0
# KataCR evolution classes of cards that Roboflow does label (as normal or EV): a detector box of these without a GT
# match is a missed GT unit or a false positive, not an unlabelled object type -> never pseudo-labelled.
NOT_PSEUDO = {"battle-ram-evolution", "ice-spirit-evolution", "mortar-evolution", "royal-recruit-evolution",
              "wall-breaker-evolution"}
# Never-labelled classes whose base-detector boxes (conf >= 0.5) were mostly wrong when viewed on 2026-11-17
# (5-6 random crops each): big spell boxes over the 2v2 king-tower area, UI chat bubbles / card-play text read as
# spells, bombs on random units, 'elixir' on level badges and replay text.  Not pseudo-labelled at all.
PSEUDO_UNRELIABLE = {"clone", "poison", "graveyard", "earthquake", "lightning", "tornado", "zap", "arrows",
                     "royal-delivery", "bomb", "elixir"}
# About half right when viewed (axe, evolution-symbol, freeze, dagger-duchess-tower-bar) or too rare to view:
# pseudo-labelled only at conf >= 0.7.
PSEUDO_STRICT = {"axe", "evolution-symbol", "freeze", "dagger-duchess-tower-bar", "skeleton-king-bar",
                 "skeleton-king-skill", "ice-spirit-evolution-symbol", "phoenix-egg", "phoenix-small", "goblin-ball"}
PSEUDO_STRICT_CONF = 0.7


BAR_LIKE = {"bar", "bar-level", "tower-bar", "king-tower-bar", "dagger-duchess-tower-bar", "skeleton-king-bar", "clock"}


def inside_frac(a, b):
  """Fraction of box a's area inside box b."""
  ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
  return ix * iy / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))


def iou(a, b):
  ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
  inter = ix * iy
  u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
  return inter / u if u > 0 else 0.0


def detector_classes():
  out = {}
  for k in (1, 2):
    txt = (KATACR / f"katacr/yolov8/detector{k}/data.yaml").read_text()
    out[k] = [n for n in re.findall(r"^\s+\d+: (\S+)$", txt, re.M) if not n.startswith("padding")]
  return out


def orig_name(fname):
  return re.split(r"_(?:png|jpg|jpeg|webp)\.rf\.", fname, maxsplit=1, flags=re.I)[0]


def read_objects(lab_path, W, H, crop):
  """Roboflow label file -> list of (class_id, [xa, ya, xb, yb] in arena-crop pixels, unclipped)."""
  x0, y0, cw, ch, aw, ah = crop
  sx, sy = aw / cw, ah / ch
  objs = []
  for line in lab_path.read_text().split("\n"):
    p = line.split()
    if not p:
      continue
    v = [float(t) for t in p[1:]]
    if len(v) == 4:
      xc, yc, w, h = v; xs = [xc - w / 2, xc + w / 2]; ys = [yc - h / 2, yc + h / 2]
    else:
      xs, ys = v[0::2], v[1::2]
    box = [(min(xs) * W - x0) * sx, (min(ys) * H - y0) * sy, (max(xs) * W - x0) * sx, (max(ys) * H - y0) * sy]
    objs.append((int(p[0]), box))
  return objs


STATIC_OK = {"tower-bar", "king-tower-bar", "dagger-duchess-tower-bar"}   # tower bars sit still by nature


def static_fp(frames, run, split_of, pseudo_cls, np, tol=4.0, min_groups=4, min_frames=10):
  """Pseudo candidates that the base detector fires at the same pixel box (all 4 edges within tol px) in many
  frames of >= min_groups different source groups.  Seen on 2026-11-17 (all locations viewed): 'bar' on the blue
  lane strips beside one own-king-tower skin; 'elixir' / 'emote' on UI of replay-layout frames (opponent hand card
  costs, 'Next' card, the x2 elixir sign); 'bar-level' on one princess-tower skin.  Static 'bar-level' boxes outside
  towers were real (full-health units show a badge without a bar) and are kept.
  Returns {(file, cls, box_tuple)} to drop."""
  per = collections.defaultdict(list)
  for k in frames:
    for p in run[k]["pred"]:
      if p["conf"] >= PSEUDO_CONF and p["cls"] in pseudo_cls and p["cls"] not in STATIC_OK:
        per[p["cls"]].append((k, tuple(p["box"])))
  def inside_tower(k, b):           # the only bar-level artefact seen: badge read on one princess-tower skin
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return any(g["katacr"] in ("queen-tower", "king-tower", "cannoneer-tower", "dagger-duchess-tower")
               and g["box"][0] < cx < g["box"][2] and g["box"][1] < cy < g["box"][3] for g in run[k]["gt"])

  drop = set()
  for c, lst in per.items():
    B = np.array([b for _, b in lst], dtype=np.float64)
    keys = [k for k, _ in lst]
    for i in range(len(lst)):
      near = np.where(np.abs(B - B[i]).max(1) <= tol)[0]
      fr = {keys[j] for j in near}
      if len(fr) >= min_frames and len({split_of[f]["group"] for f in fr}) >= min_groups:
        if c == "bar-level" and not inside_tower(keys[i], lst[i][1]):
          continue                    # units (full health: badge, no bar) often stand at the same spot: keep
        drop.add((keys[i], c, lst[i][1]))
  return drop


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", type=Path, default=Path.home() / "tools/datasets/realset_rf_20261117")
  ap.add_argument("--classmap", type=Path, default=HERE / "realset_rf_classmap_corrected.json")
  ap.add_argument("--check-n", type=int, default=200)
  ap.add_argument("--limit", type=int, default=0)
  a = ap.parse_args()
  sys.path.insert(0, str(KATACR))
  import cv2
  import numpy as np
  import katacr.build_dataset.constant as const
  from katacr.build_dataset.utils.split_part import process_part
  from katacr.constants.label_list import unit2idx

  det = detector_classes()
  held = set(det[1]) | set(det[2])
  where = {c: "+".join(f"det{k}" for k in (1, 2) if c in det[k]) for c in held}
  rows = json.load(open(a.classmap))
  cmap = {r["id"]: r for r in rows}
  mapped = {r["katacr"] for r in rows if r["katacr"]}
  assert mapped <= held, mapped - held
  never = sorted(held - mapped)
  pseudo_cls = sorted(held - mapped - NOT_PSEUDO - PSEUDO_UNRELIABLE)
  split_of = json.load(open(SPLIT))
  run = {}
  for line in open(RUN):
    d = json.loads(line)
    if "skipped" not in d:
      run[d["file"]] = d
  missing = sorted(set(run) - set(split_of))
  frames = [k for k in run if k in split_of]
  if a.limit:
    frames = frames[:a.limit]
  print(f"frames in run {len(run)}  in split {len(frames)}  not in split {len(missing)}")

  static = static_fp(frames, run, split_of, pseudo_cls, np)
  print("static pseudo false positives dropped:", dict(collections.Counter(c for _, c, _ in static)))
  a.out.mkdir(parents=True, exist_ok=True)
  lists = collections.defaultdict(list)
  counts = collections.Counter()           # (class, split, side, kind)
  special = collections.Counter()          # (rf class, katacr, variant, split)
  totals = collections.Counter()
  pseudo_skipped = collections.Counter()
  pseudo_static = collections.Counter()
  pseudo_lowconf = collections.Counter()
  pseudo_on_unmapped = collections.Counter()
  totals_layout = collections.Counter()
  unl_hi = collections.Counter()           # high-conf unit preds of GT-labelled classes with no GT overlap
  check_keys = set(random.Random(0).sample(frames, min(a.check_n, len(frames))))
  max_err, n_cmp, errs, errs_float = 0.0, 0, [], []
  man = open(a.out / "manifest.jsonl", "w")
  part = "part2_" + [n for n, r in const.ratio.items() if r[0] <= 2436 / 1125 <= r[1]][0]
  for n, key in enumerate(frames):
    sp = split_of[key]["split"]
    src_split, name = key.split("/", 1)
    img = cv2.imread(str(DATA / src_split / "images" / name))
    H, W = img.shape[:2]
    arena, (bx, by, bw, bh) = process_part(img, 2, verbose=True)
    ah, aw = arena.shape[:2]
    # exactly the integer pixel window extract_bbox() cuts before resizing
    x0, y0, cw, ch = int(W * bx), int(H * by), int(W * bw), int(H * bh)
    crop = (x0, y0, cw, ch, aw, ah)
    objs = read_objects(DATA / src_split / "labels" / (Path(name).stem + ".txt"), W, H, crop)
    lines, gt_boxes, unmapped, unmapped_boxes = [], [], collections.Counter(), []
    flags = collections.Counter()
    for cid, box in objs:
      m = cmap[cid]
      xa, ya, xb, yb = max(0, box[0]), max(0, box[1]), min(aw, box[2]), min(ah, box[3])
      area = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
      inside = max(0, xb - xa) * max(0, yb - ya) / area
      if inside < MIN_INSIDE or xb - xa < MIN_PX or yb - ya < MIN_PX:
        flags["gt_dropped_outside"] += 1
        continue
      gt_boxes.append([xa, ya, xb, yb])
      if m["side"] is None:                       # TowerDown: tower rubble, no KataCR class
        flags["towerdown"] += 1
        continue
      if not m["katacr"]:
        unmapped[m["roboflow"]] += 1
        unmapped_boxes.append([xa, ya, xb, yb])
        continue
      bel = 1 if m["side"] == "enemy" else 0
      lines.append(f"{unit2idx[m['katacr']]} {(xa + xb) / 2 / aw:.6f} {(ya + yb) / 2 / ah:.6f} "
                   f"{(xb - xa) / aw:.6f} {(yb - ya) / ah:.6f} {bel}")
      counts[(m["katacr"], sp, m["side"], "gt")] += 1
      flags["gt"] += 1; flags["gt_" + m["side"]] += 1
      if m["variant"] in ("evolution", "hero"):
        flags["n_" + m["variant"]] += 1
        special[(m["roboflow"], m["katacr"], m["variant"], sp)] += 1
    # pseudo labels from the saved base-detector run (boxes already in arena-crop pixels)
    d = run[key]
    for p in d["pred"]:
      if p["conf"] < PSEUDO_CONF:
        continue
      if p["cls"] not in pseudo_cls:
        if p["conf"] >= 0.7 and p["cls"] in mapped and p["cls"] not in (
            "king-tower", "queen-tower", "cannoneer-tower", "dagger-duchess-tower") \
            and all(iou(p["box"], g) < 0.3 for g in gt_boxes):
          unl_hi[p["cls"]] += 1; flags["unit_pred_no_gt"] += 1
        continue
      if p["cls"] in PSEUDO_STRICT and p["conf"] < PSEUDO_STRICT_CONF:
        pseudo_lowconf[p["cls"]] += 1
        continue
      if any(iou(p["box"], g) >= PSEUDO_IOU for g in gt_boxes):
        pseudo_skipped[p["cls"]] += 1
        continue
      if p["cls"] not in BAR_LIKE and any(inside_frac(p["box"], g) >= 0.5 for g in unmapped_boxes):
        pseudo_on_unmapped[p["cls"]] += 1        # e.g. 'dirt' read on a Rune Giant
        continue
      if (key, p["cls"], tuple(p["box"])) in static:
        pseudo_static[p["cls"]] += 1
        continue
      xa, ya, xb, yb = max(0, p["box"][0]), max(0, p["box"][1]), min(aw, p["box"][2]), min(ah, p["box"][3])
      if xb - xa < 1 or yb - ya < 1:
        continue
      side = "enemy" if p["bel"] == 1 else "own"
      lines.append(f"{unit2idx[p['cls']]} {(xa + xb) / 2 / aw:.6f} {(ya + yb) / 2 / ah:.6f} "
                   f"{(xb - xa) / aw:.6f} {(yb - ya) / ah:.6f} {int(p['bel'])}")
      counts[(p["cls"], sp, side, "pseudo")] += 1
      flags["pseudo"] += 1
    # crop-transform check against the boxes eval_detector_roboflow.py stored (float crop origin)
    if key in check_keys:
      ours = [b for _, b in objs]
      flt = [b for _, b in read_objects(DATA / src_split / "labels" / (Path(name).stem + ".txt"), W, H,
                                        (bx * W, by * H, bw * W, bh * H, aw, ah))]
      theirs = [g["box"] for g in d["gt"]]
      for g in theirs:                              # eval kept objects whose centre is inside the crop
        e = min(max(abs(u - v) for u, v in zip(b, g)) for b in ours)
        e2 = min(max(abs(u - v) for u, v in zip(b, g)) for b in flt)
        max_err = max(max_err, e); n_cmp += 1
        errs.append(e); errs_float.append(e2)
    kt = collections.Counter(cmap[c]["side"] for c, _ in objs if cmap[c]["katacr"] == "king-tower")
    is2v2 = kt["enemy"] >= 2 or kt["own"] >= 2
    # screen layout differs from a normal battle (replay / TV view with a top banner): the arena sits ~150 px lower
    # in the crop and the own king tower is cut off.  Normal frames: enemy king tower top < 120 px.
    ek = [b for c, b in objs if cmap[c]["katacr"] == "king-tower" and cmap[c]["side"] == "enemy"]
    shifted = bool(ek) and min(b[1] for b in ek) > 150
    totals_layout[sp] += shifted
    stem = f"{n:04d}_{re.sub(r'[^A-Za-z0-9_-]+', '_', orig_name(name))[:60]}"
    dd = a.out / "images" / "part2" / sp
    dd.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dd / f"{stem}.jpg"), arena, [cv2.IMWRITE_JPEG_QUALITY, 95])
    (dd / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    lists[sp].append(str(dd / f"{stem}.jpg"))
    rec = {"image": f"images/part2/{sp}/{stem}.jpg", "source": key, "group": split_of[key]["group"], "split": sp,
           "is_2v2": is2v2, "layout_shifted": shifted, "king_towers": {"enemy": kt["enemy"], "own": kt["own"]},
           "has_unmapped": bool(unmapped), "unmapped": dict(unmapped),
           "n_gt": flags["gt"], "n_gt_enemy": flags["gt_enemy"], "n_gt_own": flags["gt_own"],
           "n_evolution": flags["n_evolution"], "n_hero": flags["n_hero"], "n_pseudo": flags["pseudo"],
           "n_gt_dropped_outside": flags["gt_dropped_outside"], "n_towerdown": flags["towerdown"],
           "n_unit_pred_no_gt": flags["unit_pred_no_gt"], "crop_px": [x0, y0, cw, ch], "src_wh": [W, H]}
    man.write(json.dumps(rec) + "\n")
    totals[f"{sp} frames"] += 1
    totals[f"{sp} 2v2"] += is2v2
    totals[f"{sp} has_unmapped"] += bool(unmapped)
    totals[f"{sp} has_unmapped_unit"] += any(not k.endswith("PanTower") for k in unmapped)
    for k in ("gt_enemy", "gt_own", "pseudo", "gt_dropped_outside", "n_evolution", "n_hero"):
      totals[f"{sp} {k}"] += flags[k]
    for k, v in unmapped.items():
      totals[f"{sp} unmapped objects"] += v
    if n % 200 == 0:
      print(n, key, flush=True)
  man.close()
  for sp, l in lists.items():
    (a.out / f"{sp}.txt").write_text("\n".join(l) + "\n")
  splits = ("train", "val", "test")
  with open(a.out / "class_counts.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["class", "global_idx", "detector", "kind"] + [f"{s}_{side}" for s in splits for side in ("enemy", "own")] + ["total"])
    for c in sorted({k[0] for k in counts}, key=lambda c: unit2idx[c]):
      for kind in ("gt", "pseudo"):
        vals = [counts[(c, s, side, kind)] for s in splits for side in ("enemy", "own")]
        if sum(vals):
          w.writerow([c, unit2idx[c], where[c], kind] + vals + [sum(vals)])
  json.dump({f"{c}|{s}|{side}|{kind}": v for (c, s, side, kind), v in sorted(counts.items())},
            open(a.out / "class_counts.json", "w"), indent=0)
  summary = {
    "frames": len(frames), "not_in_split": missing, "totals": dict(sorted(totals.items())),
    "never_labelled_by_roboflow": never, "pseudo_classes": pseudo_cls,
    "pseudo_strict_conf0.7": sorted(PSEUDO_STRICT & set(pseudo_cls)), "not_pseudo_evo_of_labelled_card": sorted(NOT_PSEUDO),
    "not_pseudo_unreliable": sorted(PSEUDO_UNRELIABLE),
    "pseudo_dropped_strict_conf": dict(pseudo_lowconf),
    "pseudo_dropped_inside_unmapped_unit": dict(pseudo_on_unmapped),
    "pseudo_boxes": {c: sum(v for k, v in counts.items() if k[0] == c and k[3] == "pseudo") for c in pseudo_cls},
    "pseudo_skipped_overlap": dict(pseudo_skipped),
    "pseudo_dropped_static_fp": dict(pseudo_static),
    "layout_shifted_frames": totals_layout,
    "special_objects": [{"rf": k[0], "katacr": k[1], "variant": k[2], "split": k[3], "n": v}
                        for k, v in sorted(special.items())],
    "unit_pred_conf0.7_no_gt": dict(unl_hi.most_common()),
    "crop_check": {"frames": len(check_keys), "boxes": n_cmp, "max_abs_err_px": round(max_err, 3),
                   "median_abs_err_px": round(float(np.median(errs)), 3) if errs else None,
                   "max_abs_err_px_if_float_origin_like_eval": round(max(errs_float), 4) if errs_float else None,
                   "note": "eval_detector_roboflow.py used the float crop origin bx*W; process_part cuts at "
                           "int(bx*W), so ours follows the real pixel window"},
    "source_sizes": dict(collections.Counter(f"{run[k]['W']}x{run[k]['H']}" for k in frames).most_common()),
    "classmap": str(a.classmap), "part": part, "image_size": [576, 896], "jpeg_quality": 95,
  }
  json.dump(summary, open(a.out / "build_summary.json", "w"), indent=1)
  print(json.dumps({k: summary[k] for k in ("frames", "totals", "pseudo_boxes", "crop_check")}, indent=1))


if __name__ == "__main__":
  main()
