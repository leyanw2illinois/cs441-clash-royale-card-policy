"""Step 1 of FINETUNE_PLAN.md: grouped split, arena crops, add-on labels and evolution / hero cut-outs.

Reads the Roboflow v27 frames that eval_detector_roboflow.py kept (aspect 2.16, full iPhone screen).
Writes to OUT (default ~/tools/datasets/addon_det):
  split.json                    file -> {group, split}  (train / val / test by source group)
  crops/<split>/<id>.jpg        576x896 arena crop, exactly like live (process_part(img, 2))
  crops/<split>/<id>.txt        add-on labels, KataCR format: global_idx cx cy w h bel  (normalised, bel 1 = enemy)
                                only evolution / hero objects with a KataCR target name
  cutouts/<cid>.png             RGBA polygon cut-out at crop scale (train groups only are used for pasting)
  cutouts.jsonl                 cid, rf class, target, side, split, size
Usage: python addon_prep.py [--data DIR] [--classmap MAP.json] [--run RUN.jsonl] [--out DIR]
"""
import argparse, ast, collections, json, random, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
IOS = HERE.parents[0] / "katacr_phone_io" / "ios"
sys.path.insert(0, str(IOS))


def orig_name(fname):
  return re.split(r"_(?:png|jpg|jpeg|webp)\.rf\.", fname, maxsplit=1, flags=re.I)[0]


def group_of(fname):
  o = orig_name(fname)
  m = re.match(r"arena_\d+_([0-9a-f-]{36})_frame", o)
  if m:
    return "vid_" + m.group(1)
  m = re.match(r"(.*?)(\d+)$", o)
  if m:
    return f"{m.group(1)}#{int(m.group(2)) // 15}"     # neighbouring screenshot numbers = same game
  return o


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--data", type=Path, default=Path.home() / "tools/datasets/roboflow_inkgames_v27")
  ap.add_argument("--classmap", type=Path, default=HERE / "roboflow_inkgames_v27_classmap.json")
  ap.add_argument("--run", type=Path, default=Path.home() / "tools/datasets/eval_out/det_v0713_inkgames_v27.jsonl")
  ap.add_argument("--out", type=Path, default=Path.home() / "tools/datasets/addon_det")
  ap.add_argument("--seed", type=int, default=0)
  a = ap.parse_args()
  import cv2
  import numpy as np
  sys.path.insert(0, str(Path.home() / "tools/KataCR"))
  from katacr.build_dataset.utils.split_part import process_part
  from katacr.constants.label_list import unit2idx

  cmap = {r["id"]: r for r in json.load(open(a.classmap))}
  special = {i for i, r in cmap.items() if r["variant"] in ("evolution", "hero") and not r["new_card"] and r["katacr"]}
  keep = [json.loads(l)["file"] for l in open(a.run) if "skipped" not in l]

  # objects per file (special only) for stratification
  per_file = {}
  for key in keep:
    split, name = key.split("/", 1)
    lab = a.data / split / "labels" / (Path(name).stem + ".txt")
    ids = [int(l.split()[0]) for l in lab.read_text().split("\n") if l.strip()]
    per_file[key] = collections.Counter(cmap[i]["katacr"] + "|" + cmap[i]["side"] for i in ids if i in special)
  groups = collections.defaultdict(list)
  for key in keep:
    groups[group_of(key.split("/", 1)[1])].append(key)

  # grouped split: every target|side with >= 5 objects gets test (and if possible val) coverage, ~20% test, ~10% val
  rng = random.Random(a.seed)
  gnames = sorted(groups); rng.shuffle(gnames)
  gcount = {g: sum((per_file[k] for k in groups[g]), collections.Counter()) for g in gnames}
  total = sum(gcount.values(), collections.Counter())
  assign = {}
  for want_split, frac in (("test", 0.20), ("val", 0.10)):
    have = collections.Counter(); nfr = 0
    for cls in sorted((c for c, n in total.items() if n >= 5), key=lambda c: total[c]):
      if have[cls]:
        continue
      cand = [g for g in gnames if g not in assign and gcount[g][cls]]
      # keep at least half of each class for training
      cand = [g for g in cand if gcount[g][cls] <= total[cls] / 2]
      if cand:
        g = min(cand, key=lambda g: len(groups[g]))
        assign[g] = want_split; have.update(gcount[g]); nfr += len(groups[g])
    for g in gnames:
      if nfr >= frac * len(keep):
        break
      if g not in assign:
        assign[g] = want_split; have.update(gcount[g]); nfr += len(groups[g])
  for g in gnames:
    assign.setdefault(g, "train")
  split_of = {k: {"group": g, "split": assign[g]} for g in gnames for k in groups[g]}
  a.out.mkdir(parents=True, exist_ok=True)
  json.dump(split_of, open(a.out / "split.json", "w"), indent=0)

  # crops, labels, cut-outs
  (a.out / "cutouts").mkdir(exist_ok=True)
  man = open(a.out / "cutouts.jsonl", "w")
  stats = collections.Counter(); cid = 0
  for n, key in enumerate(keep):
    sp = split_of[key]["split"]
    split, name = key.split("/", 1)
    img = cv2.imread(str(a.data / split / "images" / name))
    H, W = img.shape[:2]
    arena, (bx, by, bw, bh) = process_part(img, 2, verbose=True)
    ah, aw = arena.shape[:2]
    x0, y0, cw, ch = bx * W, by * H, bw * W, bh * H
    sx, sy = aw / cw, ah / ch
    stem = f"{n:04d}"
    d = a.out / "crops" / sp; d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / f"{stem}.jpg"), arena, [cv2.IMWRITE_JPEG_QUALITY, 92])
    rows = []
    for line in (a.data / split / "labels" / (Path(name).stem + ".txt")).read_text().split("\n"):
      p = line.split()
      if not p or int(p[0]) not in special:
        continue
      m = cmap[int(p[0])]
      v = [float(t) for t in p[1:]]
      if len(v) == 4:
        xc, yc, w, h = v; poly = None
        xs = [xc - w / 2, xc + w / 2]; ys = [yc - h / 2, yc + h / 2]
      else:
        xs, ys = v[0::2], v[1::2]; poly = True
      px = np.array([(x * W - x0) * sx for x in xs]); py = np.array([(y * H - y0) * sy for y in ys])
      xa, xb = max(0, px.min()), min(aw, px.max()); ya, yb = max(0, py.min()), min(ah, py.max())
      if xb - xa < 4 or yb - ya < 4 or not (0 <= (px.min() + px.max()) / 2 < aw and 0 <= (py.min() + py.max()) / 2 < ah):
        continue
      bel = 1 if m["side"] == "enemy" else 0
      rows.append(f"{unit2idx[m['katacr']]} {(xa + xb) / 2 / aw:.6f} {(ya + yb) / 2 / ah:.6f} {(xb - xa) / aw:.6f} {(yb - ya) / ah:.6f} {bel}")
      stats[sp + " objects"] += 1
      if poly:
        pts = np.stack([px, py], 1).round().astype(np.int32)
        X, Y, w, h = cv2.boundingRect(pts)
        X, Y = max(0, X), max(0, Y)
        mask = np.zeros((ah, aw), np.uint8); cv2.fillPoly(mask, [pts], 255)
        rgba = np.dstack([arena, mask])[Y:Y + h, X:X + w]
        if rgba.size and rgba[..., 3].mean() > 20:
          cv2.imwrite(str(a.out / "cutouts" / f"{cid:04d}.png"), rgba)
          man.write(json.dumps({"cid": cid, "rf": m["roboflow"], "target": m["katacr"], "side": m["side"],
                                "variant": m["variant"], "split": sp, "frame": f"{sp}/{stem}", "w": int(w), "h": int(h)}) + "\n")
          cid += 1; stats[sp + " cutouts"] += 1
    (d / f"{stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
    stats[sp + " frames"] += 1
  man.close()
  print(dict(sorted(stats.items())))
  print("groups", collections.Counter(assign.values()))


if __name__ == "__main__":
  main()
