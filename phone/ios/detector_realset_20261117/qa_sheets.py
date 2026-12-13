"""QA contact sheets for the relabelled tracks + full labelled frames (reads _labels/*.pkl and _frames/).

Per card and side: one sheet (or several) of tracks, 3 evenly spaced boxes per track (first / middle / last), each
crop with 40 % margin, the followed box drawn, under it the teacher's original class + conf and the age since the
onset.  Header of each track: game, track id, side (OPP / OWN), seed source, hero / evo flag.
Full frames: all labels drawn (teacher: blue own / red enemy; track boxes: yellow, with 'card <- orig class').
Usage: qa_sheets.py ROOT [--tracks-per-sheet 40] [--max-sheets-per-card 3] [--seed 0]
"""
import argparse
import pickle
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rs_common as R  # noqa: E402

CW, CH, TH = 120, 120, 30


def crop(im, xyxy, margin=0.4):
  x0, y0, x1, y1 = xyxy
  w, h = x1 - x0, y1 - y0
  s = max(w, h) * (1 + 2 * margin)
  cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
  X0, Y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
  X1, Y1 = X0 + int(round(s)), Y0 + int(round(s))
  H, W = im.shape[:2]
  pad = np.zeros((Y1 - Y0, X1 - X0, 3), np.uint8)
  sx0, sy0, sx1, sy1 = max(0, X0), max(0, Y0), min(W, X1), min(H, Y1)
  if sx1 > sx0 and sy1 > sy0:
    pad[sy0 - Y0:sy1 - Y0, sx0 - X0:sx1 - X0] = im[sy0:sy1, sx0:sx1]
  cv2.rectangle(pad, (int(x0 - X0), int(y0 - Y0)), (int(x1 - X0), int(y1 - Y0)), (0, 255, 255), 1)
  return cv2.resize(pad, (CW, CH), interpolation=cv2.INTER_AREA)


def tile(img, lines, color=(255, 255, 255)):
  t = np.zeros((CH + TH, CW, 3), np.uint8)
  t[:CH] = img
  for i, ln in enumerate(lines[:2]):
    cv2.putText(t, ln[:22], (2, CH + 12 + 13 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1)
  return t


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("root", type=Path)
  ap.add_argument("--tracks-per-sheet", type=int, default=40)
  ap.add_argument("--max-sheets-per-card", type=int, default=3)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--full-frames", type=int, default=12)
  ap.add_argument("--out", default="qa")
  args = ap.parse_args()
  root = args.root
  out = root / args.out
  (out / "sheets").mkdir(parents=True, exist_ok=True)
  (out / "frames").mkdir(parents=True, exist_ok=True)
  games = {f.stem: pickle.load(open(f, "rb")) for f in sorted((root / "_labels").glob("*.pkl"))}
  # (card, side) -> list of (tag, track, [(step, label)])
  by = defaultdict(list)
  for tag, g in games.items():
    lab = defaultdict(list)
    for fr in g["frames"]:
      for l in fr["labels"]:
        if l["src"] == "track":
          lab[l["tid"]].append((fr["step"], l, fr["T"], bool(fr["drops"])))
    for tr in g["tracks"]:
      if lab.get(tr["id"]):
        by[(tr["card"], tr["side"])].append((tag, tr, lab[tr["id"]]))
  rnd = random.Random(args.seed)
  index = []
  imcache = {}

  def img(tag, step):
    k = (tag, step)
    if k not in imcache:
      if len(imcache) > 400:
        imcache.clear()
      imcache[k] = cv2.imread(str(root / "_frames" / tag / f"{step:05d}.jpg"))
    return imcache[k]

  for (card, side), items in sorted(by.items()):
    items = sorted(items, key=lambda x: (x[0], x[1]["id"]))
    if len(items) > args.tracks_per_sheet * args.max_sheets_per_card:
      items = sorted(rnd.sample(items, args.tracks_per_sheet * args.max_sheets_per_card), key=lambda x: (x[0], x[1]["id"]))
    for si in range(0, len(items), args.tracks_per_sheet):
      chunk = items[si:si + args.tracks_per_sheet]
      rows = []
      for j in range(0, len(chunk), 4):
        row = []
        for tag, tr, labs in chunk[j:j + 4]:
          k = len(labs)
          picks = sorted({0, k // 2, k - 1})
          while len(picks) < 3:
            picks.append(picks[-1])
          tiles = []
          for n, pi in enumerate(picks):
            step, l, T, dropped = labs[pi]
            im = img(tag, step)
            c = crop(im, l["xyxy"])
            head = f"{tag[-4:]}#{tr['id']} {'OPP' if side else 'OWN'} {tr['source'][:3]} {tr['kind']}" if n == 0 else \
              f"{R.NAMES[l['cls']][:14]} b{l['bel']}"
            sub = f"{R.NAMES[l['orig_cls']][:13]} {l['orig_conf']:.2f} b{l['orig_bel']}"
            tiles.append(tile(c, [head, f"+{T - tr['t_on']:.1f}s {sub}"], (0, 0, 255) if dropped else (255, 255, 255)))
          row.append(np.concatenate(tiles, 1))
          row.append(np.full((CH + TH, 6, 3), 90, np.uint8))
        while len(row) < 8:
          row.append(np.zeros((CH + TH, 3 * CW, 3), np.uint8)); row.append(np.full((CH + TH, 6, 3), 90, np.uint8))
        rows.append(np.concatenate(row, 1))
        rows.append(np.full((4, rows[-1].shape[1], 3), 90, np.uint8))
      sheet = np.concatenate(rows, 0)
      name = f"{card}_{'opp' if side else 'own'}_{si // args.tracks_per_sheet}.png"
      cv2.imwrite(str(out / "sheets" / name), sheet)
      index.append((name, len(chunk)))
  # full frames: 12 frames from different games with track boxes, kept frames preferred
  cands = []
  for tag, g in games.items():
    fr = [f for f in g["frames"] if f["tracks"] and not f["drops"]]
    if fr:
      cands.append((tag, rnd.choice(fr)))
  rnd.shuffle(cands)
  for tag, fr in cands[: args.full_frames]:
    im = img(tag, fr["step"]).copy()
    for l in fr["labels"]:
      x0, y0, x1, y1 = [int(v) for v in l["xyxy"]]
      nm = R.NAMES[l["cls"]]
      if l["src"] == "track":
        col = (0, 255, 255)
        txt = f"{nm}<-{R.NAMES[l['orig_cls']]} {l['orig_conf']:.2f}"
        cv2.rectangle(im, (x0, y0), (x1, y1), col, 2)
      else:
        col = (0, 0, 255) if l["bel"] else (255, 128, 0)
        txt = "" if nm in ("bar", "bar-level", "tower-bar", "king-tower-bar") else f"{nm} {l['orig_conf']:.2f}"
        cv2.rectangle(im, (x0, y0), (x1, y1), col, 1)
      if txt:
        cv2.putText(im, txt, (x0, max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)
    cv2.putText(im, f"{tag} step {fr['step']} T {fr['T']:.1f}", (5, 892), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.imwrite(str(out / "frames" / f"{tag}_{fr['step']:05d}.png"), im)
  (out / "sheets_index.txt").write_text("\n".join(f"{n}\t{k}" for n, k in index) + "\n")
  print(len(index), "sheets")


if __name__ == "__main__":
  main()
