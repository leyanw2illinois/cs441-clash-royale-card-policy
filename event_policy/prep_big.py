"""Build the training caches for the big run (server).

  own.npz : our self-scraped battles (evaluation + fine-tuning), same decision order as train.py
  hf.npz  : public HF corpus (Cochon123/clash-royale-replays, converted by convert_hf.py) - TRAINING ONLY;
            battles whose tag is in our own scrape are dropped
  vocab.json : card vocabulary shared by both

Usage: prep_big.py --hf PATH/battles.jsonl.gz --own "PATH/*.json" --out cache [--procs 14]
"""
import argparse
import gzip
import json
import re
import zlib
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from data import (DTYPES, Vocab, build_decisions, compact_to_battle, decisions_of, fold_of, load_battles, shrink,
                  side_view, tensorize)

_V = None


def _init(cards):
  global _V
  _V = Vocab(cards=cards)


def _work(lines):
  D = []
  for line in lines:
    b = compact_to_battle(json.loads(line))
    for side in ("team", "opponent"):
      v = side_view(b, side)
      if v is not None:
        D += decisions_of(v)
  if not D:
    return None
  A = shrink(tensorize(D, _V))
  A["battle_hash"] = np.array([zlib.crc32(d["battle"].encode()) & 0x7FFFFFFF for d in D], np.int32)
  return A


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--hf", required=True)
  p.add_argument("--own", required=True)
  p.add_argument("--out", required=True)
  p.add_argument("--procs", type=int, default=14)
  p.add_argument("--limit", type=int, default=0)
  a = p.parse_args()
  out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
  own = load_battles(a.own)
  D = build_decisions(own)
  cnt = Counter()
  for d in D:
    cnt.update(d["hand"]); cnt.update(h[2] for h in d["hist"])
  cards_own = {c for c, n in cnt.items() if n >= 3}
  lines, hf_cnt = [], Counter()
  base = lambda c: re.sub(r"-(ev1|ev2|hero)$", "", c)
  with gzip.open(a.hf, "rt") as f:
    for line in f:
      r = json.loads(line)
      if r["battle_tag"] in own:
        continue
      r["team_cards"] = list(dict.fromkeys(base(c) for c in r["team_cards"]))
      r["opp_cards"] = list(dict.fromkeys(base(c) for c in r["opp_cards"]))
      for e in r["events"]:
        e[1] = base(e[1]); hf_cnt[e[1]] += 1
      lines.append(json.dumps(r))
      if a.limit and len(lines) >= a.limit:
        break
  cards = ["<pad>", "<unk>"] + sorted(cards_own | {c for c, n in hf_cnt.items() if n >= 20})
  (out / "vocab.json").write_text(json.dumps(cards))
  vocab = Vocab(cards=cards)
  A = shrink(tensorize(D, vocab))
  np.savez(out / "own.npz", **A, battle=np.array([d["battle"] for d in D]), player=np.array([d["player"] for d in D]),
           fold_battle=fold_of(D, 5, "battle"), fold_player=fold_of(D, 5, "player"))
  print("own", len(D), "hog", int(A["hog"].sum()), "vocab", len(cards), "hf battles", len(lines), flush=True)
  chunks = [lines[i:i + 300] for i in range(0, len(lines), 300)]
  parts = []
  with Pool(a.procs, initializer=_init, initargs=(cards,)) as pool:
    for k, r in enumerate(pool.imap(_work, chunks)):
      if r is not None:
        parts.append(r)
      if k % 40 == 0:
        print("chunk", k, "/", len(chunks), flush=True)
  H = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
  np.savez(out / "hf.npz", **H)
  print("hf decisions", len(H["label"]), "hog", int(H["hog"].sum()), "bytes", sum(v.nbytes for v in H.values()), flush=True)
  print("PREPDONE", flush=True)


if __name__ == "__main__":
  main()
