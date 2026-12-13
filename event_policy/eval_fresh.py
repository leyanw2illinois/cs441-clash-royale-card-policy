"""Final test on battles collected AFTER the models were frozen (data/fresh/*.json).

  prep                      : caches for the fresh battles (cache_fresh/own.npz, own_t.npz); refuses battles that are in
                              the training data (own scrape or public corpus) or older than the cut-off
  fit-old-card              : the old pipeline's card model (small, own data only) trained on ALL own decisions
  run --card C --timing T --tau X --name N [--own-vars]
                            : card / placement accuracy at the decisions, timing metrics on the 0.5 s grid, and the
                              combined "right card, right place, right moment" metrics       -> out/fresh_N_{card,time,joint}.*
Everything is evaluated exactly once per frozen pipeline; compare with compare.py / compare_t.py / joint_eval.py cmp.
"""
import argparse
import gzip
import json
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

import joint_eval as J
import train as T
import train_big as TB
import train_t as TT
from data import Vocab, build_decisions, fold_of, load_battles, shrink, tensorize
from eval_external import load_model
from tdata import grid_samples, tensorize_t
from data import side_view

HERE = Path(__file__).resolve().parent
CUTOFF = 1794188525          # newest battle of the training-time scrape (2026-11-09 01:42 UTC)


def prep(a):
  own = load_battles()                                             # data/raw: the training-time scrape
  fresh = load_battles(str(HERE / "data" / "fresh" / "*.json"))
  hf_tags = set()
  hf = Path(a.hf)
  if hf.exists():
    with gzip.open(hf, "rt") as f:
      for line in f:
        hf_tags.add(json.loads(line)["battle_tag"])
  keep, drop = {}, {"in_own": 0, "in_corpus": 0, "old": 0}
  for tag, b in fresh.items():
    if tag in own:
      drop["in_own"] += 1
    elif tag in hf_tags:
      drop["in_corpus"] += 1
    elif b.get("battle_time_unix", 0) <= CUTOFF:
      drop["old"] += 1
    else:
      keep[tag] = b
  cache = HERE / "cache_fresh"; cache.mkdir(exist_ok=True)
  cards = json.loads((HERE / "cache" / "vocab.json").read_text())
  (cache / "vocab.json").write_text(json.dumps(cards))
  vocab = Vocab(cards=cards)
  D = build_decisions(keep)
  A = shrink(tensorize(D, vocab))
  np.savez(cache / "own.npz", **A, battle=np.array([d["battle"] for d in D]), player=np.array([d["player"] for d in D]))
  G = []
  for b in keep.values():
    for side in ("team", "opponent"):
      v = side_view(b, side)
      if v is not None:
        G += grid_samples(v, 0.5)
  At = tensorize_t(G, vocab)
  np.savez(cache / "own_t.npz", **At, battle=np.array([d["battle"] for d in G]), player=np.array([d["player"] for d in G]),
           fold_battle=fold_of(G, 5, "battle"))
  hog = A["hog"]
  ts = sorted(b["battle_time_unix"] for b in keep.values())
  info = {"fresh_files_battles": len(fresh), "dropped": drop, "kept_battles": len(keep),
          "hog_battles": int(len({d["battle"] for d in D if d["is_hog26"]})), "hog_decisions": int(hog.sum()),
          "hog_players": int(len({d["player"] for d in D if d["is_hog26"]})), "hog_grid_steps": int(At["hog"].sum()),
          "time_from": time.strftime("%Y-%m-%d %H:%M", time.gmtime(ts[0])), "time_to": time.strftime("%Y-%m-%d %H:%M", time.gmtime(ts[-1])),
          "unknown_card_share": round(float((A["h_card"][hog] == 1).sum() / max((A["h_card"][hog] > 0).sum(), 1)), 4)}
  (cache / "info.json").write_text(json.dumps(info, indent=1))
  print("PREP", json.dumps(info), flush=True)


def fit_old_card(a, dev):
  cache = HERE / "cache"
  cards = json.loads((cache / "vocab.json").read_text())
  O = np.load(cache / "own.npz", allow_pickle=False)
  A = {k: (O[k].astype(np.float32) if O[k].dtype.kind == "f" else O[k] if O[k].dtype == bool else O[k].astype(np.int64))
       for k in J.CARD_KEYS}
  args = Namespace(d=128, layers=3, drop=0.15, epochs=30, batch=256, lr=1e-3, wd=0.05, ls=0.05, sigma=0.7, pos_weight=1.0,
                   pos_mode="joint", no_opp=False, no_pos=False, no_hist=False, no_mirror=False, tta=False,
                   other_weight=0.5, verbose=False)
  n = len(A["label"])
  _, model = T.run_fold(A, np.arange(n), np.arange(64), Vocab(cards=cards), args, dev, seed=0)
  torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()}, "vocab": cards, "args": {**vars(args), "heads": 4}},
             HERE / "out" / "old_card_all.pt")
  print("FITDONE old_card_all", n, flush=True)


def run(a, dev):
  cache = HERE / "cache_fresh"
  zero_var = not a.own_vars
  t0 = time.time()
  # ---- 1. card / placement at the decisions
  own, own_x = TB.load_npz(cache / "own.npz", dev)
  own_np = {k: (v.cpu().numpy().astype(np.int64) if k in TB.INT else v.cpu().numpy()) for k, v in own.items()}
  hog_idx = np.where(own_np["hog"])[0]
  model, _ = load_model(a.card, dev)
  R = TB.evaluate(model, own, hog_idx, dev, zero_var=zero_var)
  TB.save_result(f"fresh_{a.name}_card", R, own_np, hog_idx, own_x["battle"], a)
  # ---- 2. timing on the grid
  ownt, ownt_x = TT.load_npz(cache / "own_t.npz", dev)
  rows = np.where(ownt["hog"].cpu().numpy())[0]
  ck = torch.load(a.timing, map_location="cpu")
  tm = TT.TimingNet(ck["vocab"], Namespace(**ck["args"])).to(dev)
  tm.load_state_dict(ck["state"])
  P = TT.predict(tm, ownt, rows, dev, zero_var=zero_var)
  TT.save(f"fresh_{a.name}_time", rows, P, ownt, ownt_x, a, t0)
  # ---- 3. the whole policy
  C = J.card_predict(model, ownt, rows, dev, zero_var=zero_var)
  np.savez_compressed(HERE / "out" / f"fresh_{a.name}_g.npz", idx=rows, **C)
  ja = Namespace(card=f"fresh_{a.name}_g", timing=f"fresh_{a.name}_time", cache=str(cache), tau=a.tau, boot=a.boot, name=f"fresh_{a.name}_joint")
  J.run_eval(ja)


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("mode", choices=["prep", "fit-old-card", "run"])
  p.add_argument("--hf", default=str(HERE.parent / "data" / "hf_cochon" / "battles.jsonl.gz"))
  p.add_argument("--card", default="")
  p.add_argument("--timing", default="")
  p.add_argument("--tau", type=float, default=None)
  p.add_argument("--name", default="")
  p.add_argument("--own-vars", action="store_true", help="model was trained with evolution / hero flags (own-data models)")
  p.add_argument("--boot", type=int, default=1000)
  a = p.parse_args()
  dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  if a.mode == "prep":
    prep(a)
  elif a.mode == "fit-old-card":
    fit_old_card(a, dev)
  else:
    assert a.tau is not None, "the threshold must be frozen before the final test"
    run(a, dev)
