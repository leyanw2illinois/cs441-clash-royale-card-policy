"""Perception vs policy: how much does the policy lose when the opponent's plays come from our vision
pipeline instead of ground truth?

Data: our own 8 recorded games (video -> KataCR perception -> unit detections per frame) that are also
labelled with RoyaleAPI ground truth (both sides' plays).  Own plays / hand are always the true ones (the
bot knows what it played); only the OPPONENT event stream changes:

  oracle   : RoyaleAPI truth
  detected : OppPlayDetectorV2 on the perceived units (card + first-seen time + position of the units)
  none     : no opponent events at all

Usage: eval_perception_gap.py CKPT.pt [--noopp-ckpt CKPT2.pt]
"""
import argparse
import glob
import io
import json
import lzma
import sys
from pathlib import Path

import numpy as np
import torch

import train as T
from data import HOG26, decisions_of, load_battles, side_view, tensorize, W, H
from eval_external import load_model, predict

HERE = Path(__file__).resolve().parent
IOS = HERE.parent / "katacr_phone_io" / "ios"
FPS = 5.0


def detected_opp_events(ep_file, names, of):
  d = np.load(io.BytesIO(lzma.open(ep_file).read()), allow_pickle=True).item()
  det = of.make_detector(names, version=2)
  frames = []
  for i, s in enumerate(d["state"]):
    cls, bel, xy = [], [], []
    for u in s["unit_infos"] or ():
      p = u.get("xy")
      if p is None or len(p) != 2:
        continue
      cls.append(u["cls"] if u["cls"] is not None else -1); bel.append(1 if u["bel"] == 1 else 0); xy.append(p)
    frames.append((i / FPS, np.array(cls, np.int64), np.array(bel, np.int64), np.array(xy, np.float32).reshape(-1, 2)))
  raw = []
  for fr in frames:
    raw += det.update(*fr)
  # episode clock -> match clock from the bound truth plays
  off = [p["t_sec"] - st / FPS for st, ps in d["opponent_plays_by_step"].items() for p in ps if p.get("t_sec") is not None]
  off += [0.0] if not off else []
  offset = float(np.median(off))
  out = []
  for _, t0, card in raw:
    k = min(int(round(t0 * FPS)), len(frames) - 1)
    pos = None
    for kk in range(k, min(k + 6, len(frames))):           # first frame where a unit of that card is visible
      _, cls, bel, xy = frames[kk]
      sel = [j for j in range(len(cls)) if bel[j] == 1 and 0 <= cls[j] < len(names)
             and (of.card_of(names[cls[j]]) == card or names[cls[j]] == card
                  or (card in ("goblin-barrel", "goblin-gang") and "goblin" in names[cls[j]]))]
      if sel:
        pos = xy[sel].mean(0)
        break
    if pos is None:
      pos = np.array([8.5, 8.0])
    out.append((t0 + offset, 1, card, 0, int(np.clip(pos[0], 0, W - 1)), int(np.clip(pos[1], 0, H - 1))))
  return d["meta"]["battle_tag"], out


def main():
  p = argparse.ArgumentParser()
  p.add_argument("ckpt")
  p.add_argument("--noopp-ckpt")
  p.add_argument("--replays", default=str(HERE.parent / "royaleapi_replays_UR9QUY0YQ_20261107.json"))
  p.add_argument("--episodes", default=str(IOS / "test_out/dataset_20261107/episodes/*.npy.xz"))
  p.add_argument("--katacr", default="/Users/leyanwang/tools/KataCR")
  a = p.parse_args()
  sys.path.insert(0, str(IOS / "server_training")); sys.path.insert(0, a.katacr)
  import opp_features as of
  from katacr.constants.label_list import unit_list
  det = dict(detected_opp_events(f, list(unit_list), of) for f in sorted(glob.glob(a.episodes)))
  views = {}
  for b in load_battles(a.replays).values():
    v = side_view(b, "team")
    if v is not None and v["is_hog26"] and b["battle_tag"] in det:
      views[b["battle_tag"]] = v
  variants = {"oracle": [], "detected": [], "none": []}
  stats = {"truth_opp": 0, "detected_opp": 0}
  for tag, v in views.items():
    own = [e for e in v["events"] if e[1] == 0]
    stats["truth_opp"] += sum(1 for e in v["events"] if e[1] == 1); stats["detected_opp"] += len(det[tag])
    variants["oracle"] += decisions_of(v)
    variants["detected"] += decisions_of({**v, "events": sorted(own + det[tag], key=lambda e: e[0])})
    variants["none"] += decisions_of({**v, "events": own})
  dev = torch.device("cpu")
  model, vocab = load_model(a.ckpt, dev)
  rep = {"games": len(views), **stats}
  per = {}
  for name, D in variants.items():
    A = tensorize(D, vocab)
    R = predict(model, A, dev)
    battle = np.array([d["battle"] for d in D])
    res, m = T.summarize(R, A, np.arange(len(D)), battle)
    rep[name] = res; per[name] = (m, battle)
  if a.noopp_ckpt:
    model2, vocab2 = load_model(a.noopp_ckpt, dev)
    D = variants["none"]
    A = tensorize(D, vocab2)
    res, m = T.summarize(predict(model2, A, dev), A, np.arange(len(D)), np.array([d["battle"] for d in D]))
    rep["none_trained_without_opp"] = res; per["none_trained_without_opp"] = (m, np.array([d["battle"] for d in D]))
  # paired differences vs oracle (same decisions in the same order), battle-level bootstrap
  rng = np.random.default_rng(0)
  m0, battle = per["oracle"]
  ug, inv = np.unique(battle, return_inverse=True)
  boot = rng.integers(0, len(ug), (4000, len(ug)))
  cnt = np.bincount(inv, minlength=len(ug)).astype(float)
  rep["paired_vs_oracle"] = {}
  for name in per:
    if name == "oracle" or len(per[name][0]["card_top1"]) != len(m0["card_top1"]):
      continue
    rep["paired_vs_oracle"][name] = {}
    for k in ("card_top1", "pos_within1_given_card", "card_and_within1"):
      diff = per[name][0][k] - m0[k]
      s = np.bincount(inv, diff, len(ug))
      bs = s[boot].sum(1) / cnt[boot].sum(1)
      rep["paired_vs_oracle"][name][k] = {"diff": round(float(diff.mean()), 4), "lo": round(float(np.percentile(bs, 2.5)), 4),
                                          "hi": round(float(np.percentile(bs, 97.5)), 4)}
  (HERE / "out" / "perception_gap.json").write_text(json.dumps(rep, indent=1))
  for k, v in rep.items():
    if isinstance(v, dict) and "card_top1" in v:
      print(k, {m: [v[m]["mean"], v[m]["lo"], v[m]["hi"]] for m in ("card_top1", "pos_within1_given_card", "card_and_within1")}, "n", v["n"])
  print(json.dumps(rep["paired_vs_oracle"]))
  print(stats)


if __name__ == "__main__":
  main()
