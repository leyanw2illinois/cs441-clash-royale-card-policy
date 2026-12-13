"""Evaluate a saved model (final.py) on battles that were never part of training, e.g. our own recorded games.
Usage: eval_external.py CKPT.pt REPLAYS.json OUT_NAME [--side team]"""
import argparse
import json
from collections import Counter

import numpy as np
import torch

import train as T
from data import Vocab, cost_of, decisions_of, load_battles, side_view, tensorize
from model import EventPolicy, W, H


def load_model(path, dev):
  ck = torch.load(path, map_location="cpu")
  vocab = Vocab(cards=ck["vocab"])
  a = ck["args"]
  cost = [0, 3] + [cost_of(c) for c in vocab.cards[2:]]
  model = EventPolicy(len(vocab), cost, d=a["d"], layers=a["layers"], heads=a.get("heads", 4), drop=a["drop"],
                      use_opp=not a.get("no_opp", False), use_pos=not a.get("no_pos", False),
                      use_hist=not a.get("no_hist", False), pos_mode=a.get("pos_mode", "joint"))
  model.load_state_dict(ck["state"])
  return model.to(dev).eval(), vocab


def predict(model, A, dev):
  out = {k: [] for k in ("p_card", "pos_tf_arg", "pos_tf_win", "pos_pred_win", "pos_tf_nll")}
  with torch.no_grad():
    for s in range(0, len(A["label"]), 1024):
      b = T.to_dev(A, np.arange(s, min(s + 1024, len(A["label"]))), dev)
      logits, lp_all = model.all_placements(b)
      p = logits.softmax(-1)
      ar = torch.arange(len(p), device=dev)
      lp_tf, lp_pr = lp_all[ar, b["label"]], lp_all[ar, p.argmax(1)]
      out["p_card"].append(p.cpu().numpy()); out["pos_tf_arg"].append(lp_tf.argmax(1).cpu().numpy())
      out["pos_tf_win"].append(T.window_decode(lp_tf).cpu().numpy())
      out["pos_pred_win"].append(T.window_decode(lp_pr).cpu().numpy())
      out["pos_tf_nll"].append(-lp_tf[ar, b["y"] * W + b["x"]].cpu().numpy())
  return {k: np.concatenate(v) for k, v in out.items()}


def main():
  p = argparse.ArgumentParser()
  p.add_argument("ckpt"); p.add_argument("replays"); p.add_argument("name")
  p.add_argument("--side", default="team")
  a = p.parse_args()
  dev = torch.device("cpu")
  model, vocab = load_model(a.ckpt, dev)
  D = []
  for b in load_battles(a.replays).values():
    v = side_view(b, a.side)
    if v is not None and v["is_hog26"]:
      D += decisions_of(v)
  A = tensorize(D, vocab)
  R = predict(model, A, dev)
  battle = np.array([d["battle"] for d in D])
  res, per = T.summarize(R, A, np.arange(len(D)), battle)
  pred = [d["hand"][k] for d, k in zip(D, R["p_card"].argmax(1))]
  res["expert_card_share"] = {c: round(n / len(D), 3) for c, n in Counter(d["card"] for d in D).most_common()}
  res["model_card_share"] = {c: round(n / len(D), 3) for c, n in Counter(pred).most_common()}
  res["prior_in_hand_top1"] = None
  (T.HERE / "out" / f"{a.name}.json").write_text(json.dumps(res, indent=1))
  np.savez_compressed(T.HERE / "out" / f"{a.name}.npz", battle=battle, **R, **{f"m_{k}": v for k, v in per.items()})
  print(json.dumps({k: (v if not isinstance(v, dict) or "mean" not in v else [v["mean"], v["lo"], v["hi"]]) for k, v in res.items()}))


if __name__ == "__main__":
  main()
