"""How much does each pipeline lose when the opponent's plays come from the (simulated) detector, or are missing?

For one card checkpoint + one timing checkpoint, on our own Hog 2.6 data (zero-shot for public-corpus models):
  clean : true opponent plays            (cache/own.npz,   own_t.npz)
  det   : simulated detector output      (cache/own_n.npz, own_t_n.npz; noisy.py)
  none  : no opponent plays at all       (cache/own_0.npz, own_t_0.npz)
Writes out/noise_NAME_{clean,det,none}_{card,time}.{json,npz} (same layout as the main results, so compare.py /
compare_t.py give paired tests).  Usage: eval_noise.py --card C --timing T --name NAME [--own-vars]
"""
import argparse
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

import train_big as TB
import train_t as TT
from eval_external import load_model

HERE = Path(__file__).resolve().parent
COND = {"clean": "", "det": "_n", "none": "_0"}


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--card", required=True)
  p.add_argument("--timing", required=True)
  p.add_argument("--name", required=True)
  p.add_argument("--own-vars", action="store_true")
  a = p.parse_args()
  dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  cache = HERE / "cache"
  t0 = time.time()
  model, _ = load_model(a.card, dev)
  ck = torch.load(a.timing, map_location="cpu")
  tm = TT.TimingNet(ck["vocab"], Namespace(**ck["args"])).to(dev)
  tm.load_state_dict(ck["state"])
  ref, ref_x = TB.load_npz(cache / "own.npz", dev)
  reft, reft_x = TT.load_npz(cache / "own_t.npz", dev)
  for cond, suffix in COND.items():
    own, _ = TB.load_npz(cache / f"own{suffix}.npz", dev)
    assert bool((own["label"] == ref["label"]).all()), "decision cache not aligned"
    own_np = {k: (v.cpu().numpy().astype(np.int64) if k in TB.INT else v.cpu().numpy()) for k, v in own.items()}
    hog_idx = np.where(own_np["hog"])[0]
    R = TB.evaluate(model, own, hog_idx, dev, zero_var=not a.own_vars)
    TB.save_result(f"noise_{a.name}_{cond}_card", R, own_np, hog_idx, ref_x["battle"], a)
    ownt, _ = TT.load_npz(cache / f"own_t{suffix}.npz", dev)
    assert bool((ownt["tbin"] == reft["tbin"]).all()), "grid cache not aligned"
    rows = np.where(ownt["hog"].cpu().numpy())[0]
    P = TT.predict(tm, ownt, rows, dev, zero_var=not a.own_vars)
    ownt["dt_opp"] = reft["dt_opp"]                       # response-window split by the TRUE time since the last opponent play
    TT.save(f"noise_{a.name}_{cond}_time", rows, P, ownt, reft_x, a, t0)


if __name__ == "__main__":
  main()
