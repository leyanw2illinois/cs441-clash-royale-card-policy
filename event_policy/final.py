"""Train one model on ALL scraped battles (no held-out fold) and save it for deployment / external test sets.
Usage: final.py --name NAME [same model flags as train.py]"""
import sys
import numpy as np
import torch

import train as T
from data import Vocab, build_decisions, load_battles, tensorize


def main():
  argv = sys.argv[1:]
  sys.argv = [sys.argv[0]] + argv
  import argparse
  # reuse train.py's parser by calling its main() pieces
  p = argparse.ArgumentParser()
  p.add_argument("--name", required=True)
  p.add_argument("--epochs", type=int, default=30)
  p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--opp-noise", action="store_true")
  a = p.parse_args()
  args = argparse.Namespace(name=a.name, epochs=a.epochs, batch=256, lr=1e-3, wd=0.05, d=128, layers=3, drop=0.15,
                            ls=0.05, sigma=0.7, pos_weight=1.0, pos_mode="joint", no_opp=False, no_pos=False,
                            no_hist=False, no_mirror=False, tta=False, other_weight=0.5, verbose=True)
  B = load_battles()
  D = build_decisions(B)
  vocab = Vocab(D)
  if a.opp_noise:                       # add a copy of every game whose opponent stream looks like detector output
    from data import build_noisy_decisions
    D = D + build_noisy_decisions(B, seed=a.seed)
  A = tensorize(D, vocab)
  tr = np.arange(len(D))
  te = np.where(A["hog"])[0][:256]
  _, model = T.run_fold(A, tr, te, vocab, args, torch.device(a.device), a.seed)
  out = T.HERE / "out" / f"{a.name}.pt"
  torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()}, "vocab": vocab.cards,
              "args": vars(args), "n_train": len(tr)}, out)
  print("saved", out)


if __name__ == "__main__":
  main()
