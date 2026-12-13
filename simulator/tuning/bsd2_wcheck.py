"""bsd2 identity check: bsd_train.py's weights (captured from its frame just before it loads the human cache, so it never
trains or saves) vs bsd2_train.py --weights_only with --zero_lost 0 and 1 on the same runs.

  python bsd2_wcheck.py --runs DIR1,... --init bsd_r1 --off OFF.npz --on ON.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


class Stop(Exception):
  pass


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--runs", required=True)
  p.add_argument("--init", default="bsd_r1")
  p.add_argument("--off", required=True)
  p.add_argument("--on", required=True)
  a = p.parse_args()
  cap = {}
  orig = np.load

  def fake(path, *x, **k):
    if str(path).endswith("hf.npz"):
      f = sys._getframe(1)
      cap.update({n: f.f_locals[n] for n in ("w", "z", "beta", "ess", "tr_i", "S")})
      raise Stop
    return orig(path, *x, **k)

  import bsd_train
  sys.argv = ["bsd_train.py", "--runs", a.runs, "--init", a.init, "--out", "bsd2_wcheck_never_saved"]
  np.load = fake
  try:
    bsd_train.main()
  except Stop:
    pass
  finally:
    np.load = orig
  off, on = np.load(a.off), np.load(a.on)
  w_ref = cap["w"]
  same = (np.array_equal(off["w"], w_ref) and np.array_equal(off["z"], cap["z"]) and np.array_equal(off["seed"], cap["S"]["seed"])
          and float(off["beta"]) == cap["beta"] and float(off["ess"]) == cap["ess"] and np.array_equal(off["tr_i"], cap["tr_i"]))
  print("rows", len(w_ref), "beta", cap["beta"], "ess", round(cap["ess"], 4))
  print("WCHECK_OFF_IDENTICAL", same, "max abs diff", float(np.abs(off["w"] - w_ref).max()))
  ch = on["w"] != w_ref
  print("WCHECK_ON rows changed", int(ch.sum()), "all changed rows are lost games of zeroed decks:",
        bool(np.all(on["winner"][ch] == 1) and np.all(on["w"][ch] == 0)), "decks with changed rows",
        sorted(set(int(x) for x in on["deck"][ch])), "w0 of ON run identical to bsd_train:", np.array_equal(on["w0"], w_ref))


if __name__ == "__main__":
  main()
