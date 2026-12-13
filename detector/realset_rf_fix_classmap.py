"""Write a corrected copy of roboflow_inkgames_v27_classmap.json (the original is not touched).

Corrections, decided from crops viewed on 2026-11-17 (realset_rf_inspect.py sheets):
  OMiniGolem / EMiniGolem : elixir-golem-mid -> golemite      (the crops are the two rock golemites left by a dead
                                                                Golem; the real elixir-golem-mid is OElixMini)
  EEBomber                : bomber -> bomber-evolution         (purple spiked bomb = evolved bomber; parse() missed the
                                                                'EE' prefix because 'EBomber' is also a BASE key)
  OGiantMinion / EGiantMinion : mega-minion -> None            (a fat blue winged creature; does not look like the
                                                                mega minion in OMegam crops; unknown card -> unmapped)
Usage: python -I realset_rf_fix_classmap.py [IN.json] [OUT.json]
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIX = {
  "OMiniGolem": dict(base="golemite", katacr="golemite", review=True, new_card=False,
                     correction="elixir-golem-mid -> golemite: crops show Golem's golemites"),
  "EMiniGolem": dict(base="golemite", katacr="golemite", review=True, new_card=False,
                     correction="elixir-golem-mid -> golemite: same Roboflow name as OMiniGolem (only 3 objects)"),
  "EEBomber": dict(variant="evolution", base="bomber", katacr="bomber-evolution", review=True, new_card=False,
                   correction="bomber -> bomber-evolution: crops show the evolved bomber's purple spiked bomb"),
  "OGiantMinion": dict(base=None, katacr=None, review=True, new_card=True,
                       correction="mega-minion -> None: not a mega minion; unknown card, treated as unmapped"),
  "EGiantMinion": dict(base=None, katacr=None, review=True, new_card=True,
                       correction="mega-minion -> None: not a mega minion; unknown card, treated as unmapped"),
}


def main():
  src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "roboflow_inkgames_v27_classmap.json"
  dst = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "realset_rf_classmap_corrected.json"
  rows = json.load(open(src))
  done = set()
  for r in rows:
    if r["roboflow"] in FIX:
      old = {k: r.get(k) for k in FIX[r["roboflow"]] if k != "correction"}
      r.update(FIX[r["roboflow"]]); r["was"] = old; done.add(r["roboflow"])
  assert done == set(FIX), set(FIX) - done
  json.dump(rows, open(dst, "w"), indent=1)
  print("wrote", dst, "changed", sorted(done))


if __name__ == "__main__":
  main()
