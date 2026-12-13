"""ab_ rate calibration (2026-12-07): pick the ability-logit offset whose simulated fires per hero deployment is closest
(in log ratio) to the human rate stored by ab_pretrain (ckpt args human_act_per_deploy), and save a copy of the
checkpoint with that offset (buffer a_bias).

  python ab_calib.py --ck AB.pt --runs DIR1,DIR2,... --biases -1,0,1 --out AB_CAL.pt

Runs: ab_run.py --opp vs --card AB --card1 AB --abl on --abl1 off --abl_bias b (learner seat 0), deck H; one per bias,
in the same order.  Writes out/ab/<out stem>_calib.json.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ab_report import hero_cards   # noqa: E402


def rate(d):
  used = json.loads((Path(d) / "bsd_decks_used.json").read_text())
  fires = dep = n = 0
  for line in open(Path(d) / "games.jsonl"):
    g = json.loads(line)
    if g.get("fault"):
      continue
    hc = hero_cards(int(used[str(g["seed"])][0]))
    dep += sum(1 for q in g["plays"] if q[1] in hc)
    fires += len(g.get("abl", [[]])[0])
    n += 1
  return {"games": n, "fires_per_game": fires / max(n, 1), "deploys_per_game": dep / max(n, 1),
          "fires_per_deploy": fires / max(dep, 1)}


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--ck", required=True)
  p.add_argument("--runs", required=True)
  p.add_argument("--biases", required=True)
  p.add_argument("--out", required=True)
  a = p.parse_args()
  ck = torch.load(a.ck, map_location="cpu", weights_only=False)
  target = float(ck["args"].get("human_act_per_deploy", 0.5))
  bs = [float(x) for x in a.biases.split(",")]
  res = []
  for b, d in zip(bs, a.runs.split(",")):
    r = rate(d)
    r["bias"] = b
    r["dist"] = abs(math.log(max(r["fires_per_deploy"], 1e-3) / max(target, 1e-3)))
    res.append(r)
  best = min(res, key=lambda r: r["dist"])
  ck["state"]["a_bias"] = torch.tensor(float(best["bias"]))
  ck["args"] = dict(ck["args"], name=Path(a.out).stem, ab_calib_bias=best["bias"], ab_calib_target=target)
  if Path(a.out).exists():
    sys.exit("refusing to overwrite " + a.out)
  torch.save(ck, a.out)
  rep = {"target_human_act_per_deploy": target, "runs": res, "chosen_bias": best["bias"], "out": a.out}
  (HERE / "out" / "ab" / (Path(a.out).stem + "_calib.json")).write_text(json.dumps(rep, indent=1))
  print("CALIB", json.dumps(rep), flush=True)


if __name__ == "__main__":
  main()
