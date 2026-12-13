"""Warm start + check (agent E, 2026-12-07): python bs_init.py --base si_r20 --out bs_r0 --check RUN_DIR [--device cuda]
Builds a BSPolicy from the plain checkpoint (new board modules random, injection maps zero), saves event_policy/out/OUT.pt
(keys state, vocab, args, bs), then on up to 2048 logged decisions with REAL boards (RUN_DIR/bs_decisions.npz) compares
card logits and all placement log-probs of base vs BS with (a) the real board and (b) the board zeroed: max |diff|."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import policy_batch as PB       # noqa: E402,F401  (vendored event_policy on sys.path)
import harness                  # noqa: E402
import bs_model as BM           # noqa: E402
from eval_external import load_model   # noqa: E402


def n_rows():
  from crforge_env import LadderConfig, VectorBattle
  v = VectorBattle(1, 1, install=str(harness.INSTALL), tables=str(harness.TABLES),
                   config=LadderConfig(decision_ticks=harness.DECISION_TICKS, max_ticks=100))
  return len(list(v.vocabulary))


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--base", default="si_r20")
  p.add_argument("--out", default="bs_r0")
  p.add_argument("--check", required=True)
  p.add_argument("--device", default="cuda")
  p.add_argument("--check_only", action="store_true")
  a = p.parse_args()
  dev = torch.device(a.device)
  src = harness.WEIGHTS / (a.base + ".pt")
  dst = harness.WEIGHTS / (a.out + ".pt")
  if dst.exists() and not a.check_only:
    sys.exit("refusing to overwrite " + str(dst))
  ck = torch.load(src, map_location="cpu", weights_only=False)
  if a.check_only:
    nr = torch.load(dst, map_location="cpu", weights_only=False)["bs"]["n_rows"]
    m = None
  else:
    nr = n_rows()
    torch.manual_seed(0)
    m = BM.build(ck, nr, dev).eval()
    args = dict(ck["args"]); args["name"] = a.out; args["bs_base"] = a.base
    torch.save({"state": m.state_dict(), "vocab": ck["vocab"], "args": args, "bs": m.bs_cfg}, dst)
  base, _ = load_model(str(src), dev)
  m2 = BM.build(torch.load(dst, map_location="cpu", weights_only=False), None, dev).eval()
  D = np.load(Path(a.check) / "bs_decisions.npz")
  n = min(4096, len(D["seed"]))
  keys = list(BM.BOARD_KEYS) + list(PB.tensorize.__globals__.get("_unused", ())) if False else None
  b = {}
  for k in D.files:
    if k in ("seed", "t", "p_play", "tau", "logp_card", "logp_cell"):
      continue
    x = torch.as_tensor(np.asarray(D[k][:n]))
    b[k] = (x.long() if x.dtype in (torch.int16, torch.int8, torch.int32, torch.int64) and k not in ("hog",) else x.float()) if k != "hog" else x
    b[k] = b[k].to(dev)
  b["u_row"], b["u_kind"], b["u_side"] = b["u_row"].long(), b["u_kind"].long(), b["u_side"].long()
  res = {"rows": n, "n_rows_vocab": nr, "units_per_row": float((b["u_row"] > 0).sum(1).float().mean())}
  with torch.no_grad():
    l0, p0 = base.all_placements(b)
    for tag, bb in (("real_board", b),
                    ("zero_board", {**b, **{k: torch.zeros_like(b[k]) for k in BM.BOARD_KEYS}}),
                    ("no_board_keys", {k: v for k, v in b.items() if k not in BM.BOARD_KEYS})):
      for name, mm in ((("bs_r0_inmem", m),) if m is not None else ()) + (("bs_r0_reloaded", m2),):
        l1, p1 = mm.all_placements(bb)
        res[tag + "/" + name] = {"card_logit_maxdiff": float((l1 - l0).abs().max()), "place_logp_maxdiff": float((p1 - p0).abs().max())}
  print(json.dumps(res))
  (HERE / "out" / "bs" / (a.out + "_warmstart_check.json")).write_text(json.dumps(res))


if __name__ == "__main__":
  main()
