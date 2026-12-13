"""run_cfg.py with seat 0's card/placement model read from another checkpoint (agent E, 2026-12-06).

  python ck_run_cfg.py --card fl_b16 <any run_cfg.py arguments>        (or CK_CARD=fl_b16 python ck_run_cfg.py ...)

--card: a name in event_policy/out (".pt" optional) or a path.  Only seat 0 (our Hog 2.6 bot) uses it.  The timing head
(t_pre_bin_kin_init.pt), the opponent model seats of pool runs (pre_v3, via harness.load_arm_policy) and every other
setting are unchanged.  No harness file is modified: harness.load_arm_policy is replaced in this process only.
Writes ck_card.json (path, sha256) into the run directory.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import harness   # noqa: E402
import run_cfg   # noqa: E402

TIMING = harness.WEIGHTS / "t_pre_bin_kin_init.pt"
_default_loader = harness.load_arm_policy


def resolve(card):
  p = Path(card)
  if p.suffix != ".pt":
    p = p.with_suffix(".pt")
  if len(p.parts) == 1:
    p = harness.WEIGHTS / p
  return p.resolve()


class SeatSplitPolicy:
  """decide_batch for seat-0 requests by ours, all other requests by the default policy (loaded on first use)."""

  def __init__(self, ours, device):
    self.ours, self.other, self.device = ours, None, device
    self.dev = ours.dev

  @property
  def forward_calls(self):
    return self.ours.forward_calls + (self.other.forward_calls if self.other else 0)

  @property
  def rows(self):
    return self.ours.rows + (self.other.rows if self.other else 0)

  def decide_batch(self, reqs):
    out = [None] * len(reqs)
    mine = [i for i, r in enumerate(reqs) if r.get("seat", 0) == 0]
    rest = [i for i, r in enumerate(reqs) if r.get("seat", 0) != 0]
    if rest and self.other is None:
      self.other = _default_loader(self.device)
    for pol, idx in ((self.ours, mine), (self.other, rest)):
      if idx:
        for i, d in zip(idx, pol.decide_batch([reqs[i] for i in idx])):
          out[i] = d
    return out


def main():
  argv = sys.argv[1:]
  card = os.environ.get("CK_CARD", "")
  if "--card" in argv:
    i = argv.index("--card")
    card = argv[i + 1]
    del argv[i:i + 2]
  if not card:
    sys.exit("ck_run_cfg: give --card NAME or CK_CARD")
  path = resolve(card)
  sha = hashlib.sha256(path.read_bytes()).hexdigest()
  print("ck card", path, sha[:16], "timing", TIMING.name, flush=True)

  def load_ck(device):
    from policy_batch import BatchPolicy
    return SeatSplitPolicy(BatchPolicy(path, TIMING, device=device), device)

  harness.load_arm_policy = load_ck
  p = argparse.ArgumentParser(add_help=False)
  p.add_argument("--name"); p.add_argument("--opp"); p.add_argument("--split", default="tune")
  p.add_argument("--outdir", default=str(HERE / "out" / "p3"))
  k, _ = p.parse_known_args(argv)
  sys.argv = [str(HERE / "run_cfg.py")] + argv
  run_cfg.main()
  out = Path(k.outdir) / (k.name + "__" + k.opp + ("_heldout" if k.split == "heldout" else ""))
  if out.is_dir():
    (out / "ck_card.json").write_text(json.dumps({"card": str(path), "sha256": sha, "timing": str(TIMING)}))


if __name__ == "__main__":
  main()
