"""ab_ warm start + check (2026-12-07).

  python ab_init.py --init bsd_r3|newest --out PATH.pt [--check RUN_DIR[,RUN_DIR2]] [--check_only] [--device cpu]

Builds an ABPolicy from a board-state checkpoint (new a_/i_/ux_ modules random, every injection map zero, ability-token
embedding row 0 = 0), saves it (keys state, vocab, args, bs, ab), then on logged decisions with REAL boards and REAL
ab_ features (RUN_DIR/bs_decisions.npz and ab_looks.npz from ab_run.py) compares card logits and all 4 x 576 placement
log-probs of the BS checkpoint vs the AB model (in memory and reloaded):
  bs_inputs      only the keys the BS model reads (no info, no h_abl)
  with_info      + info features, extra unit features, ability features (ability option never used: it is a separate
                 head and is masked off), rows without ability tokens
  with_abl_tok   rows whose history holds ability tokens: a warm-started model (a_tok = 0) treats them as padding, so
                 the reference is the BS model with those slots padded too (ab_policy does not even insert them while
                 a_tok = 0; ab_pretrain switches a_tok on)
Writes out/ab/<out stem>_warmstart_check.json.  "newest" = the newest event_policy/out/{bsd_r*,bs_r*,bs_p*}.pt by mtime.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import policy_batch as PB       # noqa: E402,F401
import harness                  # noqa: E402
import bs_model as BM           # noqa: E402
import ab_model as AM           # noqa: E402
from bs_policy import SAVE_KEYS  # noqa: E402

SKIP = ("seed", "t", "p_play", "tau", "logp_card", "logp_cell", "seat", "t_look", "fired", "p0", "p1", "dt_look")


def newest_bs():
  c = sorted(list(harness.WEIGHTS.glob("bsd_r*.pt")) + list(harness.WEIGHTS.glob("bs_r*.pt")) +
             list(harness.WEIGHTS.glob("bs_p*.pt")), key=lambda q: q.stat().st_mtime)
  return c[-1]


def to_b(D, idx, dev):
  b = {}
  for k in D:
    if k in SKIP:
      continue
    x = torch.as_tensor(np.asarray(D[k][idx]))
    if k in ("hog", "a_avail"):
      b[k] = x.bool()
    elif x.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
      b[k] = x.long()
    else:
      b[k] = x.float()
    b[k] = b[k].to(dev)
  return b


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--init", default="newest")
  p.add_argument("--out", required=True)
  p.add_argument("--check", default="")
  p.add_argument("--check_only", action="store_true")
  p.add_argument("--device", default="cpu")
  p.add_argument("--max_rows", type=int, default=4096)
  a = p.parse_args()
  dev = torch.device(a.device)
  src = newest_bs() if a.init == "newest" else (Path(a.init) if a.init.endswith(".pt") else harness.WEIGHTS / (a.init + ".pt"))
  dst = Path(a.out)
  ck = torch.load(src, map_location="cpu", weights_only=False)
  assert "bs" in ck and "ab" not in ck, "init must be a board-state checkpoint"
  m = None
  if not a.check_only:
    if dst.exists():
      sys.exit("refusing to overwrite " + str(dst))
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    m = AM.build(ck, dev).eval()
    AM.save(m, ck, dst, {"name": dst.stem, "ab_init": str(src)})
    print("saved", dst, "from", src, flush=True)
  res = {"init": str(src), "out": str(dst)}
  if a.check:
    base = BM.build(ck, None, dev).eval()
    m2 = AM.build(torch.load(dst, map_location="cpu", weights_only=False), dev).eval()
    parts = []
    for d in a.check.split(","):
      for f in ("bs_decisions.npz", "ab_looks.npz"):
        if (Path(d) / f).is_file():
          parts.append(dict(np.load(Path(d) / f)))
    keys = set.intersection(*[set(q) for q in parts])
    D = {k: np.concatenate([q[k] for q in parts]) for k in keys}
    tok = D["h_abl"].any(1)
    bs_keys = set(SAVE_KEYS) | set(BM.BOARD_KEYS)
    res.update({"rows": int(len(tok)), "rows_with_abl_tokens": int(tok.sum()),
                "units_per_row": float((D["u_row"] > 0).sum(1).mean()), "info_rows": int(D["has_info"].sum())})
    with torch.no_grad():
      for tag, sel, kk in (("bs_inputs", ~tok, bs_keys), ("with_info", ~tok, None), ("with_abl_tok", tok, None)):
        idx = np.flatnonzero(sel)[:a.max_rows]
        if not len(idx):
          res[tag] = "no rows"
          continue
        b = to_b(D, idx, dev)
        b["h_var"] = torch.zeros_like(b["h_var"])
        b["hand_var"] = torch.zeros_like(b["hand_var"])
        bb = {k: v for k, v in b.items() if k in kk} if kk is not None else b
        b0 = {k: v for k, v in b.items() if k in bs_keys}
        if tag == "with_abl_tok":            # a_tok = 0: ability tokens are padding; give the BS model the same padding
          b0["h_card"] = torch.where(b["h_abl"] > 0, torch.zeros_like(b0["h_card"]), b0["h_card"])
        l0, p0 = base.all_placements(b0)
        for name, mm in ((("inmem", m),) if m is not None else ()) + (("reloaded", m2),):
          l1, p1, al = mm.all_with_ability(bb)
          r = {"n": int(len(idx)), "card_logit_maxdiff": float((l1 - l0).abs().max()),
               "place_logp_maxdiff": float((p1 - p0).abs().max())}
          if al is not None:
            pa = torch.sigmoid(al)[b["a_avail"]] if "a_avail" in b else torch.sigmoid(al)
            r["p_abl_mean_open_slots"] = float(pa.mean()) if pa.numel() else None
          res[tag + "/" + name] = r
  print(json.dumps(res), flush=True)
  outj = HERE / "out" / "ab" / (dst.stem + "_warmstart_check.json")
  outj.parent.mkdir(parents=True, exist_ok=True)
  outj.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
  main()
