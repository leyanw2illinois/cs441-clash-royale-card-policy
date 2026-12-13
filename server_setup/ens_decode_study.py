"""Offline decoding / ensembling study on eval_heldout.py rows -- no model is run.

1. Probability ensembles of existing checkpoints: arithmetic mean of p_sel, p_y, p_x, p_delay
   ("a+b+c" as a NAME).
2. Card-conditioned placement decode.  The position heads are card-blind (y and x are independent
   marginals read from the arena token), so the joint p(y)p(x) is multiplied by the TRAINING
   placement histogram of the card the model picked (product of experts, exponent beta), optionally
   conditioned on "enemy unit on our half", then optionally the within-1 window (3x3 sum) argmax.
   The histograms use only the training split (both lanes, like lr_flip training).

Differences to the reference are given with an episode-clustered bootstrap SE (anchors of one episode
are correlated).
Usage: ens_decode_study.py --train-cache data/compact_n50 --ref ft2a_e2 --out logs/ens_study.json NAME [NAME ...]
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

LOG = Path.home() / "katacr-reproduction/logs"
NAMES = {0: "cannon", 1: "empty", 2: "fireball", 3: "hog-rider", 4: "ice-golem", 5: "ice-spirit",
         6: "ice-spirit-evolution", 7: "musketeer", 8: "skeletons", 9: "skeletons-evolution", 10: "the-log"}
base = lambda c: NAMES.get(int(c), str(c)).replace("-evolution", "")
is_fh = lambda name: "OYASSU" in name or "lan77" in name
NON_UNIT = ("tower", "bar", "text", "emote", "elixir", "clock", "selected", "skill")
KEYS = ("kind", "stride", "episode", "anchor", "expert_card", "expert_x", "expert_y", "expert_delay", "hand",
        "enemy_on_our_half")


def load_rows(name):
  """Held-out val rows of checkpoint NAME that carry the full head distributions (eval_ or evalpd_ run)."""
  for prefix in ("eval", "evalpd"):
    f = LOG / f"{prefix}_{name}.{name}.rows.json"
    if f.exists():
      rows = {(r["kind"], r["stride"], r["episode"], r["anchor"]): r for r in json.load(open(f)) if "p_sel" in r}
      if rows:
        return rows
  raise SystemExit(f"no rows with p_sel for {name}")


def combine(names, cache):
  tabs = [cache.setdefault(n, load_rows(n)) for n in names]
  keys = set(tabs[0]).intersection(*tabs[1:])
  out = {}
  for k in keys:
    rs = [t[k] for t in tabs]
    e = {f: rs[0][f] for f in KEYS}
    for f in ("p_sel", "p_y", "p_x", "p_delay"):
      e[f] = np.mean([np.asarray(r[f], np.float64) for r in rs], 0)
    out[k] = e
  return out


def priors(cache_dir, katacr):
  """Training placement histograms P(y, x | card) and P(y, x | card, enemy on our half)."""
  sys.path.insert(0, katacr)
  from katacr.constants.label_list import idx2unit
  H = defaultdict(lambda: np.zeros((32, 18)))
  for f in sorted(Path(cache_dir).glob("*.npz")):
    if not is_fh(f.name):
      continue
    e = np.load(f)
    for i in np.where(e["act_sel"] != 0)[0]:
      if not e["act_has_xy"][i]:
        continue
      card = base(e["cards"][i][e["act_sel"][i]])
      x, y = (int(v) for v in e["act_xy"][i])
      lo, hi = e["u_off"][i], e["u_off"][i + 1]
      enemy = any(b == 1 and c >= 0 and yy >= 15 and not any(k in idx2unit.get(int(c), "") for k in NON_UNIT)
                  for c, b, yy in zip(e["u_cls"][lo:hi], e["u_bel"][lo:hi], e["u_y"][lo:hi]))
      for key in (card, (card, bool(enemy))):
        H[key][y, x] += 1
        H[key][y, 17 - x] += 1
  out = {}
  for key, h in H.items():
    P, k = np.pad(h, 1), (1, 2, 1)
    blur = sum(k[dy] * k[dx] * P[dy:dy + 32, dx:dx + 18] for dy in range(3) for dx in range(3)) / 16
    out[("raw", key)] = (h + 0.5) / (h + 0.5).sum()
    out[("blur", key)] = (blur + 0.5) / (blur + 0.5).sum()
  return out


def decode(e, prior, kind, ctx, beta, window):
  slot = int(np.argmax(e["p_sel"])) + 1
  card = e["hand"][slot]
  J = np.outer(e["p_y"], e["p_x"])
  if beta > 0:
    key = (kind, (card, bool(e["enemy_on_our_half"])) if ctx else card)
    if key in prior:
      J = J * prior[key] ** beta
  if window:
    P = np.pad(J, 1)
    J = sum(P[dy:dy + 32, dx:dx + 18] for dy in range(3) for dx in range(3))
  y, x = np.unravel_index(int(J.argmax()), J.shape)
  return card, int(x), int(y), int(np.argmax(e["p_delay"]))


def flags(e, d):
  card, x, y, delay = d
  w1 = max(abs(x - e["expert_x"]), abs(y - e["expert_y"])) <= 1
  if e["kind"] == "play":
    return {"card": card == e["expert_card"], "w1": w1, "cw1": card == e["expert_card"] and w1, "false_wait": delay > 8}
  return {"pre8": delay <= 8}


def summarize(table, ref_table, rng, n_boot=400):
  res = {}
  for stride in sorted({k[1] for k in table}):
    keys = [k for k in table if k[1] == stride and is_fh(k[2])]
    eps = sorted({k[2] for k in keys})
    m = {}
    for metric in ("card", "w1", "cw1", "false_wait", "pre8"):
      ks = [k for k in keys if metric in table[k]]
      if not ks:
        continue
      v = np.array([table[k][metric] for k in ks], float)
      m[metric] = round(float(v.mean()), 4)
      if ref_table is not None and all(k in ref_table for k in ks):
        dv = v - np.array([ref_table[k][metric] for k in ks], float)
        by = defaultdict(list)
        for k, d in zip(ks, dv):
          by[k[2]].append(d)
        sums = np.array([sum(by[ep]) for ep in eps]); cnt = np.array([len(by[ep]) for ep in eps])
        boots = []
        for _ in range(n_boot):
          ix = rng.integers(0, len(eps), len(eps))
          boots.append(sums[ix].sum() / max(cnt[ix].sum(), 1))
        m[metric + "_d"] = round(float(dv.mean()), 4)
        m[metric + "_se"] = round(float(np.std(boots)), 4)
    m["n_play"] = sum(1 for k in keys if k[0] == "play")
    res[f"s{stride}"] = m
  return res


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--train-cache", default=str(Path.home() / "katacr-reproduction/data/compact_n50"))
  p.add_argument("--katacr", default=str(Path.home() / "katacr-reproduction/KataCR"))
  p.add_argument("--ref", default="ft2a_e2")
  p.add_argument("--out", required=True)
  p.add_argument("--decodes", nargs="+", default=["argmax", "win", "poe_raw_1", "poe_blur_1", "poe_blur_05",
                                                   "poe_blur_1_win", "poe_ctx_blur_1", "poe_ctx_blur_1_win"])
  p.add_argument("names", nargs="+")
  args = p.parse_args()
  prior = priors(args.train_cache, args.katacr)
  cache = {}

  def dec_spec(s):
    if s == "argmax":
      return dict(kind="raw", ctx=False, beta=0, window=False)
    if s == "win":
      return dict(kind="raw", ctx=False, beta=0, window=True)
    parts = s.split("_")
    ctx = "ctx" in parts
    kind = "blur" if "blur" in parts else "raw"
    beta = {"1": 1.0, "05": 0.5, "2": 2.0}[[q for q in parts if q in ("1", "05", "2")][0]]
    return dict(kind=kind, ctx=ctx, beta=beta, window="win" in parts)

  rng = np.random.default_rng(0)
  ref_rows = combine(args.ref.split("+"), cache)
  ref_table = {k: flags(e, decode(e, prior, **dec_spec("argmax"))) for k, e in ref_rows.items()}
  report = {}
  for name in args.names:
    rows = combine(name.split("+"), cache)
    print(f"{name}: {len(rows)} common rows", flush=True)
    for ds in args.decodes:
      table = {k: flags(e, decode(e, prior, **dec_spec(ds))) for k, e in rows.items()}
      report[f"{name}|{ds}"] = summarize(table, ref_table, rng)
      s3 = report[f"{name}|{ds}"].get("s3", {})
      print(f"{name}|{ds} s3 " + " ".join(f"{m}={s3.get(m)}" for m in ("card", "w1", "cw1", "cw1_d", "cw1_se",
                                                                        "false_wait", "pre8")), flush=True)
  Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
  main()
