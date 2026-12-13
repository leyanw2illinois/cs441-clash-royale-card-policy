"""Held-out evaluation of KataCR StARformer checkpoints (offline, no phone).

For every held-out episode (compact cache from compact_dataset.py) and each
history stride (1 = 5 Hz like the author's data, 3 ~ 1.7 Hz like live), the
model is queried at
* play anchors: the frame of an expert play (decision moment);
* wait anchors: frames where the expert's next play is >= 10 frames away.
History is built like training: step back ``stride`` frames, but never skip
an action frame.  RTG is the live constant (3.0).  Reported:
* card_match (model's card == expert card), cell_exact, cell_within1, l1;
* false_wait (model delay > 8 at a play anchor, live bound) and
  premature (model delay <= 2 at a wait anchor);
* defence subset: expert plays on our half (y >= 17) while an enemy troop
  has reached the river or our half (y >= 15); building-targeter subset: same with a Giant/Hog/Balloon/... there;
* card shares (Fireball, Cannon, Ice Golem ...) model vs expert, and
  repeat-last-slot rate model vs expert.
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--ckpt", action="append", required=True, help="NAME=CKPT_DIR:EPOCH")
  p.add_argument("--cache", required=True, help="dir of held-out .npz (compact_dataset)")
  p.add_argument("--strides", type=int, nargs="+", default=[1, 3])
  p.add_argument("--max-anchors", type=int, default=40, help="per episode and kind")
  p.add_argument("--batch", type=int, default=8)
  p.add_argument("--katacr", default=str(Path.home() / "katacr-reproduction/KataCR"))
  p.add_argument("--output", required=True)
  p.add_argument("--rtg", type=float, default=3.0, help="constant return-to-go fed to the model (live uses 3.0)")
  p.add_argument("--opp-cache", default="", help="opponent-feature dir (opp_dataset.py) for opp models")
  p.add_argument("--tta", action="store_true", help="also query the left-right mirrored history and average log-probs")
  args = p.parse_args()
  sys.path.insert(0, args.katacr); sys.path.insert(0, str(HERE))
  import numpy as np
  import jax
  import orbax.checkpoint as ocp
  from katacr.constants.label_list import idx2unit
  from katacr.policy.offline.starformer import StARConfig, StARformer
  from katacr.utils.ckpt_manager import CheckpointManager
  from compact_dataset import CompactBuilder, CompactDataset

  names = {0: "cannon", 1: "empty", 2: "fireball", 3: "hog-rider", 4: "ice-golem", 5: "ice-spirit",
           6: "ice-spirit-evolution", 7: "musketeer", 8: "skeletons", 9: "skeletons-evolution", 10: "the-log"}
  base = lambda c: names.get(int(c), str(c)).replace("-evolution", "")
  NON_UNIT = ("tower", "bar", "text", "emote", "elixir", "clock", "selected", "skill")
  BUILDING_TARGET = {"giant", "golem", "royal-giant", "royal-giant-evolution", "hog-rider", "balloon", "ram-rider",
                     "battle-ram", "elixir-golem", "goblin-giant", "electro-giant", "royal-hog", "giant-skeleton"}
  unit_name = {i: n for i, n in idx2unit.items()}

  files = sorted(Path(args.cache).glob("*.npz"))
  if args.opp_cache:
    from opp_dataset import OppBuilder
    b = OppBuilder(files, 50, args.opp_cache)
  else:
    b = CompactBuilder(files, 50)
  ds = CompactDataset(b, lr_flip=False, card_shuffle=False, random_interval=1, delay_clip=20)
  starts = np.concatenate([[0], b.done_idx[1:-1] + 1]) if len(b.done_idx) > 2 else np.array([0])
  ep_of = np.searchsorted(b.done_idx[1:], np.arange(len(b.cards)))  # episode index per frame
  ep_names = [f.name for f in files]

  def history(anchor, stride):
    lo = starts[ep_of[anchor]]
    idx, now = [], anchor
    while len(idx) < 50:
      if now < lo:
        return None
      idx.append(now)
      now -= 1 if b.act_sel[now - 1] else stride
    return idx[::-1]

  def enemies(i):
    lo, hi = b.u_off[i], b.u_off[i + 1]
    out = []
    for c, bel, y in zip(b.u_cls[lo:hi], b.u_bel[lo:hi], b.u_y[lo:hi]):
      n = unit_name.get(int(c), "")
      if bel == 1 and c >= 0 and not any(k in n for k in NON_UNIT):
        out.append((n, int(y)))
    return out

  # anchors
  rng = np.random.default_rng(0)
  anchors = []
  for e in range(len(files)):
    lo, hi = starts[e], b.done_idx[e + 1]
    plays = [i for i in range(lo, hi + 1) if b.act_sel[i]]
    waits = [i for i in range(lo, hi + 1) if b.t_delay[i] >= 10]
    for kind, pool in (("play", plays), ("wait", waits)):
      pick = pool if len(pool) <= args.max_anchors else sorted(rng.choice(pool, args.max_anchors, replace=False))
      anchors += [(kind, int(i)) for i in pick]

  def load(spec):
    name, rest = spec.split("=", 1)
    d, ep = rest.rsplit(":", 1)
    mgr = CheckpointManager(d)
    cfg = ocp.CheckpointManager.restore(mgr, int(ep), args=ocp.args.Composite(config=ocp.args.JsonRestore()))["config"]
    if cfg.get("model_variant", "base") == "attr":
      from starformer_attr import StARformerAttr
      model = StARformerAttr(StARConfig(**cfg))
    elif cfg.get("model_variant", "base") == "condpos":
      from starformer_condpos import StARformerCondPos
      model = StARformerCondPos(StARConfig(**cfg))
    elif cfg.get("model_variant", "base") == "opp":
      from starformer_opp import StARformerOpp
      model = StARformerOpp(StARConfig(**cfg))
    else:
      model = StARformer(StARConfig(**cfg))
    B, L = 1, 50
    dummy_s = {"arena": np.zeros((B, L, 32, 18, cfg.get("n_bar_size", 192) * 2 + 2), np.int32),
               "arena_mask": np.zeros((B, L, 32, 18), bool), "cards": np.zeros((B, L, 5), np.int32),
               "elixir": np.zeros((B, L), np.int32)}
    if cfg.get("model_variant", "base") == "opp":
      from opp_features import F_TOTAL
      dummy_s["opp"] = np.zeros((B, L, F_TOTAL), np.float32)
    dummy_a = {"select": np.zeros((B, L), np.int32), "pos": np.zeros((B, L, 2), np.int32)}
    variables = model.init(jax.random.PRNGKey(0), dummy_s, dummy_a, np.zeros((B, L), np.float32),
                           np.zeros((B, L), np.int32), train=False)
    dev = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    abstract = jax.tree_util.tree_map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=dev),
                                      {"params": variables["params"]})
    params = ocp.CheckpointManager.restore(mgr, int(ep), args=ocp.args.Composite(
      variables=ocp.args.StandardRestore(abstract)))["variables"]["params"]
    fwd = jax.jit(lambda s, a, r, t: tuple(h[:, -1] for h in model.apply({"params": params}, s, a, r, t, train=False)))
    return name, fwd

  report = {"schema": "katacr.heldout_eval/v1", "episodes": ep_names, "anchors": Counter(k for k, _ in anchors),
            "strides": args.strides, "rtg": args.rtg, "tta": args.tta, "models": {}}
  for spec in args.ckpt:
    name, fwd = load(spec)
    t0 = time.time()
    rows = []
    for stride in args.strides:
      batch = []
      def flush():
        if not batch:
          return
        S = {k: np.stack([x[0][k] for x in batch]) for k in batch[0][0]}
        A = {k: np.stack([x[1][k] for x in batch]) for k in batch[0][1]}
        R = np.full((len(batch), 50), args.rtg, np.float32)
        T = np.stack([x[2] for x in batch])
        sel, y, x, delay = [np.asarray(v) for v in jax.device_get(fwd(S, A, R, T))]
        if args.tta:   # mirror x (arena columns, previous-action x) and average log-probabilities
          lsm = lambda v: v - np.log(np.exp(v - v.max(-1, keepdims=True)).sum(-1, keepdims=True)) - v.max(-1, keepdims=True)
          Sm = dict(S, arena=S["arena"][:, :, :, ::-1, :].copy(), arena_mask=S["arena_mask"][:, :, :, ::-1].copy())
          pm = A["pos"].copy(); pm[..., 1] = np.where(pm[..., 1] >= 0, 17 - pm[..., 1], pm[..., 1])
          sel_m, y_m, x_m, d_m = [np.asarray(v) for v in jax.device_get(fwd(Sm, dict(A, pos=pm), R, T))]
          sel = (lsm(sel) + lsm(sel_m)) / 2; y = (lsm(y) + lsm(y_m)) / 2
          x = (lsm(x) + lsm(x_m[..., ::-1])) / 2; delay = (lsm(delay) + lsm(d_m)) / 2
        soft = lambda v: (lambda e: e / e.sum())(np.exp(v - v.max()))
        win = np.ones(3)
        for j, (_, _, _, meta) in enumerate(batch):
          pd, py, px, ps = soft(delay[j]), soft(y[j]), soft(x[j]), soft(sel[j])
          meta.update(pred_slot=int(sel[j].argmax()) + 1, pred_y=int(y[j].argmax()), pred_x=int(x[j].argmax()),
                      pred_delay=int(delay[j].argmax()), p_delay=[round(float(v), 5) for v in pd],
                      # full head distributions for offline decoding studies, plus the within-1 decode:
                      # per axis argmax of p(c-1)+p(c)+p(c+1) (Bayes choice for within-1 given the model's y/x independence)
                      p_sel=[round(float(v), 4) for v in ps], p_y=[round(float(v), 4) for v in py],
                      p_x=[round(float(v), 4) for v in px],
                      pred_y_w=int(np.convolve(py, win, "same").argmax()), pred_x_w=int(np.convolve(px, win, "same").argmax()))
          rows.append(meta)
        batch.clear()
      for kind, anchor in anchors:
        idx = history(anchor, stride)
        if idx is None:
          continue
        frames = [ds.frame(i, False, None) for i in idx]
        s = {"arena": np.stack([f[0] for f in frames]), "arena_mask": np.stack([f[1] for f in frames]),
             "cards": np.stack([f[2] for f in frames]), "elixir": np.array([f[3] for f in frames], np.int32)}
        if hasattr(b, "opp"):
          s["opp"] = b.opp[idx]
        sel = np.array([f[4] for f in frames], np.int32); pos = np.stack([f[5] for f in frames]).astype(np.int32)
        a = {"select": np.concatenate([[0], sel[:-1]]).astype(np.int32),
             "pos": np.concatenate([[[0, -1]], pos[:-1]]).astype(np.int32)}
        t = np.minimum(b.timestep[idx], 299).astype(np.int32)
        nxt = anchor + int(b.t_delay[anchor])
        prev_plays = [i for i in idx[:-1] if b.act_sel[i]]
        ens = enemies(anchor)
        meta = {"kind": kind, "stride": stride, "episode": ep_names[ep_of[anchor]], "anchor": anchor,
                "expert_slot": int(b.act_sel[nxt]), "expert_card": base(b.cards[anchor][b.act_sel[nxt]]),
                "expert_x": int(b.act_xy[nxt][0]), "expert_y": int(b.act_xy[nxt][1]), "expert_delay": int(b.t_delay[anchor]),
                "last_slot": int(b.act_sel[prev_plays[-1]]) if prev_plays else None,
                "enemy_on_our_half": any(y >= 15 for _, y in ens),
                "building_targeter_on_our_half": any(n in BUILDING_TARGET and y >= 15 for n, y in ens),
                "hand": [base(c) for c in b.cards[anchor]]}
        batch.append((s, a, t, meta))
        if len(batch) == args.batch:
          flush()
      flush()
    for r in rows:
      r["pred_card"] = r["hand"][r["pred_slot"]]
    def summ(sub):
      plays = [r for r in sub if r["kind"] == "play"]
      waits = [r for r in sub if r["kind"] == "wait"]
      f = lambda L, k: round(sum(k(r) for r in L) / len(L), 3) if L else None
      return {
        "n_play": len(plays), "n_wait": len(waits),
        "card_match": f(plays, lambda r: r["pred_card"] == r["expert_card"]),
        "cell_exact": f(plays, lambda r: (r["pred_x"], r["pred_y"]) == (r["expert_x"], r["expert_y"])),
        "cell_within1": f(plays, lambda r: max(abs(r["pred_x"] - r["expert_x"]), abs(r["pred_y"] - r["expert_y"])) <= 1),
        "card_and_within1": f(plays, lambda r: r["pred_card"] == r["expert_card"] and max(abs(r["pred_x"] - r["expert_x"]), abs(r["pred_y"] - r["expert_y"])) <= 1),
        "l1": f(plays, lambda r: abs(r["pred_x"] - r["expert_x"]) + abs(r["pred_y"] - r["expert_y"])),
        "false_wait": f(plays, lambda r: r["pred_delay"] > 8),
        "premature": f(waits, lambda r: r["pred_delay"] <= 2),
        "premature_bound8": f(waits, lambda r: r["pred_delay"] <= 8),
        "repeat_last_slot_model": f([r for r in plays if r["last_slot"]], lambda r: r["pred_slot"] == r["last_slot"]),
        "repeat_last_slot_expert": f([r for r in plays if r["last_slot"]], lambda r: r["expert_slot"] == r["last_slot"]),
        "model_card_share": dict(Counter(r["pred_card"] for r in plays).most_common()),
        "expert_card_share": dict(Counter(r["expert_card"] for r in plays).most_common()),
      }
    out = {}
    for stride in args.strides:
      sub = [r for r in rows if r["stride"] == stride]
      for group, sel in (("all", lambda r: True), ("fast_hog", lambda r: "OYASSU" in r["episode"] or "lan77" in r["episode"]),
                         ("golem_ai", lambda r: "golem" in r["episode"])):
        g = [r for r in sub if sel(r)]
        out[f"s{stride}/{group}"] = summ(g)
      defence = [r for r in sub if r["kind"] == "play" and r["expert_y"] >= 17 and r["enemy_on_our_half"]]
      out[f"s{stride}/defence"] = summ(defence)
      out[f"s{stride}/vs_building_targeter"] = summ([r for r in defence if r["building_targeter_on_our_half"]])
      cannon = [r for r in sub if r["kind"] == "play" and r["expert_card"] == "cannon"]
      out[f"s{stride}/expert_cannon"] = summ(cannon)
      fb = [r for r in sub if r["kind"] == "play" and r["expert_card"] == "fireball"]
      out[f"s{stride}/expert_fireball"] = summ(fb)
    report["models"][name] = {"spec": spec, "seconds": round(time.time() - t0, 1), "metrics": out}
    Path(args.output).with_suffix(f".{name}.rows.json").write_text(json.dumps(rows))
    print(json.dumps({name: {k: {m: v[m] for m in ("n_play", "card_match", "cell_within1", "card_and_within1", "false_wait", "premature", "repeat_last_slot_model")}
                             for k, v in out.items()}}), flush=True)
  Path(args.output).write_text(json.dumps(report, indent=1, default=int))


if __name__ == "__main__":
  main()
