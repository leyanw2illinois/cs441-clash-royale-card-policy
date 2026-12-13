"""Does the original policy just repeat the slot it played last?  (offline)

Live 2026-11-07: within each run the model proposed one slot almost always
(r3c 45/46 slot 3, r2 36/53 slot 1), so Fireball / Ice Golem / Cannon sat in
the other slots all game.  On author held-out replays, at the same anchors
and history strides as ``eval_cadence_curve.py``:

* repeat rate: P(pred slot == slot of the last play in history) vs the
  author's own P(next play slot == last play slot);
* counterfactual: relabel only the last play's slot token in the history
  (hand, arena, everything else unchanged) to each other slot and count how
  often the predicted slot follows the relabelled token;
* card identity: P(pred card == card that entered the last-played slot).

No training, weights, phone or network.
"""
import argparse
import io
import json
import lzma
import os
import socket
import tarfile
from collections import Counter
from pathlib import Path

from finetune_temporal_heads import temporal_indices

STRIDES = (1, 3, 5)


def live_like_indices(anchor, plays, stride, states, n=50):
  """Like the live runner: frames with an empty hand slot (refill after a
  play) are never perceived as ready, so they never enter history; the play's
  action token lands on the first ready frame after it."""
  ready = lambda i: all(int(c) != 1 for c in states[i]["cards"])
  if not ready(anchor):
    raise ValueError("anchor not ready")
  chosen, tokens = set(), {}
  g = anchor
  while g >= 0 and len(chosen) < 3 * n:
    j = g
    while j >= 0 and not ready(j) and g - j < stride:
      j -= 1
    if j >= 0 and ready(j):
      chosen.add(j)
    g -= stride
  for p in plays:
    if p >= anchor:
      continue
    j = p + 1
    while j <= anchor and not ready(j):
      j += 1
    if j <= anchor:
      chosen.add(j)
      tokens[j] = p
  idx = sorted(chosen)[-n:]
  if len(idx) != n or idx[-1] != anchor:
    raise ValueError("insufficient history")
  return idx, tokens


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--output-dir", type=Path, required=True)
  p.add_argument("--archive", type=Path, default=Path("/Users/leyanwang/tools/KataCR-full-transfer-20261010.tar.gz"))
  p.add_argument("--anchors-per-episode", type=int, default=24)
  p.add_argument("--no-relabel", action="store_true", help="skip the last-slot relabel counterfactual")
  p.add_argument("--strides", type=int, nargs="+", default=list(STRIDES))
  args = p.parse_args()
  args.output_dir.mkdir(parents=True, exist_ok=False)
  os.environ.update(JAX_PLATFORMS="cpu", JAX_PLATFORM_NAME="cpu", KATACR_CONTROL="none",
                    KATACR_TAP_MODE="dry", MPLCONFIGDIR="/private/tmp/katacr-lockin-mpl")

  def offline(*a, **k):
    raise OSError("offline evaluation forbids device/network access")
  socket.socket.connect = offline
  socket.create_connection = offline
  import numpy as np
  import jax
  import training_camp_shadow as shadow
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.policy.offline.dataset import build_feature
  from katacr.constants.label_list import idx2unit
  from policy_unit_filter import filter_policy_units
  runtime = shadow.PolicyRuntime(
    Path("/Users/leyanwang/tools/KataCR-mac-checkpoints") / shadow.DEFAULT_POLICY_RELATIVE, 3, 3.0)
  params = runtime.train_state.params

  @jax.jit
  def forward(s, a, r, t):
    logits = runtime.model.apply({"params": params}, s, a, r, t, train=False)
    return tuple(h[:, -1] for h in logits)

  rows = []
  with tarfile.open(args.archive, "r:gz") as archive:
    for member in archive:
      if not (member.isfile() and "/katacr-golem-fixed/test/" in member.name and member.name.endswith(".npy.xz")):
        continue
      replay = np.load(io.BytesIO(lzma.decompress(archive.extractfile(member).read())), allow_pickle=True).item()
      states, actions = replay["state"], replay["action"]
      plays = [i for i, a in enumerate(actions) if a["card_id"]]
      if len(plays) < 3:
        continue
      candidates = [anchor for anchor in range(49 * max(STRIDES) + 1, len(states), 2)
                    if any(i < anchor for i in plays) and any(i >= anchor for i in plays)]
      picks = [candidates[int(i)] for i in np.linspace(0, len(candidates) - 1, min(args.anchors_per_episode, len(candidates)), dtype=int)]
      cache = {}
      for anchor in picks:
        last = max(i for i in plays if i < anchor)
        nxt = min(i for i in plays if i >= anchor)
        last_slot, next_slot = actions[last]["card_id"], actions[nxt]["card_id"]
        for stride in args.strides:
          try:
            idx = temporal_indices(anchor, plays, stride)
          except ValueError:
            continue
          for i in idx:
            if i not in cache:
              st, _ = filter_policy_units(states[i], idx2unit=idx2unit)
              cache[i] = build_feature(st, actions[i - 1] if i else {"card_id": 0, "xy": None})
          s = {k: np.stack([cache[i][0][k] for i in idx])[None] for k in runtime.state_keys}
          a = {k: np.stack([cache[i][1][k] for i in idx])[None] for k in runtime.action_keys}
          r = np.full((1, 50), 3, np.float32)
          t = np.asarray([[min(states[i]["time"], runtime.config.max_timestep) for i in idx]], np.int32)
          token = idx.index(last + 1) if last + 1 in idx else None
          logits = jax.device_get(forward(s, a, r, t))
          pred = int(np.argmax(logits[0][0])) + 1
          probs = np.exp(logits[0][0] - logits[0][0].max()); probs /= probs.sum()
          follows = []
          if token is not None and not args.no_relabel:
            for alt in range(1, 5):
              if alt == last_slot:
                continue
              a2 = {k: v.copy() for k, v in a.items()}
              a2["select"][0, token] = alt
              alt_pred = int(np.argmax(jax.device_get(forward(s, a2, r, t))[0][0])) + 1
              follows.append({"alt": alt, "pred": alt_pred})
          live_pred = live_p_last = None
          try:
            lidx, tokens = live_like_indices(anchor, plays, stride, states)
            feats = []
            for i in lidx:
              st, _ = filter_policy_units(states[i], idx2unit=idx2unit)
              act = actions[tokens[i]] if i in tokens else {"card_id": 0, "xy": None}
              feats.append(build_feature(st, act))
            ls = {k: np.stack([f[0][k] for f in feats])[None] for k in runtime.state_keys}
            la = {k: np.stack([f[1][k] for f in feats])[None] for k in runtime.action_keys}
            lt = np.asarray([[min(states[i]["time"], runtime.config.max_timestep) for i in lidx]], np.int32)
            ll = jax.device_get(forward(ls, la, r, lt))[0][0]
            live_pred = int(np.argmax(ll)) + 1
            lp = np.exp(ll - ll.max()); lp /= lp.sum()
            live_p_last = float(lp[last_slot - 1])
          except ValueError:
            pass
          hand = list(states[anchor]["cards"])
          rows.append({"live_like_pred": live_pred, "live_like_p_last_slot": live_p_last,
                       "live_like_pred_card": int(hand[live_pred]) if live_pred else None,"episode": member.name.split("/")[-1], "anchor": anchor, "stride": stride,
                       "last_slot": int(last_slot), "next_slot": int(next_slot), "pred": pred,
                       "p_last_slot": float(probs[last_slot - 1]),
                       "frames_since_last_play": anchor - last, "history_steps_since_last_play": len(idx) - 1 - idx.index(last + 1) if token is not None else None,
                       "pred_card": int(hand[pred]), "next_card": int(states[nxt]["cards"][next_slot]),
                       "follows": follows})
      cache.clear()
      print(json.dumps({"episode": member.name.split("/")[-1], "rows": len(rows)}), flush=True)

  summary = {"schema": "katacr.slot_lockin/v1", "phone_used": False, "training": False, "strides": {}}
  for stride in args.strides:
    sub = [r for r in rows if r["stride"] == stride]
    fol = [f for r in sub for f in r["follows"]]
    summary["strides"][str(stride)] = {
      "hz": 5.0 / stride, "n": len(sub),
      "model_repeats_last_slot": sum(r["pred"] == r["last_slot"] for r in sub) / max(1, len(sub)),
      "author_repeats_last_slot": sum(r["next_slot"] == r["last_slot"] for r in sub) / max(1, len(sub)),
      "slot_accuracy_vs_next_author_play": sum(r["pred"] == r["next_slot"] for r in sub) / max(1, len(sub)),
      "pred_follows_relabelled_last_slot": sum(f["pred"] == f["alt"] for f in fol) / max(1, len(fol)),
      "relabel_trials": len(fol),
      "mean_p_last_slot": float(np.mean([r["p_last_slot"] for r in sub])) if sub else None,
      "pred_card_counts": dict(Counter(r["pred_card"] for r in sub)),
      "live_like_n": sum(r["live_like_pred"] is not None for r in sub),
      "live_like_repeats_last_slot": (lambda L: sum(r["live_like_pred"] == r["last_slot"] for r in L) / max(1, len(L)))([r for r in sub if r["live_like_pred"] is not None]),
      "live_like_mean_p_last_slot": (lambda L: float(np.mean([r["live_like_p_last_slot"] for r in L])) if L else None)([r for r in sub if r["live_like_pred"] is not None]),
      "live_like_slot_accuracy": (lambda L: sum(r["live_like_pred"] == r["next_slot"] for r in L) / max(1, len(L)))([r for r in sub if r["live_like_pred"] is not None]),
      "live_like_pred_card_counts": dict(Counter(r["live_like_pred_card"] for r in sub if r["live_like_pred"] is not None)),
      "author_next_card_counts": dict(Counter(r["next_card"] for r in sub)),
    }
  (args.output_dir / "rows.json").write_text(json.dumps(rows))
  (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
  print(json.dumps(summary, indent=1))


if __name__ == "__main__":
  main()
