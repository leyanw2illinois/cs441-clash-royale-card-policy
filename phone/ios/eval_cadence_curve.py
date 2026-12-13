"""Original-model sampling-cadence curve on author replays (evaluation only).

How often does the unchanged author checkpoint wait when the author actually
played soon, if its 50-step history is sampled every ``stride`` replay frames
(5 Hz / stride)?  Same anchors, labels and metrics as
``finetune_temporal_heads.py``; no training, no weights written, no phone or
network access.  Delay labels stay in original ~0.2 s replay frames.
"""
import argparse
import hashlib
import io
import json
import lzma
import os
import socket
import tarfile
import time
from pathlib import Path

from finetune_temporal_heads import temporal_indices

STRIDES = (1, 2, 3, 4, 5, 8)
MAX_STRIDE = max(STRIDES)


def metrics(rows):
  import numpy as np
  pred = np.asarray([r["pred"] for r in rows])
  true = np.asarray([r["target"] for r in rows])
  near, wait, active = true[:, 3] <= 2, true[:, 3] >= 10, true[:, 3] < 20

  def mean(value, mask):
    return float(np.mean(value[mask])) if np.any(mask) else None
  return {
    "n": len(rows), "near_n": int(near.sum()), "wait_n": int(wait.sum()),
    "false_long_wait_when_expert_near": mean(pred[:, 3] > 2, near),
    "false_wait_beyond_author_bound_when_expert_near": mean(pred[:, 3] > 8, near),
    "premature_play_when_expert_waits": mean(pred[:, 3] <= 2, wait),
    "slot_accuracy": mean(pred[:, 0] == true[:, 0], active),
    "position_l1_cells": mean(np.abs(pred[:, 1:3] - true[:, 1:3]).sum(-1), active),
    "position_exact_accuracy": mean(np.all(pred[:, 1:3] == true[:, 1:3], axis=-1), active),
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--archive", type=Path,
                      default=Path("/Users/leyanwang/tools/KataCR-full-transfer-20261010.tar.gz"))
  parser.add_argument("--train-episodes", type=int, default=6)
  args = parser.parse_args()
  if args.output_dir.exists():
    raise FileExistsError("choose a fresh output directory")
  args.output_dir.mkdir(parents=True)
  os.environ.update(JAX_PLATFORMS="cpu", JAX_PLATFORM_NAME="cpu", KATACR_CONTROL="none",
                    KATACR_TAP_MODE="dry", MPLCONFIGDIR="/private/tmp/katacr-temporal-mpl")
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS", None)

  def no_network(*_a, **_k):
    raise OSError("offline cadence evaluation forbids device/network access")
  socket.socket.connect = no_network
  socket.create_connection = no_network
  socket.getaddrinfo = no_network
  import numpy as np
  import jax
  import training_camp_shadow as shadow
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.policy.offline.dataset import build_feature
  from katacr.constants.label_list import idx2unit
  from policy_unit_filter import filter_policy_units
  started = time.monotonic()
  runtime = shadow.PolicyRuntime(
    Path("/Users/leyanwang/tools/KataCR-mac-checkpoints") / shadow.DEFAULT_POLICY_RELATIVE, 3, 3.0)
  params = runtime.train_state.params

  @jax.jit
  def forward(s, a, r, t):
    logits = runtime.model.apply({"params": params}, s, a, r, t, train=False)
    return tuple(h[:, -1] for h in logits)

  digest = hashlib.sha256()
  with args.archive.open("rb") as handle:
    for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
      digest.update(chunk)
  expected = args.archive.with_suffix(args.archive.suffix + ".sha256").read_text().split()[0]
  if digest.hexdigest() != expected:
    raise ValueError("transfer archive SHA mismatch")

  rows, inventory = [], []
  with tarfile.open(args.archive, "r:gz") as archive:
    members = [m for m in archive.getmembers() if m.isfile() and "/katacr-golem-fixed/" in m.name
               and m.name.endswith(".npy.xz")]
    train = sorted([m for m in members if "/train/" in m.name], key=lambda m: m.name)
    held_out = sorted([m for m in members if "/test/" in m.name], key=lambda m: m.name)
    picked = [train[int(i)] for i in np.linspace(0, len(train) - 1, args.train_episodes, dtype=int)]
    choices = [("train", m) for m in picked] + [("held_out", m) for m in held_out]
    for role, member in choices:
      if member.size > 64 * 1024 * 1024:
        raise ValueError("selected replay exceeds bounded memory limit")
      blob = archive.extractfile(member).read()
      replay = np.load(io.BytesIO(lzma.decompress(blob)), allow_pickle=True).item()
      states, actions = replay["state"], replay["action"]
      plays = [i for i, action in enumerate(actions) if action["card_id"]]
      if not plays:
        continue
      n = min(len(states), plays[-1] + 1)
      buckets = {"near": [], "mid": [], "wait": []}
      for anchor in range(49 * MAX_STRIDE, n, 3):
        future = next((i for i in plays if i >= anchor), None)
        if future is None:
          continue
        delay = future - anchor
        slot = actions[future]["card_id"]
        if not 1 <= slot <= 4 or states[anchor]["cards"][slot] != states[future]["cards"][slot]:
          continue
        xy = np.asarray(actions[future]["xy"], np.int32)
        if xy.shape != (2,) or not (0 <= xy[0] < 18 and 0 <= xy[1] < 32):
          continue
        buckets["near" if delay <= 2 else "mid" if delay < 10 else "wait"].append((anchor, future))
      anchors = []
      for bucket, options in buckets.items():
        for i in (np.linspace(0, len(options) - 1, min(4, len(options)), dtype=int) if options else []):
          anchors.append((bucket, *options[int(i)]))
      cache = {}
      for bucket, anchor, future in anchors:
        target_action = actions[future]
        target = [int(target_action["card_id"]) - 1, int(target_action["xy"][1]),
                  int(target_action["xy"][0]), min(future - anchor, 20)]
        for stride in STRIDES:
          indexes = temporal_indices(anchor, plays, stride)
          for i in indexes:
            if i not in cache:
              state, _ = filter_policy_units(states[i], idx2unit=idx2unit)
              cache[i] = build_feature(state, actions[i - 1] if i else {"card_id": 0, "xy": None})
          inputs = (
            {k: np.stack([cache[i][0][k] for i in indexes])[None] for k in runtime.state_keys},
            {k: np.stack([cache[i][1][k] for i in indexes])[None] for k in runtime.action_keys},
            np.full((1, 50), 3, np.float32),
            np.asarray([[min(states[i]["time"], runtime.config.max_timestep) for i in indexes]], np.int32),
          )
          logits = jax.device_get(forward(*inputs))
          rows.append({"split": role, "episode": member.name, "anchor": anchor, "bucket": bucket,
                       "stride": stride, "target": target,
                       "pred": [int(np.argmax(h[0])) for h in logits],
                       "span_seconds": int(states[anchor]["time"]) - int(states[indexes[0]]["time"])})
        cache.clear()
      inventory.append({"split": role, "member": member.name,
                        "sha256": hashlib.sha256(blob).hexdigest(), "anchors": len(anchors)})
      print(json.dumps({"episode": member.name, "split": role, "anchors": len(anchors),
                        "rows": len(rows)}), flush=True)

  curve = {}
  for split in ("train", "held_out", "all"):
    subset = [r for r in rows if split == "all" or r["split"] == split]
    curve[split] = {str(s): {"hz": 5.0 / s, **metrics([r for r in subset if r["stride"] == s])}
                    for s in STRIDES if any(r["stride"] == s for r in subset)}
  result = {
    "schema": "katacr.cadence_curve/v1", "phone_used": False, "training": False,
    "weights_written": False, "checkpoint_epoch": 3, "rtg": 3.0, "archive_sha256": expected,
    "strides": STRIDES, "delay_unit": "original replay frames (~0.2 s)",
    "definitions": {
      "false_long_wait_when_expert_near": "author played within 2 frames but model delay > 2 (live bound)",
      "false_wait_beyond_author_bound_when_expert_near": "same but model delay > 8 (author eval bound)",
    },
    "episodes": inventory, "curve": curve, "elapsed_seconds": time.monotonic() - started,
    "limitations": [
      "Author replays: perception is the author's, not the current iPhone perception.",
      "Expert-imitation timing, not defence success or win rate.",
      "Train episodes may have been seen by the checkpoint; held_out uses the author /test/ split.",
    ],
  }
  (args.output_dir / "rows.json").write_text(json.dumps(rows))
  (args.output_dir / "result.json").write_text(json.dumps(result, indent=2))
  print(json.dumps(curve["held_out"], indent=1))


if __name__ == "__main__":
  main()
