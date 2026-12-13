"""Offline frozen-backbone temporal head adaptation; never imports a controller.

Author train/test episodes remain separate. Final test is evaluated only after
validation chooses a checkpoint. Targets retain original 5Hz delay semantics.
No invented state, interpolated frames or JSON-to-state conversions.
"""
import argparse
import hashlib
import io
import json
import lzma
import os
import socket
import tarfile
from pathlib import Path


def temporal_indices(anchor, plays, stride):
  if anchor < 49 * stride:
    raise ValueError("insufficient genuine history")
  indexes = set(range(anchor - 49 * stride, anchor + 1, stride))
  indexes.update(i + 1 for i in plays if anchor - 49 * stride <= i < anchor)
  indexes = sorted(indexes)[-50:]
  if len(indexes) != 50 or indexes[-1] != anchor:
    raise ValueError("invalid history")
  if any(i + 1 not in indexes for i in plays if indexes[0] - 1 <= i < anchor):
    raise ValueError("lost an intervening action")
  return indexes


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--weights-dir", type=Path, required=True)
  parser.add_argument("--archive", type=Path, default=Path("/Users/leyanwang/tools/KataCR-full-transfer-20261010.tar.gz"))
  parser.add_argument("--steps", type=int, default=300)
  args = parser.parse_args()
  if args.output_dir.exists() or args.weights_dir.exists():
    raise FileExistsError("choose fresh output and weights directories")
  args.output_dir.mkdir(parents=True)
  args.weights_dir.mkdir(parents=True)
  os.environ.update(JAX_PLATFORMS="cpu", JAX_PLATFORM_NAME="cpu",
                    KATACR_CONTROL="none", KATACR_TAP_MODE="dry",
                    MPLCONFIGDIR="/private/tmp/katacr-temporal-mpl")
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS", None)
  def no_network(*a, **k):
    raise OSError("offline temporal training forbids device/network access")
  socket.socket.connect = no_network
  socket.create_connection = no_network
  socket.getaddrinfo = no_network
  import numpy as np
  import jax
  import jax.numpy as jnp
  import optax
  import training_camp_shadow as shadow
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.policy.offline.dataset import build_feature
  from katacr.constants.label_list import idx2unit
  from policy_unit_filter import filter_policy_units
  runtime = shadow.PolicyRuntime(Path("/Users/leyanwang/tools/KataCR-mac-checkpoints") / shadow.DEFAULT_POLICY_RELATIVE, 3, 3.0)
  params = runtime.train_state.params
  # Discover the four top-level no-bias output kernels, not internal layers.
  keys = []
  for width in (4, 32, 18, 21):
    candidates = [k for k, v in params.items() if k.startswith("Dense_")
                  and set(v) == {"kernel"} and v["kernel"].shape == (runtime.config.n_embd_global, width)]
    if len(candidates) != 1:
      raise ValueError(f"ambiguous output head {width}: {candidates}")
    keys.append(candidates[0])
  original = tuple(jnp.asarray(params[k]["kernel"]) for k in keys)
  def encode(s, a, r, t):
    logits, captured = runtime.model.apply({"params": params}, s, a, r, t, train=False,
      capture_intermediates=lambda module, method: module.name == "LayerNorm_0" and len(module.scope.path) == 1,
      mutable=["intermediates"])
    hidden = captured["intermediates"]["LayerNorm_0"]["__call__"][0]
    return hidden.reshape(1, 50, 2, runtime.config.n_embd_global)[:, -1], tuple(h[:, -1] for h in logits)
  encoder = jax.jit(encode)
  # Reading the user-supplied archive does not download/install/extract >1GB.
  # Only selected replay members are loaded, and each must be <64MiB.
  archive_digest = hashlib.sha256()
  with args.archive.open("rb") as handle:
    for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
      archive_digest.update(chunk)
  sidecar = args.archive.with_suffix(args.archive.suffix + ".sha256")
  expected = sidecar.read_text().split()[0]
  if archive_digest.hexdigest() != expected:
    raise ValueError("transfer archive SHA mismatch")
  records, inventory = [], []
  with tarfile.open(args.archive, "r:gz") as archive:
    members = [m for m in archive.getmembers() if m.isfile() and "/katacr-golem-fixed/" in m.name and m.name.endswith(".npy.xz")]
    train_members = sorted([m for m in members if "/train/" in m.name], key=lambda m: m.name)
    val_members = sorted([m for m in members if "/test/" in m.name and "20240512_000112" in m.name], key=lambda m: m.name)[:2]
    test_members = sorted([m for m in members if "/test/" in m.name and "20240512_125540" in m.name], key=lambda m: m.name)[:2]
    if len(train_members) < 6 or len(val_members) != 2 or len(test_members) != 2:
      raise ValueError("expected author train and distinct validation/test recording groups")
    selected_train = [train_members[int(i)] for i in np.linspace(0, len(train_members) - 1, 6, dtype=int)]
    choices = [("train", m) for m in selected_train] + [("validation", m) for m in val_members] + [("test", m) for m in test_members]
    if len({m.name for _, m in choices}) != len(choices):
      raise ValueError("episode split overlap")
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
      candidates = {"near": [], "mid": [], "wait": []}
      for anchor in range(392, n, 3):
        future = next((i for i in plays if i >= anchor), None)
        if future is None:
          continue
        delay = future - anchor
        slot = actions[future]["card_id"]
        # Future slot must still contain the same card at the current state.
        if not 1 <= slot <= 4 or states[anchor]["cards"][slot] != states[future]["cards"][slot]:
          continue
        xy = np.asarray(actions[future]["xy"], np.int32)
        if xy.shape != (2,) or not (0 <= xy[0] < 18 and 0 <= xy[1] < 32):
          continue
        bucket = "near" if delay <= 2 else "mid" if delay < 10 else "wait"
        candidates[bucket].append((anchor, future))
      anchors = []
      for bucket, options in candidates.items():
        for i in np.linspace(0, len(options) - 1, min(4, len(options)), dtype=int) if options else []:
          anchors.append((bucket, *options[int(i)]))
      feature_cache = {}
      for bucket, anchor, future in anchors:
        target_action = actions[future]
        target = [int(target_action["card_id"]) - 1,
                  int(target_action["xy"][1]), int(target_action["xy"][0]), min(future - anchor, 20)]
        for stride in (1, 5, 8):
          indexes = temporal_indices(anchor, plays, stride)
          for i in indexes:
            if i not in feature_cache:
              state, _ = filter_policy_units(states[i], idx2unit=idx2unit)
              feature_cache[i] = build_feature(state, actions[i-1] if i else {"card_id": 0, "xy": None})
          inputs = ({k: np.stack([feature_cache[i][0][k] for i in indexes])[None] for k in runtime.state_keys},
                    {k: np.stack([feature_cache[i][1][k] for i in indexes])[None] for k in runtime.action_keys},
                    np.full((1, 50), 3, np.float32),
                    np.asarray([[min(states[i]["time"], runtime.config.max_timestep) for i in indexes]], np.int32))
          hidden, logits = jax.device_get(encoder(*inputs))
          hidden = hidden[0]
          reconstructed = [hidden[0 if h == 0 else 1] @ np.asarray(original[h]) for h in range(4)]
          error = max(float(np.max(np.abs(reconstructed[h] - logits[h][0]))) for h in range(4))
          if error > 2e-4 or any(np.argmax(reconstructed[h]) != np.argmax(logits[h][0]) for h in range(4)):
            raise ValueError("frozen feature/head reconstruction is not equivalent")
          records.append({"split": role, "episode": member.name, "anchor": anchor, "bucket": bucket,
                          "stride": stride, "span": int(states[anchor]["time"]) - int(states[indexes[0]]["time"]),
                          "target": target, "hidden": hidden.tolist(), "head_reconstruction_error": error})
        # Do not retain a whole episode of image-like arena tensors.
        feature_cache.clear()
      inventory.append({"split": role, "member": member.name, "sha256": hashlib.sha256(blob).hexdigest(),
                        "anchors": len(anchors), "source_frames": n})
      print(json.dumps({"encoded": member.name, "split": role, "anchors": len(anchors), "total_records": len(records)}), flush=True)
  (args.output_dir / "features.json").write_text(json.dumps(records))
  (args.output_dir / "manifest.json").write_text(json.dumps({"archive_sha256": expected, "episodes": inventory,
    "head_keys": keys,
    "source_checkpoint": str(Path("/Users/leyanwang/tools/KataCR-mac-checkpoints") / shadow.DEFAULT_POLICY_RELATIVE / "003"),
    "deterministic_full_batch": True,
    "delay_unit": "original replay frames (~0.2s), not sampled observations",
    "conditioning": "fixed RTG3 as current runner; no future returns used",
    "phone_used": False, "split_warning": "Author test recording groups separated for validation/final test; original checkpoint training exposure cannot be proven."}, indent=2))
  train = [r for r in records if r["split"] == "train"]
  valid = [r for r in records if r["split"] == "validation"]
  test = [r for r in records if r["split"] == "test"]
  if not all((train, valid, test)):
    raise ValueError("empty split")
  def arrays(rows):
    return jnp.asarray([r["hidden"] for r in rows]), jnp.asarray([r["target"] for r in rows])
  tr_x, tr_y = arrays(train)
  va_x, va_y = arrays(valid)
  def predict(weights, hidden):
    return tuple(hidden[:, 0 if h == 0 else 1] @ weights[h] for h in range(4))
  def objective(weights, hidden, target):
    logits = predict(weights, hidden)
    # Preserve genuine waiting labels, including >=20 censored far-future class.
    near = (target[:, 3] < 20).astype(jnp.float32)
    losses = []
    for h in range(4):
      ce = optax.softmax_cross_entropy_with_integer_labels(logits[h], target[:, h])
      mask = jnp.ones_like(near) if h == 3 else near
      losses.append((ce * mask).sum() / jnp.maximum(mask.sum(), 1))
    anchor_penalty = sum(jnp.mean((w - ref) ** 2) for w, ref in zip(weights, original))
    return sum(losses) + 10 * anchor_penalty
  optimizer = optax.chain(optax.clip_by_global_norm(1), optax.adam(1e-4))
  @jax.jit
  def step(weights, opt_state, hidden, target):
    loss, grads = jax.value_and_grad(objective)(weights, hidden, target)
    updates, opt_state = optimizer.update(grads, opt_state, weights)
    return optax.apply_updates(weights, updates), opt_state, loss
  validation_loss = jax.jit(objective)
  def metrics(weights, rows):
    hidden, target = arrays(rows)
    pred = np.stack([np.argmax(np.asarray(p), axis=-1) for p in predict(weights, hidden)], axis=-1)
    true = np.asarray(target)
    near, wait, active = true[:, 3] <= 2, true[:, 3] >= 10, true[:, 3] < 20
    def mean(value, mask):
      return float(np.mean(value[mask])) if np.any(mask) else None
    return {"n": len(rows), "near_n": int(near.sum()), "wait_n": int(wait.sum()),
      "false_long_wait_when_expert_near": mean(pred[:, 3] > 2, near),
      "premature_play_when_expert_waits": mean(pred[:, 3] <= 2, wait),
      "delay_mae_clipped_frames": float(np.mean(np.abs(pred[:, 3] - true[:, 3]))),
      "slot_accuracy": mean(pred[:, 0] == true[:, 0], active),
      "position_l1_cells": mean(np.abs(pred[:, 1:3] - true[:, 1:3]).sum(-1), active),
      "position_exact_accuracy": mean(np.all(pred[:, 1:3] == true[:, 1:3], axis=-1), active),
      "near_position_l1_cells": mean(np.abs(pred[:, 1:3] - true[:, 1:3]).sum(-1), near),
      "expert_lane_disagreement": mean((pred[:, 2] >= 9) != (true[:, 2] >= 9), active)}
  weights = original
  opt_state = optimizer.init(weights)
  best_loss = float(validation_loss(weights, va_x, va_y))
  best, best_step, history = weights, 0, [{"step": 0, "validation_loss": best_loss}]
  for i in range(1, args.steps + 1):
    weights, opt_state, loss = step(weights, opt_state, tr_x, tr_y)
    if i % 25 == 0:
      score = float(validation_loss(weights, va_x, va_y))
      history.append({"step": i, "training_loss": float(loss), "validation_loss": score})
      if score < best_loss:
        best_loss, best, best_step = score, weights, i
      print(json.dumps(history[-1]), flush=True)
  # Final test has not influenced checkpoint selection or optimizer settings.
  comparison = {}
  for role, rows in (("train", train), ("validation", valid), ("test", test)):
    comparison[role] = {str(stride): {"original": metrics(original, [r for r in rows if r["stride"] == stride]),
                                     "adapted": metrics(best, [r for r in rows if r["stride"] == stride])}
                        for stride in (1, 5, 8)}
  np.savez(args.weights_dir / "temporal_heads.npz", **{k: np.asarray(w) for k, w in zip(keys, best)})
  # Verify portable adapter serialization reproduces predictions.
  loaded = np.load(args.weights_dir / "temporal_heads.npz", allow_pickle=False)
  restored = tuple(jnp.asarray(loaded[k]) for k in keys)
  if any(not np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(best, restored)):
    raise ValueError("saved adapter verification failed")
  result = {"schema": "katacr.temporal_head_finetune/v1", "phone_used": False,
    "backbone_frozen": True, "trainable_parameters": sum(int(w.size) for w in original),
    "chosen_step_by_validation_only": best_step, "steps": args.steps, "learning_rate": 1e-4,
    "history": history, "metrics": comparison, "weights": str(args.weights_dir / "temporal_heads.npz"),
    "not_deployed": True, "record_counts": {s: len([r for r in records if r["split"] == s]) for s in ("train", "validation", "test")},
    "limitations": ["Small pilot: six train episodes, two validation, two final-test episodes.",
      "Expert imitation metrics are not reactive-defense success or win rate.",
      "True long waits retained; far future delay>=20 is censored and spatial/card heads masked.",
      "Action-successor observations preserved; phone detection misses and incorrect perception not simulated.",
      "No user JSON converted into missing state or used as unverified counterplay labels."]}
  (args.output_dir / "result.json").write_text(json.dumps(result, indent=2))
  print(json.dumps({"chosen_step": best_step, "test": comparison["test"]}), flush=True)


if __name__ == "__main__":
  main()
