"""Predeclared JSON-cadence weighted ablation on cached author features.

JSON contributes deployment timing statistics ONLY, never fabricated state,
slot/position labels or claimed successful counters. Frozen 44 tags excluded.
"""
import argparse
import hashlib
import json
import math
import os
import socket
from pathlib import Path

try:
  from research_reactive_policy import FILES, FROZEN, DECK, base_card, quantiles
except ModuleNotFoundError:
  from ios.research_reactive_policy import FILES, FROZEN, DECK, base_card, quantiles


def residual_bucket_proportions(gaps):
  """Observed interdeployment intervals, uniformly sampled in real seconds.

  Residual time bins: <=0.4s, 0.4..2s, >=2s. Excludes startup/tail periods
  because those are not observed intervals; not a causal reaction estimator.
  """
  if not gaps or any(not math.isfinite(g) or g <= 0 for g in gaps):
    raise ValueError("need positive observed intervals")
  total = sum(gaps)
  near = sum(min(g, .4) for g in gaps) / total
  mid = sum(min(max(g - .4, 0), 1.6) for g in gaps) / total
  return [near, mid, 1 - near - mid]


def json_cadence(root):
  # Frozen outcomes/events are never examined.
  frozen = {r["battle_tag"] for r in json.loads((root / FROZEN).read_text(encoding="utf-8-sig"))}
  seen, gaps, perspectives, hashes = set(), [], [], {}
  for filename in FILES:
    if filename == FROZEN:
      continue
    blob = (root / filename).read_bytes()
    hashes[filename] = hashlib.sha256(blob).hexdigest()
    for battle in json.loads(blob.decode("utf-8-sig")):
      tag = battle["battle_tag"]
      if tag in frozen or tag in seen:
        continue
      seen.add(tag)
      for side in ("team", "opponent"):
        deck = battle.get(side + "_deck")
        playable = [base_card(c) for c in deck if not str(c).startswith("tower-")] if isinstance(deck, list) else []
        if len(playable) != 8 or set(playable) != DECK:
          continue
        times = sorted({float(e["t_sec"]) for e in battle.get("events", [])
          if e.get("side") == side and not e.get("is_ability") and base_card(e.get("card")) in DECK
          and isinstance(e.get("t_sec"), (int, float)) and not isinstance(e.get("t_sec"), bool)
          and math.isfinite(e["t_sec"]) and e["t_sec"] >= 0})
        observed = [b-a for a, b in zip(times, times[1:]) if b > a]
        gaps.extend(observed)
        perspectives.append({"battle_tag": tag, "perspective": side, "intervals": len(observed),
          "special_cards": [c for c in deck if str(c).endswith(("-hero", "-ev1"))]})
    if hashlib.sha256((root / filename).read_bytes()).hexdigest() != hashes[filename]:
      raise ValueError("source JSON changed during read")
  proportions = residual_bucket_proportions(gaps)
  return {"source_sha256": hashes, "development_battles": len(seen),
    "compatible_perspectives": perspectives, "interdeployment_seconds": quantiles(gaps),
    "residual_bucket_proportions": proportions,
    "training_bucket_mixture": [.75 / 3 + .25 * p for p in proportions],
    "mixture_predeclared": "75% balanced expert bins + 25% observed JSON residual-time bins",
    "limitations": ["All compatible battles include special cards; cadence only, not ordinary-card action labels.",
      "Uniform-time residual statistic excludes unknown starting and ending gaps.",
      "No enemy causal response labels or frame state inferred from deployment times.",
      "Frozen final-test JSON contributes tags only."]}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--features", type=Path, required=True)
  parser.add_argument("--data-root", type=Path, required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--weights-dir", type=Path, required=True)
  args = parser.parse_args()
  if args.output_dir.exists() or args.weights_dir.exists():
    raise FileExistsError("fresh output directories required")
  cadence = json_cadence(args.data_root)
  args.output_dir.mkdir(parents=True)
  args.weights_dir.mkdir(parents=True)
  (args.output_dir / "json_cadence.json").write_text(json.dumps(cadence, indent=2))
  os.environ.update(JAX_PLATFORMS="cpu", KATACR_CONTROL="none", KATACR_TAP_MODE="dry",
                    MPLCONFIGDIR="/private/tmp/katacr-temporal-mpl")
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS", None)
  def no_network(*a, **k):
    raise OSError("offline JSON cadence ablation forbids network/device access")
  socket.socket.connect = no_network
  socket.create_connection = no_network
  socket.getaddrinfo = no_network
  import numpy as np
  import jax
  import jax.numpy as jnp
  import optax
  import training_camp_shadow as shadow
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  runtime = shadow.PolicyRuntime(Path("/Users/leyanwang/tools/KataCR-mac-checkpoints") / shadow.DEFAULT_POLICY_RELATIVE, 3, 3.0)
  records = json.loads(args.features.read_text())
  manifest = json.loads((args.features.parent / "manifest.json").read_text())
  keys = manifest["head_keys"]
  original = tuple(jnp.asarray(runtime.train_state.params[k]["kernel"]) for k in keys)
  rows = {s: [r for r in records if r["split"] == s] for s in ("train", "validation", "test")}
  def arrays(examples):
    return jnp.asarray([r["hidden"] for r in examples]), jnp.asarray([r["target"] for r in examples])
  def predict(weights, x):
    return tuple(x[:, 0 if h == 0 else 1] @ weights[h] for h in range(4))
  def loss(weights, x, y, sample_weight):
    heads = predict(weights, x)
    valid = (y[:, 3] < 20).astype(jnp.float32)
    total = 0
    for h in range(4):
      mask = sample_weight if h == 3 else sample_weight * valid
      ce = optax.softmax_cross_entropy_with_integer_labels(heads[h], y[:, h])
      total += (ce * mask).sum() / jnp.maximum(mask.sum(), 1e-6)
    return total + 10 * sum(jnp.mean((w-ref)**2) for w, ref in zip(weights, original))
  tr_x, tr_y = arrays(rows["train"])
  va_x, va_y = arrays(rows["validation"])
  counts = {b: sum(r["bucket"] == b for r in rows["train"]) for b in ("near", "mid", "wait")}
  mixture = dict(zip(("near", "mid", "wait"), cadence["training_bucket_mixture"]))
  sample_weight = jnp.asarray([mixture[r["bucket"]] * len(rows["train"]) / counts[r["bucket"]] for r in rows["train"]])
  optimizer = optax.chain(optax.clip_by_global_norm(1), optax.adam(1e-4))
  @jax.jit
  def step(weights, opt_state):
    value, grad = jax.value_and_grad(loss)(weights, tr_x, tr_y, sample_weight)
    updates, opt_state = optimizer.update(grad, opt_state, weights)
    return optax.apply_updates(weights, updates), opt_state, value
  validation = jax.jit(lambda weights: loss(weights, va_x, va_y, jnp.ones(va_y.shape[0])))
  weights, state = original, optimizer.init(original)
  best, best_step, best_score = original, 0, float(validation(original))
  history = [{"step": 0, "validation_loss": best_score}]
  for i in range(1, 301):
    weights, state, value = step(weights, state)
    if i % 25 == 0:
      score = float(validation(weights))
      history.append({"step": i, "training_loss": float(value), "validation_loss": score})
      if score < best_score:
        best, best_step, best_score = weights, i, score
  def metrics(weights, examples):
    x, y = arrays(examples)
    p = np.stack([np.argmax(np.asarray(h), -1) for h in predict(weights, x)], -1)
    y = np.asarray(y)
    near, wait, active = y[:, 3] <= 2, y[:, 3] >= 10, y[:, 3] < 20
    def mean(value, mask):
      return float(np.mean(value[mask])) if np.any(mask) else None
    return {"n": len(examples), "near_n": int(near.sum()), "wait_n": int(wait.sum()),
      "false_long_wait_when_expert_near": mean(p[:, 3] > 2, near),
      "premature_play_when_expert_waits": mean(p[:, 3] <= 2, wait),
      "delay_mae_clipped_frames": float(np.mean(np.abs(p[:, 3]-y[:, 3]))),
      "slot_accuracy": mean(p[:, 0] == y[:, 0], active),
      "position_l1_cells": mean(np.abs(p[:, 1:3]-y[:, 1:3]).sum(-1), active),
      "position_exact_accuracy": mean(np.all(p[:, 1:3] == y[:, 1:3], -1), active),
      "near_position_l1_cells": mean(np.abs(p[:, 1:3]-y[:, 1:3]).sum(-1), near),
      "expert_lane_disagreement": mean((p[:, 2] >= 9) != (y[:, 2] >= 9), active)}
  comparison = {s: {str(stride): {"original": metrics(original, [r for r in rows[s] if r["stride"] == stride]),
      "adapted": metrics(best, [r for r in rows[s] if r["stride"] == stride])} for stride in (1, 5, 8)} for s in rows}
  np.savez(args.weights_dir / "temporal_heads.npz", **{k: np.asarray(w) for k, w in zip(keys, best)})
  saved = np.load(args.weights_dir / "temporal_heads.npz", allow_pickle=False)
  if any(not np.array_equal(np.asarray(w), saved[k]) for k, w in zip(keys, best)):
    raise ValueError("saved head adapter mismatch")
  result = {"schema": "katacr.temporal_json_cadence_finetune/v1", "phone_used": False,
    "source_features_sha256": hashlib.sha256(args.features.read_bytes()).hexdigest(),
    "chosen_step_by_validation_only": best_step, "history": history, "metrics": comparison,
    "weights": str(args.weights_dir / "temporal_heads.npz"), "not_deployed": True,
    "json_use": "Only mild temporal sample weights; all state/slot/XY/delay labels remain author replay ground truth."}
  (args.output_dir / "result.json").write_text(json.dumps(result, indent=2))
  print(json.dumps({"chosen_step": best_step, "test": comparison["test"]}), flush=True)


if __name__ == "__main__":
  main()
