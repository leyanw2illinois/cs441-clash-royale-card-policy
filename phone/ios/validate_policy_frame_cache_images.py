#!/usr/bin/env python3
"""Offline cache validation on single states extracted from saved game PNGs.

No WDA client is constructed.  Network is disabled before model import.
Static-image repeats initialize the perception tracker only; exactly one
state per source image enters a fresh policy history.  This is not a replay,
a decision-latency benchmark, or evidence of tactical success.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import time
import types
from pathlib import Path


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--images", type=Path, nargs="+", required=True)
  parser.add_argument("--torch-device", choices=("cpu", "mps"), default="mps")
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  if args.output.exists():
    raise FileExistsError(f"output already exists; choose a new evidence file: {args.output}")
  for image_path in args.images:
    if not image_path.is_file():
      raise FileNotFoundError(f"saved image does not exist: {image_path}")
  os.environ["JAX_PLATFORMS"] = "cpu"
  os.environ["JAX_PLATFORM_NAME"] = "cpu"
  os.environ["CUDA_VISIBLE_DEVICES"] = ""
  os.environ["MPLBACKEND"] = "Agg"
  os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/katacr-cache-validation-mpl")
  os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/katacr-cache-validation-cache")
  os.environ.setdefault("YOLO_CONFIG_DIR", "/private/tmp/katacr-cache-validation-yolo")
  os.environ["KATACR_CONTROL"] = "none"
  os.environ["KATACR_TAP_MODE"] = "dry"
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS", None)
  os.environ.pop("KATACR_ALLOW_FILE_LIVE_CONTROL", None)
  blocked_connections = []

  def blocked_connect(_socket, target):
    blocked_connections.append(str(target))
    raise OSError("offline cache validator forbids every network connection, including WDA")
  socket.socket.connect = blocked_connect
  def blocked_connection_factory(address, *_args, **_kwargs):
    blocked_connections.append(str(address))
    raise OSError("offline cache validator forbids every network connection, including WDA")
  socket.create_connection = blocked_connection_factory
  def blocked_dns(host, *_args, **_kwargs):
    blocked_connections.append("dns:"+str(host))
    raise OSError("offline cache validator forbids DNS/network access")
  socket.getaddrinfo = blocked_dns

  import cv2
  import jax
  import numpy as np
  import training_camp_live as live

  def deny_device(*_args, **_kwargs):
    raise RuntimeError("offline cache validator may not construct a WDA client")
  live.RestrictedWDAClient = deny_device
  root = Path("/Users/leyanwang/tools/KataCR-mac-checkpoints")
  rows = []
  result = {"schema": "katacr.policy_frame_cache_saved_image_validation/v1",
    "offline_only": True, "phone_client_constructed": False,
    "input_kind": "one_actual_saved_image_state_per_fresh_policy_history",
    "policy_history_is_not_a_reconstructed_battle": True, "records": rows}
  try:
    with live.LiveModelRuntime(source_root=live.DEFAULT_SOURCE_ROOT,
      checkpoint_root=root, paddleocr_root=live.DEFAULT_PADDLEOCR_ROOT,
      policy_dir=root/live.DEFAULT_POLICY_RELATIVE, policy_epoch=3, rtg=3.0,
      torch_device=args.torch_device, decision_stride=1, policy_frame_cache=True) as runtime:
      result["runtime_info"] = runtime.runtime_info
      for image_path in args.images:
        row = {"file": str(image_path.resolve()), "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest()}
        rows.append(row)
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
          raise ValueError(f"saved image is unreadable: {image_path}")
        row["shape"] = list(image.shape)
        runtime.reset_episode("offline-static-"+row["sha256"][:12])
        tick = None
        attempts = []
        for index in range(1, 7):
          captured = types.SimpleNamespace(image=image.copy(), frame_id=index,
            captured_monotonic=time.monotonic(), capture_ms=0.0)
          tick = runtime.process(captured)
          attempts.append({"static_tracker_initialization_pass": index,
            "accepted": tick is not None,
            "readiness_reason": runtime.last_perception_diagnostics.get("readiness_reason")})
          if tick is not None:
            break
        row["tracker_initialization"] = attempts
        row["static_repeats_never_appended_to_policy"] = True
        if tick is None:
          row["status"] = "saved_image_feature_rejected"
          row["last_diagnostics"] = runtime.last_perception_diagnostics
          continue
        # Only one observed state is appended; previous action is the model's
        # defined episode-reset token, not a guessed historical phone action.
        runtime.policy.add_observation(tick.state, {"card_id": 0, "xy": None, "offset": 0}, 0.0)
        row["previous_action_context"] = "defined_episode_reset_noop_not_reconstructed_historical_action"
        row["policy_history_steps"] = runtime.policy.history_steps
        row["recognized_timer"] = int(tick.state["time"])
        row["recognized_cards"] = tick.info["cards"]
        row["recognized_elixir"] = int(tick.info["elixir"])
        row["raw_detections"] = tick.raw_detections
        row["policy_units"] = tick.policy_units
        row["policy_unit_filter"] = tick.policy_unit_filter
        row["cache_validation"] = runtime.policy.prewarm_frame_cache()
        row["status"] = "equivalent" if row["cache_validation"]["ready"] else "cache_rejected"
        inputs = runtime.policy._inference_inputs(runtime.policy.n_step)
        canonical = jax.device_get(runtime.policy._forward(runtime.policy.train_state.params, *inputs))
        cached = jax.device_get(runtime.policy._frame_cache.forward(runtime.policy.train_state.params, *inputs))
        row["last_real_step_logits"] = {name: {"canonical": np.asarray(left[0, 0]).tolist(),
          "cached": np.asarray(right[0, 0]).tolist()} for name, left, right in zip(("select", "y", "x", "delay"), canonical, cached)}
        print(json.dumps({"image": str(image_path), "status": row["status"],
          "history_steps": row["policy_history_steps"], "checks": row["cache_validation"].get("equivalence")}), flush=True)
  except Exception as exc:
    result["error"] = f"{type(exc).__name__}: {exc}"
    raise
  finally:
    result["blocked_network_connection_attempts"] = blocked_connections
    result["all_saved_image_states_equivalent"] = bool(rows) and all(row.get("status") == "equivalent" for row in rows)
    result["limitations"] = [
      "One-state padded windows validate actual perception inputs, not 50 distinct real battle frames.",
      "Repeated image processing only initializes tracker IDs; these repeats are not policy history.",
      "Detected labels are original model predictions, not independently verified ground truth.",
      "No phone state, game action, live fps, live strategy, or battle outcome was observed or changed.",
      "Initial previous-action reset token and fixed zero reward are context for numerical equivalence only."]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
      output.write(json.dumps(live._jsonable(result), indent=2)+"\n")
  if not result["all_saved_image_states_equivalent"]:
    raise SystemExit(2)


if __name__ == "__main__":
  main()
