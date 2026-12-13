"""Verify saved adapters in the actual original model, with no device access."""
import argparse
import copy
import hashlib
import io
import json
import lzma
import os
import socket
import tarfile
from pathlib import Path


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--features-dir", type=Path, required=True)
  parser.add_argument("--adapters", type=Path, nargs="+", required=True)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  if args.output.exists():
    raise FileExistsError("choose a fresh verification output")
  os.environ.update(JAX_PLATFORMS="cpu", KATACR_CONTROL="none", KATACR_TAP_MODE="dry",
                    MPLCONFIGDIR="/private/tmp/katacr-temporal-mpl")
  os.environ.pop("KATACR_ENABLE_LIVE_TAPS", None)
  def offline(*a, **k):
    raise OSError("adapter verification forbids device/network access")
  socket.socket.connect = offline
  socket.create_connection = offline
  socket.getaddrinfo = offline
  import numpy as np
  import jax
  import training_camp_shadow as shadow
  shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
  from katacr.policy.offline.dataset import build_feature
  from katacr.constants.label_list import idx2unit
  from policy_unit_filter import filter_policy_units
  from finetune_temporal_heads import temporal_indices
  manifest = json.loads((args.features_dir / "manifest.json").read_text())
  records = json.loads((args.features_dir / "features.json").read_text())
  sample = next(r for r in records if r["split"] == "test" and r["stride"] == 8)
  source = next(m for m in manifest["episodes"] if m["member"] == sample["episode"])
  with tarfile.open("/Users/leyanwang/tools/KataCR-full-transfer-20261010.tar.gz", "r:gz") as archive:
    member = archive.getmember(source["member"])
    if member.size > 64 * 1024 * 1024:
      raise ValueError("member size exceeds safety bound")
    blob = archive.extractfile(member).read()
  if hashlib.sha256(blob).hexdigest() != source["sha256"]:
    raise ValueError("replay hash changed")
  replay = np.load(io.BytesIO(lzma.decompress(blob)), allow_pickle=True).item()
  plays = [i for i, a in enumerate(replay["action"]) if a["card_id"]]
  indexes = temporal_indices(sample["anchor"], plays, sample["stride"])
  features = []
  for i in indexes:
    state, _ = filter_policy_units(replay["state"][i], idx2unit=idx2unit)
    features.append(build_feature(state, replay["action"][i-1]))
  runtime = shadow.PolicyRuntime(Path("/Users/leyanwang/tools/KataCR-mac-checkpoints") / shadow.DEFAULT_POLICY_RELATIVE, 3, 3.0)
  inputs = ({k: np.stack([s[k] for s, a in features])[None] for k in runtime.state_keys},
            {k: np.stack([a[k] for s, a in features])[None] for k in runtime.action_keys},
            np.full((1, 50), 3, np.float32),
            np.asarray([[min(replay["state"][i]["time"], runtime.config.max_timestep) for i in indexes]], np.int32))
  original = runtime.train_state.params
  def digest(params, exclude=()):
    value = hashlib.sha256()
    for key in sorted(params):
      if key in exclude:
        continue
      value.update(key.encode())
      for leaf in jax.tree_util.tree_leaves(params[key]):
        leaf = np.asarray(leaf)
        value.update((str(leaf.dtype) + str(leaf.shape)).encode())
        value.update(leaf.tobytes())
    return value.hexdigest()
  backbone_sha = digest(original, manifest["head_keys"])
  baseline_sha = digest(original)
  checks = []
  for path in args.adapters:
    arrays = np.load(path, allow_pickle=False)
    if set(arrays.files) != set(manifest["head_keys"]):
      raise ValueError("adapter keys mismatch")
    params = copy.deepcopy(original)
    expected = []
    for h, key in enumerate(manifest["head_keys"]):
      if arrays[key].shape != original[key]["kernel"].shape or not np.all(np.isfinite(arrays[key])):
        raise ValueError("invalid saved head")
      params[key]["kernel"] = arrays[key]
      expected.append(np.asarray(sample["hidden"])[0 if h == 0 else 1] @ arrays[key])
    heads = jax.device_get(runtime._forward(params, *inputs))
    error = max(float(np.max(np.abs(np.asarray(head[0, -1]) - expected[h]))) for h, head in enumerate(heads))
    same = all(int(np.argmax(head[0, -1])) == int(np.argmax(expected[h])) for h, head in enumerate(heads))
    if error > 2e-4 or not same or digest(params, manifest["head_keys"]) != backbone_sha:
      raise ValueError("saved adapter/full-model equivalence failed")
    checks.append({"adapter": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
      "maximum_logit_error": error, "all_heads_argmax_equal": same, "backbone_unchanged": True,
      "actual_full_model_prediction": [int(np.argmax(h[0, -1])) for h in heads]})
  if digest(original) != baseline_sha:
    raise ValueError("original params mutated")
  result = {"schema": "katacr.temporal_adapter_verification/v1", "phone_used": False,
    "source_checkpoint": str(Path("/Users/leyanwang/tools/KataCR-mac-checkpoints") / shadow.DEFAULT_POLICY_RELATIVE / "003"),
    "original_params_sha256": baseline_sha, "unchanged_backbone_sha256": backbone_sha,
    "sample": {k: sample[k] for k in ("episode", "anchor", "stride", "span", "target")},
    "checks": checks, "original_params_unchanged": True,
    "limitation": "One real final-test input verifies serialization/integration, not overall model quality."}
  with args.output.open("x") as output:
    output.write(json.dumps(result, indent=2))
  print(json.dumps(result), flush=True)


if __name__ == "__main__":
  main()
