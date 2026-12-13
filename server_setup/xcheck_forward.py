"""Cross-machine check of a downloaded policy checkpoint: fixed seeded inputs -> forward -> digests.

Run the same command on the server and on the Mac; the argmax digest must match exactly and the
probability fingerprint (rounded to 3 decimals) should match.
Usage: xcheck_forward.py KATACR_SOURCE CKPT_DIR EPOCH
"""
import hashlib
import json
import sys

src, ckpt, epoch = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.path.insert(0, src)
import jax  # noqa: E402
import numpy as np  # noqa: E402
import orbax.checkpoint as ocp  # noqa: E402
from katacr.policy.offline.starformer import StARConfig, StARformer  # noqa: E402
from katacr.utils.ckpt_manager import CheckpointManager  # noqa: E402

mgr = CheckpointManager(ckpt)
cfg = ocp.CheckpointManager.restore(mgr, epoch, args=ocp.args.Composite(config=ocp.args.JsonRestore()))["config"]
B, L = 4, 50
rng = np.random.default_rng(20261109)
nbar = int(np.prod(cfg.get("bar_size", (24, 8)))) if "bar_size" in cfg else 192
arena = np.zeros((B, L, 32, 18, 2 + 2 * nbar), np.int32)
mask = rng.random((B, L, 32, 18)) < 0.04
arena[..., 0] = np.where(mask, rng.integers(1, min(cfg["n_unit"], 150), (B, L, 32, 18)), 0)
arena[..., 1] = np.where(mask, rng.integers(0, 2, (B, L, 32, 18)), 0)
arena[..., 2:] = np.where(mask[..., None], rng.integers(0, 256, (B, L, 32, 18, 2 * nbar)), 0)
s = {"arena": arena, "arena_mask": mask, "cards": rng.integers(0, cfg["n_cards"], (B, L, 5)).astype(np.int32),
     "elixir": rng.integers(0, 11, (B, L)).astype(np.int32)}
a = {"select": rng.integers(0, 5, (B, L)).astype(np.int32), "pos": rng.integers(0, 18, (B, L, 2)).astype(np.int32)}
r = np.full((B, L), 3.0, np.float32)
t = np.sort(rng.integers(0, 299, (B, L)), 1).astype(np.int32)
model = StARformer(StARConfig(**cfg))
v = model.init(jax.random.PRNGKey(0), s, a, r, t, train=False)
dev = jax.sharding.SingleDeviceSharding(jax.devices()[0])
abstract = jax.tree_util.tree_map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=dev), {"params": v["params"]})
params = ocp.CheckpointManager.restore(mgr, epoch, args=ocp.args.Composite(variables=ocp.args.StandardRestore(abstract)))
params = params["variables"]["params"]
outs = [np.asarray(o, np.float64) for o in model.apply({"params": params}, s, a, r, t, train=False)]
soft = lambda z: (lambda e: e / e.sum(-1, keepdims=True))(np.exp(z - z.max(-1, keepdims=True)))
arg = [o.argmax(-1).tolist() for o in outs]
fp = [np.round(soft(o), 3).tolist() for o in outs]
print(json.dumps({"shapes": [list(o.shape) for o in outs], "finite": bool(all(np.isfinite(o).all() for o in outs)),
                  "argmax_digest": hashlib.sha256(json.dumps(arg).encode()).hexdigest()[:16],
                  "prob_fingerprint": hashlib.sha256(json.dumps(fp).encode()).hexdigest()[:16],
                  "max_prob_sum": round(float(sum(soft(o).max(-1).sum() for o in outs)), 4)}))
