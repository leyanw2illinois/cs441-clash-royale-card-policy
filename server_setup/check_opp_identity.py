"""StARformerOpp with base weights merged (opp_* zero) must reproduce the base model exactly,
with and without non-zero opponent features.  Usage: check_opp_identity.py CKPT_DIR EPOCH"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "katacr-reproduction/KataCR")); sys.path.insert(0, str(Path(__file__).resolve().parent))
import jax
import numpy as np
import orbax.checkpoint as ocp
from katacr.policy.offline.starformer import StARConfig, StARformer
from katacr.utils.ckpt_manager import CheckpointManager
from starformer_opp import StARformerOpp
from starformer_attr import merge_params
from opp_features import F_TOTAL

d, ep = sys.argv[1], int(sys.argv[2])
mgr = CheckpointManager(d)
cfg = ocp.CheckpointManager.restore(mgr, ep, args=ocp.args.Composite(config=ocp.args.JsonRestore()))["config"]
B, L = 2, 50
rng = np.random.default_rng(0)
s = {"arena": rng.integers(0, 3, (B, L, 32, 18, cfg.get("n_bar_size", 192) * 2 + 2)).astype(np.int32),
     "arena_mask": rng.random((B, L, 32, 18)) < 0.05, "cards": rng.integers(0, 11, (B, L, 5)).astype(np.int32),
     "elixir": rng.integers(0, 11, (B, L)).astype(np.int32)}
a = {"select": rng.integers(0, 5, (B, L)).astype(np.int32), "pos": rng.integers(0, 18, (B, L, 2)).astype(np.int32)}
r = np.full((B, L), 3.0, np.float32); t = rng.integers(0, 299, (B, L)).astype(np.int32)
base = StARformer(StARConfig(**cfg))
v = base.init(jax.random.PRNGKey(0), s, a, r, t, train=False)
dev = jax.sharding.SingleDeviceSharding(jax.devices()[0])
abstract = jax.tree_util.tree_map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=dev), {"params": v["params"]})
params = ocp.CheckpointManager.restore(mgr, ep, args=ocp.args.Composite(variables=ocp.args.StandardRestore(abstract)))["variables"]["params"]
out_b = base.apply({"params": params}, s, a, r, t, train=False)
opp_m = StARformerOpp(StARConfig(**cfg))
s2 = dict(s, opp=rng.random((B, L, F_TOTAL)).astype(np.float32) * 5)
vo = opp_m.init(jax.random.PRNGKey(1), s2, a, r, t, train=False)
merged, added = merge_params(vo["params"], params)
out_o = opp_m.apply({"params": merged}, s2, a, r, t, train=False)
out_o0 = opp_m.apply({"params": merged}, s, a, r, t, train=False)
diff = max(float(np.abs(np.asarray(x) - np.asarray(y)).max()) for x, y in zip(out_b, out_o))
diff0 = max(float(np.abs(np.asarray(x) - np.asarray(y)).max()) for x, y in zip(out_b, out_o0))
print(json.dumps({"new_modules": added, "max_abs_diff_with_opp": diff, "max_abs_diff_no_opp": diff0}))
