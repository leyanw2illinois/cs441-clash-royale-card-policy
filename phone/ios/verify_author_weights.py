"""Read original CUDA checkpoint onto CPU; compare every portable parameter."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir
    assert not (out/'weight_identity.json').exists()
    os.environ.update(JAX_PLATFORMS='cpu', MPLCONFIGDIR='/private/tmp/katacr-author-mpl')
    def deny(*a, **k):
        raise OSError('offline weight identity audit denies network/device access')
    socket.socket.connect = deny
    socket.create_connection = deny
    socket.getaddrinfo = deny
    from offline_bbd_runtime import load_shadow
    shadow = load_shadow(out)
    shadow._load_target_checkout(shadow.DEFAULT_SOURCE_ROOT)
    import jax
    import numpy as np
    import orbax.checkpoint as ocp
    runtime = shadow.PolicyRuntime(shadow.DEFAULT_CHECKPOINT_ROOT/shadow.DEFAULT_POLICY_RELATIVE, 3, 3.)
    # Override CUDA placement at restore, not metadata or tensor values on disk.
    cpu = jax.sharding.SingleDeviceSharding(jax.devices('cpu')[0])
    target = {'params':jax.tree_util.tree_map(lambda a:jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=cpu), runtime.train_state.params)}
    original_path = shadow.DEFAULT_SOURCE_ROOT/'logs'/shadow.DEFAULT_POLICY_RELATIVE/'003'/'variables'
    original = ocp.StandardCheckpointer().restore(str(original_path), args=ocp.args.StandardRestore(item=target))['params']
    a = jax.tree_util.tree_flatten_with_path(original)[0]
    b = jax.tree_util.tree_flatten_with_path(runtime.train_state.params)[0]
    assert len(a) == len(b)
    errors, hashes, count = [], [hashlib.sha256(), hashlib.sha256()], 0
    for (ka,va),(kb,vb) in zip(a,b):
        va,vb = np.asarray(va),np.asarray(vb)
        if str(ka)!=str(kb) or va.dtype!=vb.dtype or not np.array_equal(va,vb): errors.append(str(ka))
        for digest,key,value in zip(hashes,(ka,kb),(va,vb)):
            digest.update(str(key).encode());digest.update(str(value.shape).encode());digest.update(value.dtype.str.encode());digest.update(value.tobytes())
        count += va.size
    result = {'offline_only':True,'original_checkpoint':str(original_path),'portable_checkpoint':str(shadow.DEFAULT_CHECKPOINT_ROOT/shadow.DEFAULT_POLICY_RELATIVE),'leaves':len(a),'parameters':count,'all_values_bitwise_equal':not errors,'mismatched_leaves':errors,'original_parameter_sha256':hashes[0].hexdigest(),'portable_parameter_sha256':hashes[1].hexdigest()}
    (out/'weight_identity.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
    return 0 if not errors else 2


if __name__ == '__main__':
    raise SystemExit(main())
