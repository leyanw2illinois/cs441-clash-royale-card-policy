"""flt (2026-12-09) FirstLight inference cost.  NEW file; reads fl_adapter/ only.

  profile: python flt_bench.py profile FL_CKPT OUT_DIR SEED DEVICE   one v1 game (fl_exhibition.main, pre_v3 vs FL, Hog 2.6
           mirror, FL_FIX from env) with per-stage timers on the FL side; saves the first 400 tensorized FL batches to
           OUT_DIR/batches.pt (for 'batch').  Writes OUT_DIR/profile.json.
  batch:   python flt_bench.py batch FL_CKPT OUT_DIR DEVICE SIZES     model.act on padded concatenations of the saved batches
"""
import json, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
FLA = HERE.parent / "fl_adapter"
sys.path.insert(0, str(FLA))
import torch


def profile(ckpt, out, seed, dev):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    import fl_exhibition as FX
    from native_runner.contracts import ObservationV1
    from native_runner.training.v4 import policy_session as PSm
    from native_runner.training.v4.tensorizer import UniversalObservationTensorizerV4 as TZ
    from native_runner.training.v4.model import UniversalCardPolicyV4 as M
    T = {}
    N = {}
    saved = []

    def wrap(obj, name, key, keep=None):
        f = getattr(obj, name)

        def g(*a, **k):
            t0 = time.perf_counter()
            r = f(*a, **k)
            if dev.startswith("cuda") and key == "model_act" and not torch.cuda.is_current_stream_capturing():
                torch.cuda.synchronize()
            T[key] = T.get(key, 0.0) + time.perf_counter() - t0
            N[key] = N.get(key, 0) + 1
            if keep is not None:
                keep(r)
            return r
        setattr(obj, name, g)

    wrap(FX.FLSeat, "observation", "fl_observation")
    wrap(FX.FLSeat, "to_crforge", "fl_to_crforge")
    wrap(ObservationV1, "to_dict", "obs_to_dict")
    fm = ObservationV1.from_mapping.__func__

    def from_mapping(cls, m):
        t0 = time.perf_counter(); r = fm(cls, m)
        T["obs_from_mapping"] = T.get("obs_from_mapping", 0.0) + time.perf_counter() - t0
        N["obs_from_mapping"] = N.get("obs_from_mapping", 0) + 1
        return r
    ObservationV1.from_mapping = classmethod(from_mapping)
    wrap(TZ, "tensorize", "tensorize", keep=lambda r: saved.append(r) if len(saved) < 400 else None)
    wrap(TZ, "record_action", "record_action")
    wrap(M, "act", "model_act")
    wrap(PSm, "decode_action_sequence_v4", "decode")
    wrap(PSm.PolicySessionV4, "decide", "session_decide")
    wrap(FX.PolicyService, "handle", "rpc_handle")
    LP = FX.load_policy_v4
    FX.load_policy_v4 = lambda c, device: LP(c, device=dev)
    PS = FX.PolicyService
    FX.PolicyService = lambda loaded, device, sample: PS(loaded, device=dev, sample=sample)
    t0 = time.perf_counter()
    FX.main(ckpt, str(out), 0, 1, seed)
    wall = time.perf_counter() - t0
    n_act = N.get("session_decide", 0)
    rep = {"device": dev, "wall_s": round(wall, 1), "acts": n_act,
           "per_act_ms": {k: round(1000 * v / max(n_act, 1), 2) for k, v in sorted(T.items())},
           "calls": N, "total_s": {k: round(v, 2) for k, v in T.items()}}
    if dev.startswith("cuda"):
        rep["cuda_max_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
        rep["cuda_max_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20)
    torch.save(saved, out / "batches.pt")
    (out / "profile.json").write_text(json.dumps(rep, indent=1))
    print("PROFILE", json.dumps(rep), flush=True)


def batch(ckpt, out, dev, sizes):
    from native_runner.training.v4.policy_session import load_policy_v4
    from native_runner.training.v4.tensors import concatenate_padded_tensor_records
    torch.set_num_threads(1)
    L = load_policy_v4(ckpt, device=dev)
    m = L.model
    saved = torch.load(Path(out) / "batches.pt", weights_only=False)
    res = {}
    for B in sizes:
        reps = max(3, min(30, 600 // B))
        tc = tm = 0.0
        for r in range(reps + 1):
            idx = [(r * B + i) % len(saved) for i in range(B)]
            t0 = time.perf_counter()
            hb = concatenate_padded_tensor_records(tuple(saved[i] for i in idx))
            mb = hb.to_model_input(dev)
            st = m.initial_state(B, device=dev)
            es = torch.zeros(B, dtype=torch.bool, device=dev)
            t1 = time.perf_counter()
            with torch.inference_mode():
                o = m.act(mb, st, episode_start=es, validate=False)
                a = o.actions.gate.cpu() if hasattr(o.actions, "gate") else None
            if dev.startswith("cuda"):
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            if r:
                tc += t1 - t0; tm += t2 - t1
        res[B] = {"collate_ms_per_call": round(1000 * tc / reps, 2), "act_ms_per_call": round(1000 * tm / reps, 2),
                  "act_ms_per_decision": round(1000 * tm / reps / B, 3), "collate_ms_per_decision": round(1000 * tc / reps / B, 3)}
        print("BATCH", dev, B, res[B], flush=True)
    if dev.startswith("cuda"):
        res["cuda_max_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20)
    (Path(out) / ("batch_%s.json" % dev.replace(":", ""))).write_text(json.dumps(res, indent=1))
    print("BATCH_DONE", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "profile":
        profile(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
    else:
        batch(sys.argv[2], sys.argv[3], sys.argv[4], [int(x) for x in sys.argv[5].split(",")])
