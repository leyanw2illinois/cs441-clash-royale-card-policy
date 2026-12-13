"""Everlight: inspect the checkpoint (weights_only) and try loading it with a given FirstLight code tree."""
import sys, torch, traceback
p = sys.argv[1]
try:
    ck = torch.load(p, map_location="cpu", weights_only=True)
    print("weights_only OK")
except Exception as e:
    print("weights_only FAIL", type(e).__name__, str(e)[:300])
    ck = None
if isinstance(ck, dict):
    for k, v in ck.items():
        if isinstance(v, dict):
            print("KEY", k, "dict", len(v), list(v)[:12])
        else:
            print("KEY", k, type(v).__name__, str(v)[:200])
if len(sys.argv) > 2 and sys.argv[2] == "load":
    from native_runner.training.v4.policy_session import load_policy_v4
    try:
        pol = load_policy_v4(p, device="cpu")
        print("LOAD OK", type(pol).__name__)
    except Exception as e:
        print("LOAD FAIL", type(e).__name__, str(e)[:600])
