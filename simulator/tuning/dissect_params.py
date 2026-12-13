"""dissect (2026-12-11): exact parameter counts from the weights, by top-level module and one level below."""
import json, sys, torch
from collections import OrderedDict
from pathlib import Path
KR = Path.home() / "katacr-reproduction"
FLC = KR / "third_party" / "FirstLight_CR" / "checkpoints"
P = OrderedDict([("fl_general", FLC / "General" / "checkpoint-step-00000460.pt"),
     ("fl_spec2", FLC / "2_6hog_expert" / "hog26-specialist2.pt"),
     ("everlight", KR / "third_party" / "fl_everlight" / "v15-general-il100-kl5e-2-v80.pt"),
     ("fl_il", FLC / "IL" / "checkpoint-step-00029396.pt"),
     ("xi_r1", KR / "event_policy" / "out" / "xi_r1.pt"),
     ("timing_t_pre_bin_kin_init", KR / "event_policy" / "out" / "t_pre_bin_kin_init.pt")])
OUT = Path("out/dissect")
res = OrderedDict()
lines = []
def say(*a):
    s = " ".join(str(x) for x in a)
    lines.append(s)
for name, p in P.items():
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict") or ck.get("state")
    cfg = (ck.get("contract") or {}).get("model_config") if "contract" in ck else ck.get("args")
    tens = [(k, v) for k, v in sd.items() if torch.is_tensor(v)]
    tot = sum(v.numel() for k, v in tens if v.is_floating_point())
    nonf = sum(v.numel() for k, v in tens if not v.is_floating_point())
    l1, l2 = OrderedDict(), OrderedDict()
    for k, v in tens:
        if not v.is_floating_point():
            continue
        parts = k.split(".")
        a = parts[0]
        b = ".".join(parts[:2]) if len(parts) > 2 else a
        l1[a] = l1.get(a, 0) + v.numel()
        l2[b] = l2.get(b, 0) + v.numel()
    big = sorted([(k, list(v.shape), v.numel()) for k, v in tens], key=lambda t: -t[2])[:25]
    res[name] = dict(path=str(p), total_float_params=tot, nonfloat_buffer_elems=nonf, n_tensors=len(tens),
                     by_module=l1, by_submodule=l2, largest=big,
                     config={k: (v if isinstance(v, (int, float, str, bool, type(None), list)) else str(v)) for k, v in (cfg or {}).items()},
                     stage=ck.get("training_stage"), step=ck.get("update_step"))
    say("==", name, "total float params %d (%.2fM), non-float buffers %d, tensors %d" % (tot, tot / 1e6, nonf, len(tens)))
    say("  stage", ck.get("training_stage"), "step", ck.get("update_step"))
    say("  config", json.dumps(res[name]["config"], default=str)[:3000])
    for a, n in l1.items():
        say("  %-40s %10d  %5.1f%%" % (a, n, 100 * n / tot))
    for b, n in l2.items():
        if n / tot >= 0.02 and b not in l1:
            say("    %-46s %10d  %5.1f%%" % (b, n, 100 * n / tot))
    say("  largest tensors:")
    for k, s, n in big[:15]:
        say("    %-60s %-18s %d" % (k, s, n))
(OUT / "params.json").write_text(json.dumps(res, indent=1, default=str))
(OUT / "params_raw.txt").write_text("\n".join(lines) + "\n")
print("ok", len(lines))
