import sys, torch
from pathlib import Path
KR = Path.home() / "katacr-reproduction"
FLC = KR / "third_party" / "FirstLight_CR" / "checkpoints"
P = {"fl_general": FLC / "General" / "checkpoint-step-00000460.pt",
     "fl_spec2": FLC / "2_6hog_expert" / "hog26-specialist2.pt",
     "fl_il": FLC / "IL" / "checkpoint-step-00029396.pt",
     "everlight": KR / "third_party" / "fl_everlight" / "v15-general-il100-kl5e-2-v80.pt",
     "xi_r1": KR / "event_policy" / "out" / "xi_r1.pt",
     "timing": KR / "event_policy" / "out" / "t_pre_bin_kin_init.pt"}
for k, p in P.items():
    print("==", k, p.exists())
    if not p.exists():
        continue
    ck = torch.load(p, map_location="cpu", weights_only=False)
    if isinstance(ck, dict):
        for kk, v in ck.items():
            d = type(v).__name__
            if isinstance(v, dict):
                d += " n=%d first=%s" % (len(v), list(v)[:4])
            elif isinstance(v, (int, float, str)):
                d += " " + str(v)[:60]
            print("  ", kk, d[:200])
