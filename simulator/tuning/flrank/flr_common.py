"""flrank (2026-12-11): shared constants for the FirstLight round-robin (NEW file; imports nothing from any FL tree).

Policies (argmax, as in every FL run of ours):
  general   : FirstLight_CR checkpoints/General/checkpoint-step-00000460.pt, adapter v1 fl_seat2:FLSeat2,
              fixes mult,pend,events,cards,phase (flt_run.V1_FIX)
  spec2     : FirstLight_CR checkpoints/2_6hog_expert/hog26-specialist2.pt, same adapter / fixes
  everlight : FirstLight_CR_yes_delay tree, fl_everlight/v15-general-il100-kl5e-2-v80.pt, adapter fl_seat_ev:FLSeatEv,
              its default fixes mult,events,cards,phase, jitter 3 (FL_EV_JITTER unset), as fli_run / run_exh_ev.sh.
The two FL code trees both define the package native_runner, so a process can hold only one tree: every policy runs in
its own worker process (flr_worker.py) and the game process (flr_run.py) imports no FL code.
"""
import os
import sys
from pathlib import Path

KR = Path.home() / "katacr-reproduction"
TP = KR / "third_party"
TUN = KR / "sim" / "tuning"
FLA = KR / "sim" / "fl_adapter"
OUT = TUN / "out" / "flrank"
PY = str(KR / "envs" / "evt" / "bin" / "python")
V1_FIX = "mult,pend,events,cards,phase"
EV_FIX = "mult,events,cards,phase"
POL = {
    "general": {"root": TP / "FirstLight_CR", "ckpt": TP / "FirstLight_CR" / "checkpoints" / "General" / "checkpoint-step-00000460.pt",
                "adapter": "fl_seat2:FLSeat2", "fix": V1_FIX, "ev": False},
    "spec2": {"root": TP / "FirstLight_CR", "ckpt": TP / "FirstLight_CR" / "checkpoints" / "2_6hog_expert" / "hog26-specialist2.pt",
              "adapter": "fl_seat2:FLSeat2", "fix": V1_FIX, "ev": False},
    "everlight": {"root": TP / "FirstLight_CR_yes_delay", "ckpt": TP / "fl_everlight" / "v15-general-il100-kl5e-2-v80.pt",
                  "adapter": "fl_seat_ev:FLSeatEv", "fix": EV_FIX, "ev": True},
}
# assigned dev seeds per pair (coordinator, 2026-12-11)
PAIR_SEED0 = {("general", "spec2"): 299000, ("general", "everlight"): 299100, ("spec2", "everlight"): 299200}
SEED_LO, SEED_HI = 299000, 299299
DECK = ["HogRider", "Musketeer", "Cannon", "IceGolemite", "IceSpirits", "Skeletons", "Fireball", "Log"]  # bsd deck 0
FLAGS = [0] * 8                         # bsd deck 0 flags (plain), = flt / fli / exhibition setting
MAX_SECONDS = 400.0
FL_TICKS = 5


def episode_id(seed, seat):
    return "flr-%d-%d" % (seed, seat)


def setup_tree(name):
    """Environment and sys.path for policy `name` (the selected tree first, as fli_run.py does)."""
    P = POL[name]
    os.environ["FL_ROOT"] = str(P["root"])
    for k in ("FL_FIX", "FL_EV_JITTER", "FL_SAMPLE", "FL_FORMS", "FL_DIAG"):
        os.environ.pop(k, None)
    if P["ev"]:
        os.environ["FL_BRANCH"] = "everlight"
    else:
        os.environ.pop("FL_BRANCH", None)
    for p_ in (str(TP / "fl_pylib"), str(P["root"]), str(TUN)):
        while p_ in sys.path:
            sys.path.remove(p_)
        sys.path.insert(0, p_)
    if str(FLA) not in sys.path:            # appended, as flt_fl.py does
        sys.path.append(str(FLA))
    # order now: sim/tuning, FL tree, fl_pylib, ..., sim/fl_adapter


def check_tree(name):
    P = POL[name]
    import native_runner
    f = Path(native_runner.__file__).resolve()
    assert f.is_relative_to(P["root"].resolve()), (name, str(f))
    if P["ev"]:
        from fl_seat_ev import check_code_tree
        check_code_tree()
    return str(f)
