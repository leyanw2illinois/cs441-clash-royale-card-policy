"""ft (2026-12-10): sim/fl_adapter/fl_exhibition.py with the card model and the play threshold as parameters
(environment FT_CARD = checkpoint name in event_policy/out, FT_TAU; optional FT_TIMING = timing checkpoint name).
Everything else (FirstLight seat, adapter switches, seeds, seat alternation, scoring, output) is fl_exhibition.py as is;
the source file on disk is not modified.   usage: same arguments as fl_exhibition.py (CKPT OUT G0 G1 SEED0).
"""
import os
import sys
from pathlib import Path

FLA = Path.home() / "katacr-reproduction" / "sim" / "fl_adapter"
tgt = FLA / "fl_exhibition.py"
src = tgt.read_text()
card = os.environ["FT_CARD"]
tau = float(os.environ["FT_TAU"])
a1, a2 = 'harness.WEIGHTS / "pre_v3.pt"', '"tau": 0.08'
assert src.count(a1) == 1 and src.count(a2) == 2, "fl_exhibition.py changed"
src = src.replace(a1, "harness.WEIGHTS / %r" % (card + ".pt")).replace(a2, '"tau": %r' % tau)
if os.environ.get("FT_TIMING"):
    b = 'harness.WEIGHTS / "t_pre_bin_kin_init.pt"'
    assert src.count(b) == 1
    src = src.replace(b, "harness.WEIGHTS / %r" % (os.environ["FT_TIMING"] + ".pt"))
sys.argv = [str(tgt)] + sys.argv[1:]
sys.path.insert(0, str(FLA))
exec(compile(src, str(tgt), "exec"), {"__name__": "__main__", "__file__": str(tgt)})
