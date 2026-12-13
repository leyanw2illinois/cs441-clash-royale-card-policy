"""dg (2026-12-10): run flt_gate.py / bsd2_gate.py / flt_run.py / bsd_run.py UNCHANGED on disk, with
  DG_TIMING  timing checkpoint of the LEARNER (path or event_policy/out name; default: the original t_pre_bin_kin_init)
  DG_TAU     play threshold of the LEARNER (default: the script's --tau)
  DG_SEATS   "0" / "1" / "01": flt_run.py only - attach the FirstLight shadow (dg_fl.DGBatch + dg_harness.py) to
             these seats (0 = our learner: DAgger labels; 1 = the real FL: validation)
The mirror opponent (--card1 pre_v3) keeps the original timing model and tau.  Sub-scripts launched by the gates are
routed through this wrapper too (so they inherit the environment).
  DG_TIMING dg_r1_time DG_TAU 0.08 python dg_exec.py flt_gate.py ARGS...
"""
import os
import re
import sys
from pathlib import Path

EPO = Path.home() / "katacr-reproduction" / "event_policy" / "out"
tgt = Path(sys.argv[1]).resolve()
src = tgt.read_text()
src = re.sub(r'str\(HERE / "(bsd_run|flt_run|bsd2_gate)\.py"\)', r'str(HERE / "dg_exec.py"), str(HERE / "\1.py")', src)
if tgt.name in ("bsd_run.py", "flt_run.py"):
    imp = "from ck_run_cfg import resolve, TIMING"
    a1, a2 = "BSBatchPolicy(resolve(a.card), TIMING,", '{"name": a.name, "tau": a.tau,'
    assert src.count(imp) == 1 and src.count(a1) == 1 and src.count(a2) == 1, "unexpected source in " + str(tgt)
    t = os.environ.get("DG_TIMING", "")
    if t and "/" not in t and not t.endswith(".pt"):
        t = str(EPO / (t + ".pt"))
    assert not t or Path(t).is_file(), t
    tau = os.environ.get("DG_TAU", "")
    i = src.index(imp)
    j = src.index("\n", i)
    src = (src[:j + 1] + "_DG_T = Path(%r) if %r else TIMING\n" % (t, t)
           + "_DG_TAU = (lambda x: float(%r)) if %r else (lambda x: x)\n" % (tau, tau) + src[j + 1:])
    src = src.replace(a1, "BSBatchPolicy(resolve(a.card), _DG_T,").replace(a2, '{"name": a.name, "tau": _DG_TAU(a.tau),')
    seats = os.environ.get("DG_SEATS", "")
    if seats and tgt.name == "flt_run.py":
        b = [("import flt_harness ", "import dg_harness as flt_harness "), ("flt_fl.FLBatch(", "__import__('dg_fl').DGBatch("),
             ("shadow=a.shadow,", "shadow=a.shadow, dg={'seats': %r}," % [int(c) for c in seats])]
        for x, y in b:
            assert src.count(x) == 1, x
            src = src.replace(x, y)
    print("dg_exec:", tgt.name, "learner timing", t or "original", "tau", tau or "original", "shadow seats", seats or "-",
          flush=True)
sys.argv = [str(tgt)] + sys.argv[2:]
sys.path.insert(0, str(tgt.parent))
exec(compile(src, str(tgt), "exec"), {"__name__": "__main__", "__file__": str(tgt)})
