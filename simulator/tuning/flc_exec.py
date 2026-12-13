"""flc (2026-12-10): run flt_gate.py / bsd2_gate.py / flt_run.py / bsd_run.py UNCHANGED on disk, except that the LEARNER
(seat of --card) uses the timing checkpoint FLC_TIMING (path or event_policy/out name) and the play threshold FLC_TAU
(environment).  The opponent of the mirror (--card1 pre_v3) keeps the original timing model and tau, so the mirror stays
"candidate vs pre_v3 as before".  Sub-scripts launched by the gates are routed through this wrapper too.
  FLC_TIMING=flc_t_s05 FLC_TAU=0.08 python flc_exec.py flt_gate.py ARGS...
"""
import os
import re
import sys
from pathlib import Path

tgt = Path(sys.argv[1]).resolve()
src = tgt.read_text()
src = re.sub(r'str\(HERE / "(bsd_run|flt_run|bsd2_gate)\.py"\)', r'str(HERE / "flc_exec.py"), str(HERE / "\1.py")', src)
if tgt.name in ("bsd_run.py", "flt_run.py"):
    imp = "from ck_run_cfg import resolve, TIMING"
    a1, a2 = "BSBatchPolicy(resolve(a.card), TIMING,", '{"name": a.name, "tau": a.tau,'
    assert src.count(imp) == 1 and src.count(a1) == 1 and src.count(a2) == 1, "unexpected source in " + str(tgt)
    t = os.environ.get("FLC_TIMING", "")
    if t and "/" not in t and not t.endswith(".pt"):
        t = str(Path.home() / "katacr-reproduction" / "event_policy" / "out" / (t + ".pt"))
    assert not t or Path(t).is_file(), t
    tau = os.environ.get("FLC_TAU", "")
    i = src.index(imp)
    j = src.index("\n", i)
    src = (src[:j + 1] + "_FLC_T = Path(%r) if %r else TIMING\n" % (t, t)
           + "_FLC_TAU = (lambda x: float(%r)) if %r else (lambda x: x)\n" % (tau, tau) + src[j + 1:])
    src = src.replace(a1, "BSBatchPolicy(resolve(a.card), _FLC_T,").replace(a2, '{"name": a.name, "tau": _FLC_TAU(a.tau),')
    print("flc_exec: learner timing", t or "original", "tau", tau or "original", flush=True)
sys.argv = [str(tgt)] + sys.argv[2:]
sys.path.insert(0, str(tgt.parent))
exec(compile(src, str(tgt), "exec"), {"__name__": "__main__", "__file__": str(tgt)})
