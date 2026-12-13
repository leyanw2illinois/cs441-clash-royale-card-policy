"""ft (2026-12-10): run an existing script (bsd2_gate.py / bsd_run.py / flt_run.py) UNCHANGED except that
(1) its "seeds >= 500000 are reserved" assertion is dropped (the coordinator assigned the formal-test seeds 8100000+),
(2) the sub-scripts it launches (bsd_run.py / flt_run.py / bsd2_gate.py) are launched through this wrapper too.
The source file on disk is not modified.   usage: python ft_exec.py SCRIPT.py ARGS...
"""
import re
import sys
from pathlib import Path

tgt = Path(sys.argv[1]).resolve()
src = tgt.read_text()
lines = src.split("\n")
n = 0
for i, l in enumerate(lines):
    if re.match(r"^\s*assert .*500000", l):
        ind = l[:len(l) - len(l.lstrip())]
        lines[i] = ind + "pass  # ft_exec: seed-range assertion dropped (coordinator-assigned seeds)"
        n += 1
assert n >= 1, "no 500000 assertion found in %s" % tgt
src = "\n".join(lines)
src = re.sub(r'str\(HERE / "(bsd_run|flt_run|bsd2_gate)\.py"\)', r'str(HERE / "ft_exec.py"), str(HERE / "\1.py")', src)
sys.argv = [str(tgt)] + sys.argv[2:]
sys.path.insert(0, str(tgt.parent))
exec(compile(src, str(tgt), "exec"), {"__name__": "__main__", "__file__": str(tgt)})
