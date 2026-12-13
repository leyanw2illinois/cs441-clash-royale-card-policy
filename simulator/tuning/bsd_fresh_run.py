"""Coordinator-only wrapper (2026-12-08): runs bsd_run.py unchanged except that the reserved-seed guard is lifted, for the
pre-registered fresh-seed tests (seeds >= 500000 are reserved for exactly these).  Agents must keep using bsd_run.py."""
import pathlib
P = pathlib.Path(__file__).with_name("bsd_run.py")
src = P.read_text()
line = '  assert a.seed0 + a.games <= 500000, "seeds >= 500000 are reserved"\n'
assert src.count(line) == 1, "guard line not found exactly once"
exec(compile(src.replace(line, "  pass\n"), str(P), "exec"), {"__name__": "__main__", "__file__": str(P)})
