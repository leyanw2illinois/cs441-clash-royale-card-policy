"""vn2 (2026-12-10): stage B report for out/vn2/b (vn_report_b.py with B redirected; writes out/vn/summary_b.txt)."""
from pathlib import Path

import vn_report_b as RB

RB.B = Path(__file__).resolve().parent / "out" / "vn2" / "b"

if __name__ == "__main__":
    RB.main()
