"""flrank (2026-12-11): summary of the replay checks (NEW file).  python flr_valsum.py -> out/flrank/validate_summary.txt/.json"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flr_common as C  # noqa: E402

SETS = [("validate_rr", "batch", "the round-robin runs themselves (padded multi-game FL calls), 4 lowest seeds per pair  vs  single-game in-process FLBatch, GPU"),
        ("validate_b1", "batch", "one FL call per game (b1) two-process run  vs  single-game in-process FLBatch, GPU"),
        ("validate", "batch", "padded 2-game FL calls (first pilot)  vs  single-game in-process FLBatch, GPU"),
        ("validate", "svc", "padded 2-game FL calls (first pilot)  vs  FL PolicyService, CPU (fl_exhibition sequence)")]
out, L = {}, []
for vd, eng, label in SETS:
    R = []
    for f in sorted((C.OUT / vd).glob("ref_*_s?_%s.json" % eng)):
        d = json.load(open(f))
        if d.get("device", "cuda" if eng == "batch" else "cpu") not in ("cuda", "cpu"):
            continue
        R.append(d)
    if not R:
        continue
    ok = [d for d in R if d["first_diff"] is None and d["same_end"]]
    by = {}
    for d in R:
        b = by.setdefault(d["pol"], [0, 0, 0, 0])
        b[0] += 1; b[1] += int(d["first_diff"] is None and d["same_end"]); b[2] += d["ticks_compared"]; b[3] += d["commands_equal"]
    L.append("== %s" % label)
    L.append("   seat-games identical through the game end: %d of %d; ticks compared %d; crforge commands equal %d of %d logged" % (
        len(ok), len(R), sum(d["ticks_compared"] for d in R), sum(d["commands_equal"] for d in R),
        sum(d["commands_logged"] for d in R)))
    for p, b in sorted(by.items()):
        L.append("   %-10s %d of %d seat-games identical, %d ticks, %d commands" % (p, b[1], b[0], b[2], b[3]))
    for d in R:
        if d["first_diff"] is not None or not d["same_end"]:
            L.append("   DIFF seed %d seat %d %s: first difference at tick %s (%.2f s) after %d equal commands: ref %s, logged %s" % (
                d["seed"], d["seat"], d["pol"], d["first_diff"]["tick"], d["first_diff"]["tick"] / 20, d["commands_equal"],
                d["first_diff"]["ref"], d["first_diff"]["logged"]))
    out[label] = {"n": len(R), "identical": len(ok), "rows": [{k: d[k] for k in ("seed", "seat", "pol", "ticks_compared",
                  "decisions", "commands_equal", "commands_logged", "first_diff", "same_end")} for d in R]}
(C.OUT / "validate_summary.txt").write_text("\n".join(L) + "\n")
json.dump(out, open(C.OUT / "validate_summary.json", "w"), indent=1)
print("\n".join(L))
