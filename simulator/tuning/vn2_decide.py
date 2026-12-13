"""vn2 (2026-12-10) step 4: pick the leaf (lowest validation-split MSE on FL 60-180 s among vn2_mlp / vn2_v2 /
vn2_v2f; the report split is not used for the choice), apply its go flag; writes out/vn2/leaf.txt, GO or NO_GO."""
import json
from pathlib import Path

O = Path(__file__).resolve().parent / "out" / "vn2"
R = {}
for f in sorted(O.glob("vn2_*_report.json")):
    if "smk" in f.name:
        continue
    j = json.loads(f.read_text())
    R[f.name[:-12]] = j
best = min(R, key=lambda k: R[k]["val_fl_60_180_mse"])
j = R[best]
L = ["decision: " + ", ".join("%s val FL 60-180 MSE %.3f go %s" % (k, v["val_fl_60_180_mse"], v["go"]) for k, v in R.items()),
     "chosen leaf %s -> %s" % (best, "GO" if j["go"] else "NO-GO")]
(O / "leaf.txt").write_text(j["out"] + "\n")
(O / ("GO" if j["go"] else "NO_GO")).write_text(best + "\n")
with open(O / "summary_a2.txt", "a") as f:
    f.write("\n".join(L) + "\n")
with open(O.parent / "vn" / "summary_a.txt", "a") as f:
    f.write("vn2 rerun (diagnosis, sanity model, vn2 nets): see out/vn2/diag.txt and out/vn2/summary_a2.txt; " + L[-1] + "\n")
print("\n".join(L))
