import json, sys
from pathlib import Path
import compare as C
O = Path(__file__).resolve().parent / "out"
runs = sys.argv[1].split(",")
ref = sys.argv[2] if len(sys.argv) > 2 else "pre_v3_zeroshot"
pc = lambda v: "%.1f" % (100 * v)
for n in runs:
  if not (O / (n + "_zeroshot.json")).exists():
    print(n, "MISSING"); continue
  cv = json.loads((O / (n + "_curve.json")).read_text()); r = json.loads((O / (n + "_zeroshot.json")).read_text())
  row = [x for x in cv["curve"] if x["step"] == cv["best_step"]][0]; last = cv["curve"][-1]
  dv = " ".join(pc(r[m]["mean"]) + "[" + pc(r[m]["lo"]) + "," + pc(r[m]["hi"]) + "]" for m in ("card_top1", "pos_within1_given_card", "card_and_within1"))
  c = C.compare(n + "_zeroshot", ref)
  df = " ".join(m[:4] + ":" + "%+.1f[%+.1f,%+.1f]p%.3f" % (100 * c[m][2], 100 * c[m][3], 100 * c[m][4], c[m][5]) for m in ("card_top1", "pos_within1_given_card", "card_and_within1"))
  print(n, "sel", cv["best_step"], "/", last["step"], "HO coch", row.get("hf.npz"), "FL", (row.get("fl_hf.npz") or row.get("fl2_hf.npz")), "| dev", dv, "| vs", ref, df)
