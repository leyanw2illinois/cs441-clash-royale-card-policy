import json, pickle, sys, os
import numpy as np
from pathlib import Path
FL = Path(__file__).resolve().parent
suf = sys.argv[1] if len(sys.argv) > 1 else ""
sys.path.insert(0, str(FL / "deploy"))
from predict import predict_curve
from common import load_battles, COURSE, FINAL_TEST_FILE
f = FL / "preds" / ("v2tcdeploy_60" + suf + ".pkl")
if not f.exists():
    f = FL / "preds" / ("v2tc_60" + suf + ".pkl")
ref = pickle.load(open(f, "rb"))["sets"]["T1"]
raw = [b for b in load_battles(COURSE) if b["source_file"] == FINAL_TEST_FILE]
mine = [dict(predict_curve(b))[60.0] for b in raw]
d = np.abs(np.array(mine) - np.array(ref["p"]))
print("deploy check vs", f.name, "max abs diff", float(d.max()), "n", len(mine), "curve0", predict_curve(raw[0])[:3])
