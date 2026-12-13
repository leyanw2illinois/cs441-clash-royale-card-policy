"""anat: compact printer for out/anat/logs_<group>.json.  python anat_show.py GROUP KEYPATH [KEYPATH ...]
KEYPATH like us.card_share or fl.placement.hog-rider.top ; 'both:card_share' prints us and fl side by side."""
import json
import sys
from pathlib import Path

R = json.load(open(Path(__file__).resolve().parent / "out" / "anat" / ("logs_%s.json" % sys.argv[1])))


def get(o, path):
    for k in path.split("."):
        o = o[k]
    return o


def fmt(v):
    if isinstance(v, float):
        return "%.3g" % v
    if isinstance(v, list):
        return "[" + " ".join(fmt(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + " ".join("%s:%s" % (k, fmt(x)) for k, x in v.items()) + "}"
    return str(v)


for p in sys.argv[2:]:
    if p.startswith("both:"):
        q = p[5:]
        print(q, "| us", fmt(get(R["us"], q)), "| fl", fmt(get(R["fl"], q)))
    else:
        print(p, fmt(get(R, p)))
