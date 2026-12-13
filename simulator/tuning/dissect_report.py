"""dissect (2026-12-11): summarise probe_rows.jsonl -> probe_summary.txt / probe_summary.json."""
import json, math, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
OUT = Path("out/dissect")
src = OUT / (sys.argv[1] if len(sys.argv) > 1 else "probe_rows.jsonl")
tag = sys.argv[2] if len(sys.argv) > 2 else "probe_summary"
rows = [json.loads(l) for l in open(src)]
G = [g for g in rows[0]["v"] if g != "full"]
W = 18
def xy(c):
    return (c % W, c // W)
def shift(a, b):
    (x0, y0), (x1, y1) = xy(a), xy(b)
    return math.hypot(x1 - x0, y1 - y0)
def ci95(v):
    v = np.asarray(v, float)
    if len(v) < 2:
        return float("nan")
    return 1.96 * v.std(ddof=1) / math.sqrt(len(v))
res = {}
L = []
fm = Counter(str(r["full_matches_real"]) for r in rows)
n_play = sum(1 for r in rows if r["v"]["full"]["gate"] == 1)
L.append("FL General input-blanking probe: %d states (%d where FL plays a card, %d waits), source %s" % (len(rows), n_play, len(rows) - n_play, src.name))
L.append("copy-based full variant reproduces the real FL action: %s" % dict(fm))
L.append("real play flag vs full-variant gate agree: %d/%d" % (sum((r["v"]["full"]["gate"] == 1) == r["real_play"] for r in rows), len(rows)))
ticks = np.array([r["tick"] for r in rows])
L.append("game ticks of probed states: quartiles %s (20 ticks/s)" % np.percentile(ticks, [0, 25, 50, 75, 100]).astype(int).tolist())
cnt = defaultdict(list)
for r in rows:
    for k, v in r["counts"].items():
        cnt[k].append(v)
    cnt["obs_entities"].append(r["n_entities"])
    cnt["obs_events"].append(r["n_events_obs"])
L.append("valid tokens per decision (mean / median / max): " + "; ".join("%s %.1f/%d/%d" % (k, np.mean(v), np.median(v), np.max(v)) for k, v in cnt.items()))
res["tokens"] = {k: {"mean": float(np.mean(v)), "median": float(np.median(v)), "max": int(np.max(v))} for k, v in cnt.items()}
hdr = "%-12s %-5s %5s %8s %8s %8s %8s %8s %9s %8s %8s %8s" % ("group", "orig", "n", "changed", "w->p", "p->w", "card", "cell", "shift_t", "TV", "KL", "|dPact|")
for split in ("all", "wait", "play"):
    L.append("")
    L.append("split: FL original action = %s" % split)
    L.append(hdr)
    for g in G:
        st = defaultdict(list)
        for r in rows:
            f, v = r["v"]["full"], r["v"][g]
            orig = "play" if f["gate"] == 1 else "wait"
            if split != "all" and orig != split:
                continue
            both = f["gate"] == 1 and v["gate"] == 1
            card = both and v["ci"] != f["ci"]
            cell = both and not card and v["cell"] != f["cell"]
            ch = (f["gate"] != v["gate"]) or (both and (card or cell or v["nmic"] != f["nmic"]))
            st["changed"].append(ch)
            st["w2p"].append(f["gate"] == 0 and v["gate"] == 1)
            st["p2w"].append(f["gate"] == 1 and v["gate"] == 0)
            if both:
                st["card"].append(card)
                if not card:
                    st["cell"].append(cell)
                    if f["cell"] >= 0 and v["cell"] >= 0:
                        st["shift"].append(shift(f["cell"], v["cell"]))
            if v["tv"] is not None:
                st["tv"].append(v["tv"])
                st["kl"].append(v["kl"])
            st["dg"].append(v["tv_gate"])
        n = len(st["changed"])
        if n == 0:
            continue
        m = lambda k: float(np.mean(st[k])) if st[k] else float("nan")
        d = {"n": n, "changed": m("changed"), "wait_to_play": m("w2p"), "play_to_wait": m("p2w"),
             "card_change_given_both_play": m("card"), "n_both_play": len(st["card"]),
             "cell_change_given_same_card": m("cell"), "mean_cell_shift_tiles_same_card": m("shift"),
             "mean_tv": m("tv"), "mean_tv_ci95": ci95(st["tv"]), "mean_kl": m("kl"), "mean_abs_dp_act": m("dg"),
             "n_dist": len(st["tv"])}
        res.setdefault(split, {})[g] = d
        L.append("%-12s %-5s %5d %8.3f %8.3f %8.3f %8.3f %8.3f %9.2f %8.3f %8.3f %8.3f" % (
            g, split, n, d["changed"], d["wait_to_play"], d["play_to_wait"], d["card_change_given_both_play"],
            d["cell_change_given_same_card"], d["mean_cell_shift_tiles_same_card"], d["mean_tv"], d["mean_kl"], d["mean_abs_dp_act"]))
L.append("")
L.append("columns: changed = gate differs, or both play and (card, cell or micro-action count) differs; w->p / p->w as shares of ALL states in the split;")
L.append("card = share of both-play states with a different card; cell = share of both-play same-card states with a different cell; shift_t = mean cell shift in tiles over both-play same-card states;")
L.append("TV / KL(full||blanked) over the first micro action {wait} + {(card, cell)} at temperature 1; |dPact| = |P(act) full - P(act) blanked|.")
(OUT / (tag + ".txt")).write_text("\n".join(L) + "\n")
(OUT / (tag + ".json")).write_text(json.dumps(res, indent=1))
print("\n".join(L))
