"""dissect (2026-12-11): gate margin at FL's play states, and per-group P(act) drop there; FL game results of the probe run."""
import json, numpy as np
from pathlib import Path
O = Path("out/dissect")
rows = [json.loads(l) for l in open(O / "probe_rows.jsonl")]
L = []
pl = [r for r in rows if r["v"]["full"]["gate"] == 1]
wt = [r for r in rows if r["v"]["full"]["gate"] == 0]
pa = np.array([r["v"]["full"]["p_act"] for r in pl])
pw = np.array([r["v"]["full"]["p_act"] for r in wt])
L.append("full-observation P(act) at FL play states: n %d, quartiles %s, share in [0.5,0.6) %.3f, [0.6,0.8) %.3f, >=0.8 %.3f" % (
    len(pa), np.round(np.percentile(pa, [0, 25, 50, 75, 100]), 3).tolist(), np.mean((pa >= .5) & (pa < .6)), np.mean((pa >= .6) & (pa < .8)), np.mean(pa >= .8)))
L.append("full-observation P(act) at FL wait states: n %d, quartiles %s, share >= 0.4 %.3f" % (
    len(pw), np.round(np.percentile(pw, [0, 25, 50, 75, 100]), 3).tolist(), np.mean(pw >= .4)))
L.append("play states, per group: mean P(act) full -> blanked, share with P(act) blanked < 0.3 (a clear wait), mean P(act) change at the play->wait flips")
for g in [k for k in rows[0]["v"] if k != "full"]:
    b = np.array([r["v"][g]["p_act"] for r in pl])
    fl = b < 0.5
    L.append("  %-12s %.3f -> %.3f   clear-wait %.3f   flips %.3f, P(act) at flips %.3f -> %.3f" % (
        g, pa.mean(), b.mean(), np.mean(b < 0.3), fl.mean(), pa[fl].mean() if fl.any() else float("nan"), b[fl].mean() if fl.any() else float("nan")))
hi = pa >= 0.7
L.append("play states with full P(act) >= 0.7 (n %d): play->wait share per group: " % hi.sum() + ", ".join(
    "%s %.3f" % (g, np.mean(np.array([r["v"][g]["p_act"] for r in pl])[hi] < 0.5)) for g in rows[0]["v"] if g != "full"))
gm = [json.loads(l) for l in open(O / "games" / "dprobe__fl" / "games.jsonl")]
w = [x["winner"] for x in gm]
L.append("probe games (FL General vs xi_r1, seeds 298000-298019): n %d, winner counts %s, mean plays FL %.1f, xi_r1 %.1f, mean t_end %.1f" % (
    len(gm), {k: w.count(k) for k in set(w)}, np.mean([len(x["opp_plays"]) if isinstance(x["opp_plays"], list) else x["opp_plays"] for x in gm]), np.mean([len(x["plays"]) if isinstance(x["plays"], list) else x["plays"] for x in gm]), np.mean([x["t_end"] for x in gm])))
(O / "probe_extra.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))
