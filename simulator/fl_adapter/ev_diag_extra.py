"""2026-12-09 Everlight-only additions to diag_analyze.py.  usage: python ev_diag_extra.py RUN_DIR [RUN_DIR ...]
Delay bins chosen, decisions with a near-miss slot open (affordable only at bin >= 1), plays given late / dropped /
refused by crforge, decision-to-touch ticks, multi-play decisions, decisions showing own pending_actions."""
import json, sys, collections
from pathlib import Path


def run(d):
    d = Path(d)
    G = {}
    for l in open(d / "games.jsonl"):
        r = json.loads(l); G[r["g"]] = r
    R = [json.loads(l) for l in open(d / "diag.jsonl")]
    R = [r for r in R if r["g"] in G]
    n = len(R)
    P = [r for r in R if r["req"]]
    bins = collections.Counter(b for r in P for b in (r.get("bins") or []))
    near = sum(1 for r in R if any(v is not None and v > 0 for v in (r.get("afb") or {}).values()))
    near_act = [r for r in P if r.get("bins") and r["bins"][0] and r["bins"][0] > 0]
    lag = [r["sub"] - r["tick"] for r in P if r.get("sub") is not None]
    npa = sum(1 for r in R if r.get("npa"))
    ad = collections.Counter()
    for g in G.values():
        ad.update(g["fl"]["adapter"])
    print(f"== {d.name} (Everlight extras): decisions {n}, play decisions {len(P)}")
    print(f"  delay bins of planned plays: {dict(sorted(bins.items(), key=lambda x: str(x[0])))}")
    print(f"  decisions with a near-miss slot open {100 * near / max(1, n):.1f}%; plays planned at bin>=1 {len(near_act)}")
    if lag:
        lc = collections.Counter(lag)
        print(f"  decision->crforge touch ticks: mean {sum(lag) / len(lag):.2f} dist {dict(sorted(lc.items()))}")
    print(f"  decisions showing own pending_actions {100 * npa / max(1, n):.1f}%")
    print(f"  not accepted (dropped or refused): {sum(1 for r in P if not r.get('acc', False))} of {len(P)}")
    keys = ("near_open", "near_cached_mask", "near_no_mask", "cf_closed_affordable", "late_tick", "late_drop",
            "cf_refused", "multi_play_decisions", "touch_late_ticks", "obs_pending")
    print("  adapter: " + " ".join(f"{k} {ad.get(k, 0)}" for k in keys))


for a in sys.argv[1:]:
    run(a)
