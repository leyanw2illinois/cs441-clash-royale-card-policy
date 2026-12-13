"""2026-12-08: summarise FL_DIAG logs.  usage: python diag_analyze.py RUN_DIR [RUN_DIR ...]
Action side: decisions, act rate, P(act) by elixir, requested vs executed (snap, mismatch, refused), Hog requests.
Observation side: mean match scalars (1 = elixir multiplier / 3, 4 = own elixir / 10, 14 = reserved / 10),
share of decisions taken with a play still waiting (pending), forced-ACT card preference while waiting."""
import json, sys, collections
from pathlib import Path

NAMES = {26000021: "hog", 26000014: "musk", 27000000: "cannon", 26000038: "golem", 26000030: "spirit",
         26000010: "skel", 28000000: "fireball", 28000011: "log"}


def run(d):
    d = Path(d)
    G = {json.loads(l)["g"]: json.loads(l) for l in open(d / "games.jsonl")} if (d / "games.jsonl").exists() else {}
    R = [json.loads(l) for l in open(d / "diag.jsonl")]
    R = [r for r in R if r["g"] in G]                      # finished games only
    n = len(R)
    if not n:
        print(d.name, "no finished games"); return
    acts = [r for r in R if r["req"]]
    full = [r for r in R if r["el"] - r["res"] >= 9.9]
    pend = [r for r in R if any(r["pend"]) or r["res"] > 0]
    req_cards = collections.Counter(NAMES.get(r["req"][0][0], r["req"][0][0]) for r in acts)
    # requested (model frame) vs executed (seat tile)
    snapped = mism = refused = 0
    hog_req = hog_bridge = hog_bridge_ok = 0
    own_req = 0
    for r in acts:
        owner = 1 - (r["g"] % 2)
        cid, sl, (nx, ny), off = r["req"][0]
        mx, my = (nx, ny) if owner == 0 else (17 - nx, 31 - ny)
        own_req += my <= 14
        ex = r["ex"]
        if ex is None:
            refused += 1; continue
        col, row = ex[1], ex[2]
        want = (17 - nx, ny) if owner == 0 else (nx, 31 - ny)
        if (col, row) != want:
            snapped += 1
        if ex[3] != cid:
            mism += 1
        if not r.get("acc", True):
            refused += 1
        if cid == 26000021:
            hog_req += 1
            if my >= 12:
                hog_bridge += 1
                hog_bridge_ok += (col, row) == want and r.get("acc", True)
    pa_by = collections.defaultdict(list)
    for r in R:
        if r.get("pa") is not None:
            pa_by[min(10, int(r["el"] - r["res"]))].append(r["pa"])
    fc = collections.Counter(NAMES.get(r["fc"][0], r["fc"][0]) for r in R if r.get("fc"))
    sc = lambda i, S: sum(r["sc"][i] for r in S if r.get("sc")) / max(1, sum(1 for r in S if r.get("sc")))
    mins = sum(G[g]["t_end"] for g in G) / 60
    print(f"== {d.name}: games {len(G)} decisions {n}  act rate {100 * len(acts) / n:.1f}%  plays/min(req) {len(acts) / mins:.1f}")
    print(f"  wait at full elixir: {100 * sum(not r['req'] for r in full) / max(1, len(full)):.1f}% of {len(full)} full-elixir decisions"
          f" ({100 * len(full) / n:.1f}% of decisions at full)")
    print(f"  P(act) mean by effective elixir: " + " ".join(f"{k}:{sum(v) / len(v):.2f}" for k, v in sorted(pa_by.items())))
    print(f"  requests: {dict(req_cards.most_common())}  own-half requested {100 * own_req / max(1, len(acts)):.0f}%")
    print(f"  executed != requested cell {snapped}, card mismatch {mism}, refused/closed {refused} of {len(acts)}")
    print(f"  hog requested {hog_req} ({100 * hog_req / max(1, len(acts)):.1f}%), at bridge rows 12-14 {hog_bridge}, executed there {hog_bridge_ok}")
    print(f"  decisions with own play waiting {100 * len(pend) / n:.1f}%  scalar means: mult/3 {sc(1, R):.3f}  elixir/10 {sc(4, R):.3f}  reserved/10 {sc(14, R):.3f}")
    print(f"  forced-ACT preference while waiting: {dict(fc.most_common())}")
    ad = collections.Counter()
    for g in G.values():
        ad.update(g["fl"]["adapter"])
    print(f"  adapter counters: {dict(ad)}")


for a in sys.argv[1:]:
    run(a)
