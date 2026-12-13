"""dg (2026-12-10): shadow validation and closed-loop disagreement from dg_harness games.
  python dg_analyze.py DIRGLOB[,DIRGLOB...] [--name N] [--json OUT.json]
(1) shadow-1 validation (seat of the real FL): share of FL act ticks where the shadow's first play_card (slot, target
    cell) equals the real FL's (both waiting counts as equal), with the disagreement types.
(2) closed-loop disagreement on OUR decision ticks (each look of the learner that reached the policy): our decision vs
    the latest shadow-0 output (<= 0.25 s old).  Types: we play / FL would wait; we wait / FL would play; both play,
    different card; same card, different cell (and within 1 tile).  Split by game time 0-30, 30-60, 60-120, 120-180, OT.
"""
import glob
import json
import sys
from collections import Counter
from pathlib import Path

BINS = [(0, 30, "0-30"), (30, 60, "30-60"), (60, 120, "60-120"), (120, 180, "120-180"), (180, 1e9, "OT")]
TYPES = ["agree_wait", "agree_play", "we_play_fl_wait", "we_wait_fl_play", "diff_card", "diff_cell"]


def classify(d):
    t, play, card, x, y, pp, sh = d
    if sh is None:
        return None
    fl_play = len(sh) > 1
    if not play and not fl_play:
        return "agree_wait"
    if play and not fl_play:
        return "we_play_fl_wait"
    if fl_play and not play:
        return "we_wait_fl_play"
    if card != sh[1]:
        return "diff_card"
    if (x, y) != (sh[2], sh[3]):
        return "diff_cell_near" if abs(x - sh[2]) <= 1 and abs(y - sh[3]) <= 1 else "diff_cell"
    return "agree_play"


def main():
    args = sys.argv[1:]
    name = "run"
    jout = None
    if "--name" in args:
        i = args.index("--name"); name = args[i + 1]; del args[i:i + 2]
    if "--json" in args:
        i = args.index("--json"); jout = args[i + 1]; del args[i:i + 2]
    dirs = sorted({x for g in args[0].split(",") for x in glob.glob(g)})
    v1, rec, games = Counter(), Counter(), 0
    C = {b[2]: Counter() for b in BINS}
    diffs = []
    for d in dirs:
        d = Path(d)
        if (d / "meta.json").is_file():
            m = json.loads((d / "meta.json").read_text())
            rec.update(m.get("dg", {}).get("rec", {}))
        if not (d / "games.jsonl").is_file():
            continue
        for line in open(d / "games.jsonl"):
            g = json.loads(line)
            if g.get("fault") or "dg" not in g:
                continue
            games += 1
            v1.update(g["dg"]["v1"])
            if len(diffs) < 3:
                diffs += g["dg"]["v1_diff"][:1]
            for dd in g["dg"]["dec"]:
                c = classify(dd)
                if c is None:
                    continue
                b = next(b[2] for b in BINS if b[0] <= dd[0] < b[1])
                C[b][c] += 1
    res = {"name": name, "games": games, "shadow_rec": dict(rec)}
    print("DG_ANALYZE", name, "games", games, "| shadow record counts", dict(rec))
    n1 = sum(v1.values()) - v1.get("real_missing", 0)
    if n1:
        res["v1"] = dict(v1)
        res["v1_same_share"] = v1.get("same", 0) / n1
        print("shadow-1 validation: %d FL act ticks, identical %.4f | %s" % (n1, v1.get("same", 0) / n1, dict(v1)))
        for x in diffs:
            print("  first diff", json.dumps(x)[:300])
    tot = Counter()
    for b in C:
        tot.update(C[b])
    if sum(tot.values()):
        cols = ["agree_wait", "agree_play", "we_play_fl_wait", "we_wait_fl_play", "diff_card", "diff_cell", "diff_cell_near"]
        print("| game time | our decisions | disagree | " + " | ".join(cols) + " |")
        print("|---" * (len(cols) + 3) + "|")
        res["dis"] = {}
        for b in list(C) + ["all"]:
            c = tot if b == "all" else C[b]
            n = sum(c.values())
            if not n:
                continue
            dis = 1 - (c["agree_wait"] + c["agree_play"]) / n
            res["dis"][b] = {"n": n, "disagree": dis, **{k: c[k] / n for k in cols}}
            print("| %s | %d | %.3f | " % (b, n, dis) + " | ".join("%.3f" % (c[k] / n) for k in cols) + " |")
    if jout:
        Path(jout).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
