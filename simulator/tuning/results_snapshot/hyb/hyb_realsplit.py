"""hyb (2026-12-11): split the user's 47 plays of battle 00YYYJLGPQRC into defence / attack with the hybrid mode rule
(out/hyb/mode_rule.txt, D0 and the D2 sensitivity) and report card agreement and median cell distance per model and mode,
before 166 s. Inputs (read only): real_replay_20261210/states.json.gz (replay v3 frames, seat-0 = the user's frame, every
2 ticks) and fl_heatmap/match_table.txt PER PLAY rows (top card, '*' = user's card is the model's top card, d = Euclidean
distance in tiles from the user's cell to the model's top cell for the user's card). No new games."""
import gzip, json, math, re, sys
from pathlib import Path
import numpy as np

RR = Path("/Volumes/TOSHIBA EXT/CR/CR re/sim_tuning/real_replay_20261210")
OUT = Path(__file__).resolve().parent
BUILDINGS = {"Cannon", "Tesla", "Tesla_EV1"}   # crforge building-flag characters present in this replay
fr = json.load(gzip.open(RR / "states.json.gz"))["frames"]
ticks = np.array([f["tick"] for f in fr])


def mode(f, rule_y):
    en = [e for e in f["entities"] if e[2] == 1 and e[3] == "character" and e[1] not in BUILDINGS and e[6] != 0]
    if not en:
        return "A", []
    if any(e[5] < rule_y for e in en):
        return "D", [e[1] for e in en if e[5] < rule_y]
    tw = [e for e in f["entities"] if e[2] == 0 and e[3] == "tower" and e[6] > 0]
    for t_ in tw:
        rg = 7000 if t_[1] == "KingTower" else 7500
        if any(math.hypot(e[4] - t_[4], e[5] - t_[5]) <= rg for e in en):
            return "D", [e[1] for e in en]
    return "A", []


lines = (RR / "fl_heatmap" / "match_table.txt").read_text().splitlines()
i0 = next(i for i, l in enumerate(lines) if l.startswith("PER PLAY"))
rows = []
pat = re.compile(r"(\S+)\((\d\.\d\d)\) d=(\d+\.\d) ([w-])( \*)?")
for l in lines[i0 + 2:]:
    if not l.strip() or l.startswith("("):
        break
    t = float(l.split()[0]); card = l.split()[1]; cell = l.split()[2]
    ms = pat.findall(l)
    assert len(ms) == 3, l
    rows.append({"t": t, "card": card, "cell": cell,
                 "m": {nm: {"top": m[0], "ok": bool(m[4]), "d": float(m[2])} for nm, m in zip(("fl_general", "fl_spec2", "ours_xi_r1"), ms)}})
assert len(rows) == 47, len(rows)
out = ["hyb add-on: the user's 47 plays of battle 00YYYJLGPQRC split by the hybrid mode rule (no new games)",
       "mode at the state before the play (last replay frame at or before the play tick, frames every 2 ticks), seat-0 frame;",
       "enemy troop = side 1, kind character, not Cannon / Tesla / Tesla_EV1 (buildings), hp != 0; D0: some enemy troop at",
       "y < 16000 or within 7.5 tiles of a live own princess tower / 7.0 of the king; D2: y < 19000. card ok = user's card is",
       "the model's top card; dist = Euclidean tiles from the user's cell to the model's top cell for the user's card",
       "(match_table.txt PER PLAY rows). Before 166 s only (31 plays).", ""]
res = {}
for rname, ry in (("D0", 16000), ("D2", 19000)):
    for r in rows:
        j = int(np.searchsorted(ticks, int(round(r["t"] * 20)), side="right")) - 1
        r[rname], r[rname + "_units"] = mode(fr[j], ry)
    pre = [r for r in rows if r["t"] < 166]
    out.append("rule %s: before 166 s defence %d / attack %d plays (all 47: %d / %d)" % (
        rname, sum(r[rname] == "D" for r in pre), sum(r[rname] == "A" for r in pre),
        sum(r[rname] == "D" for r in rows), sum(r[rname] == "A" for r in rows)))
    out.append("  %-12s %-8s %4s %14s %14s %10s" % ("model", "mode", "n", "card ok", "median dist", "mean dist"))
    for nm in ("fl_general", "fl_spec2", "ours_xi_r1"):
        for md in ("D", "A", "all"):
            sel = [r for r in pre if md == "all" or r[rname] == md]
            ok = sum(r["m"][nm]["ok"] for r in sel)
            ds = [r["m"][nm]["d"] for r in sel]
            res[(rname, nm, md)] = (len(sel), ok, float(np.median(ds)) if ds else None)
            out.append("  %-12s %-8s %4d %8d/%-5d %14s %10s" % (nm, {"D": "defence", "A": "attack", "all": "all"}[md], len(sel), ok,
                       len(sel), "%.1f" % np.median(ds) if ds else "-", "%.2f" % np.mean(ds) if ds else "-"))
    out.append("")
out.append("PER PLAY before 166 s: t card cell | D0 D2 | enemy troops on our side (D0) | top card (ok) dist: General / spec2 / ours")
for r in rows:
    if r["t"] >= 166:
        continue
    out.append("  %6.2f %-10s %-7s | %s %s | %-34s | %s" % (r["t"], r["card"], r["cell"], r["D0"], r["D2"],
               ",".join(sorted(set(r["D0_units"])))[:34],
               " / ".join("%s%s %.1f" % (r["m"][nm]["top"], "*" if r["m"][nm]["ok"] else "", r["m"][nm]["d"])
                          for nm in ("fl_general", "fl_spec2", "ours_xi_r1"))))
(OUT / "hyb_realsplit.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
