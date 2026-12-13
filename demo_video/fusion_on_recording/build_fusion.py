"""build_fusion (2026-12-12): the hybrid agent ('fusion': our model attacks, FirstLight's Hog 2.6 specialist defends) as an
OBSERVER of the user's real game 00YYYJLGPQRC. Nothing is re-inferred: both networks already watched the replay of this game
(fl_heatmap/clip_xi_r1.json, clip_fl_spec2.json, same 1913 rows); the hybrid's mode rule D0 only picks whose row is shown.

Mode rule D0 (hyb_harness.scan, rule_y 16000), evaluated on the replay state (states.json.gz, seat-0 = user's frame):
  DEFENCE iff some live opponent troop (side 1, kind 'character', name not Tesla / Tesla_EV1, hp != 0; spawned units count)
  has y < 16000; otherwise ATTACK. (The harness's second clause, an enemy troop within 7.5 tiles of a live own princess
  tower / 7.0 of the king, can never fire without the first: own towers are at y 6500 / 3000, so 7.5 / 7.0 tiles reach
  y 14000 / 10000 < 16000.) State used for a row: the last states frame (every 2 ticks) at or before the row's tick
  round(t * 20) (= our clip's src_tick).
Writes clip_fusion.json (same format as the clip files plus per-row mode / who / threshold / rule) and fusion_numbers.txt.
Reads only; run: python3 build_fusion.py"""
import gzip, json, math
from pathlib import Path
import numpy as np

RR = Path("/Volumes/TOSHIBA EXT/CR/CR re/sim_tuning/real_replay_20261210")
HM = RR / "fl_heatmap"
OUT = Path(__file__).resolve().parent
RULE_Y = 16000
NOT_TROOP = {"Tesla", "Tesla_EV1"}            # the opponent's only buildings in this replay (dump has no flags column)
GHOST = {"Ghost", "Ghost_EV1"}                 # Royal Ghost bodies (invisible at times in the real game)
TH = {"ours": (0.055, ">="), "fl": (0.5, ">")}
H, W = 32, 18

ours = json.load(open(HM / "clip_xi_r1.json"))
fl = json.load(open(HM / "clip_fl_spec2.json"))
R = {"ours": ours["rows"], "fl": fl["rows"]}
n = len(R["ours"])
assert n == len(R["fl"]) == 1913
assert all(abs(a["t"] - b["t"]) < 1e-6 for a, b in zip(R["ours"], R["fl"]))
assert ours["meta"]["play_threshold"] == 0.055 and fl["meta"]["play_threshold"] == 0.5
fr = json.load(gzip.open(RR / "states.json.gz", "rt"))["frames"]
ticks = np.array([f["tick"] for f in fr])


def passes(p, who):
    tau, rule = TH[who]
    return p >= tau if rule == ">=" else p > tau


def troops_low(f):
    return [e for e in f["entities"] if e[2] == 1 and e[3] == "character" and e[1] not in NOT_TROOP and e[6] != 0
            and e[5] < RULE_Y]


def mode_at_tick(tk):
    j = int(np.searchsorted(ticks, tk, side="right")) - 1
    u = troops_low(fr[j])
    return ("D" if u else "A"), u, int(fr[j]["tick"])


# ---- per-row mode
rows = []
diag = {"ours_src_eq_row_tick": 0, "mode_diff_if_fl_src_tick": 0, "ghost_only_D": 0, "ghost_or_summon_only_D": 0}
for i in range(n):
    ro, rf = R["ours"][i], R["fl"][i]
    tk = int(round(ro["t"] * 20))
    diag["ours_src_eq_row_tick"] += int(ro["src_tick"] == tk)
    m, units, ftk = mode_at_tick(tk)
    m2, _, _ = mode_at_tick(int(rf["src_tick"]))
    diag["mode_diff_if_fl_src_tick"] += int(m != m2)
    names = sorted({e[1] for e in units})
    if m == "D" and set(names) <= GHOST:
        diag["ghost_only_D"] += 1
    if m == "D" and all(nm.startswith("Ghost") for nm in names):
        diag["ghost_or_summon_only_D"] += 1
    who = "fl" if m == "D" else "ours"
    src = R[who][i]
    r = dict(src)
    tau, rule = TH[who]
    r.update({"mode": m, "who": who, "threshold": tau, "threshold_rule": rule, "mode_units": names, "state_tick": ftk,
              "play_now": bool(passes(src["p_play"], who) and sum(src["pc"]) > 0)})
    rows.append(r)

# ---- per-play evaluation (predict_full.py rules, re-derived from the rows, checked against the clip files)
ts = np.array([r["t"] for r in R["ours"]])


def window_argmax(grid):
    g = np.asarray(grid, np.float64)
    p = np.pad(g, 1)
    s = sum(p[dy:dy + H, dx:dx + W] for dy in range(3) for dx in range(3)) / 9.0 + 1e-6 * g
    c = int(np.argmax(s))
    return c % W, c // W


def eval_play(q, who):
    """q: the clip's play record (t, card, x, y). Returns the evaluation of network `who` at that play."""
    i = int(np.searchsorted(ts, q["t"])) - 1
    rr = R[who]
    r = rr[i]
    assert i >= 0 and q["t"] - r["t"] <= 0.3 and q["card"] in r["hand"]
    hk = r["hand"].index(q["card"])
    g = r["heat_all"][hk]
    missing = float(np.sum(g)) == 0.0
    cx, cy = (q["x"], q["y"]) if missing else window_argmax(g)
    d = max(abs(cx - q["x"]), abs(cy - q["y"]))
    return {"i": i, "pred_card": r["hand"][r["top"]], "card_ok": r["top"] == hk, "pred_cell_given_card": [cx, cy],
            "cell_ok": (not missing) and d <= 1, "cell_dist": d, "p_play_before": r["p_play"],
            "max_p_2s": max(x["p_play"] for x in rr[max(0, i - 20):i + 1]), "missing": missing}


check = {}
for who, clip in (("ours", ours), ("fl", fl)):
    bad = []
    for q in clip["plays"]:
        e = eval_play(q, who)
        for k in ("pred_card", "card_ok", "pred_cell_given_card", "cell_ok"):
            if e[k] != q[k]:
                bad.append((q["t"], k, e[k], q[k]))
        if abs(e["p_play_before"] - q["p_play_before"]) > 1e-9 or abs(e["max_p_2s"] - q["max_p_2s"]) > 1e-9:
            bad.append((q["t"], "timing", e["p_play_before"], q["p_play_before"]))
    check[who] = bad
assert [q["t"] for q in ours["plays"]] == [q["t"] for q in fl["plays"]]

plays = []
for qo, qf in zip(ours["plays"], fl["plays"]):
    i = int(np.searchsorted(ts, qo["t"])) - 1
    m = rows[i]["mode"]
    who = rows[i]["who"]
    src = qo if who == "ours" else qf          # the clip's own evaluation of the network in control
    q = dict(src)
    win = range(max(0, i - 20), i + 1)
    q.update({"mode": m, "who": who, "row_i": i, "threshold": TH[who][0], "threshold_rule": TH[who][1],
              "would_play_at": bool(passes(R[who][i]["p_play"], who)),
              "would_play_2s": bool(any(passes(R[rows[j]["who"]][j]["p_play"], rows[j]["who"]) for j in win)),
              "window_modes": "".join(sorted({rows[j]["mode"] for j in win})),
              "ours_card_ok": qo["card_ok"], "fl_card_ok": qf["card_ok"], "ours_cell_ok": qo["cell_ok"],
              "fl_cell_ok": qf["cell_ok"]})
    plays.append(q)

meta = {"model": "fusion (hybrid agent A as observer): DEFENCE rows = FirstLight Hog 2.6 specialist 2 (clip_fl_spec2.json), "
                 "ATTACK rows = our model xi_r1 + timing (clip_xi_r1.json); nothing re-inferred",
        "play_threshold": None,
        "play_threshold_rule": "per row: 'threshold' and 'threshold_rule' of the network in control (ours 0.055 with >=, "
                               "FirstLight 0.5 with >); play_now = passes and some legal card",
        "mode_rule": "D0 (hyb_harness scan, rule_y 16000): DEFENCE iff some live opponent troop (side 1, kind character, "
                     "not Tesla / Tesla_EV1, hp != 0, spawned units included) has y < 16000 in the user's frame, on the last "
                     "states.json.gz frame at or before the row tick round(t * 20); else ATTACK",
        "plays_rules": "row i = last row before the play (as predict_full.py); the network in control at row i is the one "
                       "scored: its clip's own play record is copied (pred_card, card_ok, pred_cell_given_card, cell_ok, "
                       "p_play_before, max_p_2s are that network's). would_play_at = row i passes its own network's "
                       "threshold; would_play_2s = some row of i-20..i passes the threshold of the network in control at "
                       "that row (a window spanning a mode switch uses each row's own network and threshold). MATCH = "
                       "card_ok and cell_ok (render_model.py).",
        "sources": [str(HM / "clip_xi_r1.json"), str(HM / "clip_fl_spec2.json"), str(RR / "states.json.gz")],
        "ours_meta": ours["meta"], "fl_meta": fl["meta"], "diag": diag}
json.dump({"battle": ours["battle"], "rows": rows, "events": ours["events"], "plays": plays, "meta": meta},
          open(OUT / "clip_fusion.json", "w"))

# ---- numbers
def cnt(ps, f):
    return sum(1 for p in ps if f(p))


def three(f, ps):
    a = [p for p in ps if p["t"] < 166]; b = [p for p in ps if p["t"] >= 166]
    return "%2d | %2d | %2d" % (cnt(a, f), cnt(b, f), cnt(ps, f))


L = ["Fusion observer numbers, battle 00YYYJLGPQRC (computed by build_fusion.py from the clip files; no inference)",
     "columns: before 166 s | from 166 s | all 43 scored plays (27 | 16 | 43)", ""]
L.append("check: re-deriving each clip's 43 play records from its rows (predict_full.py rules) -> mismatches ours %d, FL %d"
         % (len(check["ours"]), len(check["fl"])))
for who in ("ours", "fl"):
    for b in check[who][:10]:
        L.append("  %s %s" % (who, b))
L.append("")
fus = plays
oursP = ours["plays"]; flP = fl["plays"]
L.append("%-34s %-14s %-14s %-14s" % ("", "fusion", "ours alone", "FL spec2 alone"))
for name, f in (("MATCH (card_ok and cell_ok)", lambda p: p["card_ok"] and p["cell_ok"]), ("card_ok", lambda p: p["card_ok"]),
                ("cell_ok", lambda p: p["cell_ok"])):
    L.append("%-34s %-14s %-14s %-14s" % (name, three(f, fus), three(f, oursP), three(f, flP)))
L.append("%-34s %-14s %-14s %-14s" % ("would play at the play row", three(lambda p: p["would_play_at"], fus),
                                       three(lambda p: p["p_play_before"] >= 0.055, oursP),
                                       three(lambda p: p["p_play_before"] > 0.5, flP)))
L.append("%-34s %-14s %-14s %-14s" % ("would play within 2 s before", three(lambda p: p["would_play_2s"], fus),
                                       three(lambda p: p["max_p_2s"] >= 0.055, oursP),
                                       three(lambda p: p["max_p_2s"] > 0.5, flP)))
L.append("")
nd = sum(r["mode"] == "D" for r in rows)
pre = [r for r in rows if r["t"] < 166]; post = [r for r in rows if r["t"] >= 166]
L.append("rows in DEFENCE: %d of %d (%.1f%%); before 166 s %d of %d (%.1f%%); from 166 s %d of %d (%.1f%%)" % (
    nd, n, 100 * nd / n, sum(r["mode"] == "D" for r in pre), len(pre), 100 * sum(r["mode"] == "D" for r in pre) / len(pre),
    sum(r["mode"] == "D" for r in post), len(post), 100 * sum(r["mode"] == "D" for r in post) / len(post)))
L.append("human plays in DEFENCE / ATTACK mode: " + " ; ".join(
    "%s %d / %d" % (lab, cnt(ps, lambda p: p["mode"] == "D"), cnt(ps, lambda p: p["mode"] == "A"))
    for lab, ps in (("before 166 s", [p for p in fus if p["t"] < 166]), ("from 166 s", [p for p in fus if p["t"] >= 166]),
                    ("all", fus))))
L.append("")
L.append("within each mode (all 43 | before 166 s), ours vs FL spec2 on the same plays:")
for m in ("D", "A"):
    ps = [p for p in fus if p["mode"] == m]; pa = [p for p in ps if p["t"] < 166]
    L.append("  %s  n %2d | %2d   card_ok ours %2d | %2d   FL %2d | %2d    cell_ok ours %2d | %2d   FL %2d | %2d    "
             "MATCH ours %2d | %2d   FL %2d | %2d" % (
                 "DEFENCE" if m == "D" else "ATTACK ", len(ps), len(pa),
                 cnt(ps, lambda p: p["ours_card_ok"]), cnt(pa, lambda p: p["ours_card_ok"]),
                 cnt(ps, lambda p: p["fl_card_ok"]), cnt(pa, lambda p: p["fl_card_ok"]),
                 cnt(ps, lambda p: p["ours_cell_ok"]), cnt(pa, lambda p: p["ours_cell_ok"]),
                 cnt(ps, lambda p: p["fl_cell_ok"]), cnt(pa, lambda p: p["fl_cell_ok"]),
                 cnt(ps, lambda p: p["ours_card_ok"] and p["ours_cell_ok"]),
                 cnt(pa, lambda p: p["ours_card_ok"] and p["ours_cell_ok"]),
                 cnt(ps, lambda p: p["fl_card_ok"] and p["fl_cell_ok"]),
                 cnt(pa, lambda p: p["fl_card_ok"] and p["fl_cell_ok"])))
L.append("")
L.append("diagnostics: %s" % diag)
L.append("plays whose 2 s look-back window spans a mode switch: %d" % cnt(fus, lambda p: len(p["window_modes"]) > 1))
L.append("")
L.append("per play: t  card  (x,y)  mode  who  pred_card  card_ok cell_ok MATCH  would_play_at/2s  | ours card_ok  FL card_ok")
for p in fus:
    L.append("%7.2f %-10s (%2d,%2d) %s %-4s %-10s %d %d %d   %d/%d   | %d %d   %s" % (
        p["t"], p["card"], p["x"], p["y"], p["mode"], p["who"], p["pred_card"], p["card_ok"], p["cell_ok"],
        p["card_ok"] and p["cell_ok"], p["would_play_at"], p["would_play_2s"], p["ours_card_ok"], p["fl_card_ok"],
        ",".join(rows[p["row_i"]]["mode_units"])))
(OUT / "fusion_numbers.txt").write_text("\n".join(L) + "\n")
print("\n".join(L[:40]))
