"""fl_hm (2026-12-11, NEW file): match tables, clip files, per-tick data and contact sheets for FL General, FL Hog 2.6
specialist 2 and our xi_r1 policy on the user's seat of crforge replay v3 (shadow run out/replay1/var_flshadow).
Writes everything to fl_hm/out/.  Screen frame everywhere: x 0..17 left to right, y 0..31 top to bottom, y = 0 the
opponent's king row (the RoyaleAPI JSON cell x // 1000, y // 1000)."""
import gzip
import json
import math
import pickle
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TU = HERE.parent
import os
RUN = TU / "out" / "replay1" / os.environ.get("FLSH_RUN", "var_flshadow")
OUT = HERE / os.environ.get("HM_OUT", "out")
OUT.mkdir(exist_ok=True)
B = json.load(open(TU / "out" / "replay1" / "battle_20261210_00YYYJLGPQRC.json"))[0]
REF = json.load(open(HERE / "clipref.json"))
SPLIT = 166.0
T_END_REAL = 218.1
SLUG2CF = {"hog-rider": "HogRider", "fireball": "Fireball", "the-log": "Log", "ice-golem": "IceGolemite",
           "skeletons": "Skeletons", "musketeer": "Musketeer", "cannon": "Cannon", "ice-spirit": "IceSpirits"}
CF2SLUG = {v: k for k, v in SLUG2CF.items()}
DECK = [c for c in B["team_deck"] if c != "tower-princess"]
NAME = {"hog-rider": "Hog", "ice-golem": "IceGolem", "musketeer": "Musk", "fireball": "Fireball", "cannon": "Cannon",
        "skeletons": "Skel", "ice-spirit": "IceSpirit", "the-log": "Log"}
TAU = {"fl_general": 0.5, "fl_spec2": 0.5, "xi_r1": 0.055}
LABEL = {"fl_general": "FL General", "fl_spec2": "FL Hog2.6 spec2", "xi_r1": "ours xi_r1"}
MODELS = ["fl_general", "fl_spec2", "xi_r1"]


def window_scores(p):
    """live_policy.window_scores in numpy: 3x3 mean with zero padding (count_include_pad) + 1e-6 * p."""
    q = np.pad(p.astype(np.float64), 1)
    s = sum(q[dy:dy + 32, dx:dx + 18] for dy in range(3) for dx in range(3)) / 9.0
    return s + 1e-6 * p


# ------------------------------------------------------------------ model outputs on a common interface
class FLOut:
    def __init__(self, name):
        d = pickle.load(open(RUN / ("flsh_%s.pkl" % name), "rb"))
        self.summary, self.rows = d["summary"], d["rows"]
        self.ticks = np.array([r["tick"] for r in self.rows])
        self.name = name

    def at(self, T):
        i = int(np.searchsorted(self.ticks, T, side="right")) - 1
        if i < 0:
            return None
        r = self.rows[i]
        hand_cf = list(r["hand"])
        if None in hand_cf:                      # empty slot (crforge refill gap): show the replay's next card, pc 0, no grid
            GAP[self.name].add(int(r["tick"]))
            nx = STL[int(r["tick"])][3]
            fill = [nx] + [CF2SLUG_INV[c] for c in DECK if CF2SLUG_INV[c] not in hand_cf]
            for k in range(4):
                if hand_cf[k] is None:
                    hand_cf[k] = next(c for c in fill if c not in hand_cf)
        order = sorted(range(4), key=lambda k: DECK.index(CF2SLUG[hand_cf[k]]) if hand_cf[k] in CF2SLUG else 99)
        hand = [CF2SLUG.get(hand_cf[k]) for k in order]
        pc = np.array([r["pc_legal"][k] for k in order])
        grids = np.stack([r["grids"][k].astype(np.float32) for k in order])
        has = [r["cand"][k] is not None for k in order]
        return dict(src_tick=int(r["tick"]), hand=hand, p_play=float(r["p_act"]), pc=pc, grids=grids, has_grid=has,
                    pend=[r["pend"][k] for k in order], pc_raw=np.array([r["pc_raw"][k] for k in order]),
                    act=r["act"], p_other=r["p_other_legal"])

    def decision_series(self):
        return self.ticks, np.array([r["p_act"] for r in self.rows])


class OursOut:
    def __init__(self):
        z = np.load(HERE / os.environ.get("OURS_NPZ", "ours_xi_r1.npz"), allow_pickle=False)
        self.z = {k: z[k] for k in z.files}
        self.ticks = self.z["tick"]
        self.idx = {int(t): i for i, t in enumerate(self.ticks)}
        self.name = "xi_r1"

    def at(self, T):
        i = self.idx.get(int(T))
        if i is None:
            i = int(np.searchsorted(self.ticks, T, side="right")) - 1
        z = self.z
        hand = [DECK[k] for k in z["hand"][i]]
        return dict(src_tick=int(self.ticks[i]), hand=hand, p_play=float(z["p_play"][i]), pc=z["pc"][i].astype(np.float64),
                    grids=z["grids"][i].astype(np.float32), has_grid=[True] * 4, pend=list(z["pending"][i]),
                    hand_src=str(z["hand_src"][i]), replay_hand=[DECK[k] if k >= 0 else None for k in z["replay_hand"][i]],
                    elixir=float(z["elixir"][i]))

    def decision_series(self):
        m = self.ticks % 2 == 1
        return self.ticks[m], self.z["p_play"][m]


GAP = {"fl_general": set(), "fl_spec2": set()}
STL = {r[0]: r for r in json.load(gzip.open(RUN / "flsh_state_log.json.gz", "rt"))["rows"]}
CF2SLUG_INV = SLUG2CF
M = {"fl_general": FLOut("fl_general"), "fl_spec2": FLOut("fl_spec2"), "xi_r1": OursOut()}

# ------------------------------------------------------------------ user plays as executed in the replay
res = json.load(open(RUN / "replay_result.json"))
ev = {(0 if e["side"] == "team" else 1, int(e["t_tick"])): e for e in B["events"] if not e["is_ability"] and e["x"] is not None}
UP = []
for p in sorted(res["plays"], key=lambda p: p["at"] if p["at"] is not None else 1e9):
    if p["side"] != 0 or p["at"] is None:
        continue
    e = ev[(0, p["rec_t"])]
    UP.append(dict(tick=int(p["at"]), t=p["at"] / 20.0, rec_t=p["rec_t"], card=p["card"], x=int(e["x"]) // 1000,
                   y=int(e["y"]) // 1000, seat_col=p["col"], seat_row=p["row"]))
assert len(UP) == 47
UL = json.load(gzip.open(RUN / "flsh_unit_log.json.gz", "rt"))["ticks"]


V3F = None


def units_at(T):
    """units at tick T (shadow run's unit log, ticks 400-4400); earlier ticks: replay v3's states.json.gz (identical game,
    every even tick) at the last even tick <= T."""
    global V3F
    out = []
    src = UL.get(str(T))
    if src is None:
        if V3F is None:
            V3F = {f["tick"]: f["entities"] for f in json.load(gzip.open(TU / "out" / "replay1" / "states.json.gz", "rt"))["frames"]}
        ent = V3F.get(T - (T % 2), [])
        src = [[e[0], e[1], e[2], e[3], e[4], e[5], e[6]] for e in ent]
    for u in src:
        _, name, side, kind, x, y, hp = u
        if kind in ("character", "building", "tower"):
            out.append((x / 1000.0, 32.0 - y / 1000.0, side, kind, name))
    return out


# ------------------------------------------------------------------ frame checks
chk = {}
# (a) seat-0 tile of each user play -> screen equals the JSON cell
chk["user_play_seat_tile_to_screen_ok"] = sum(1 for u in UP if (u["seat_col"], 31 - u["seat_row"]) == (u["x"], u["y"]))
# (b) first own unit spawned within 30 ticks after each user troop play lies in the JSON tile (unit log, screen frame)
ok = n = 0
for u in UP:
    if u["card"] in ("fireball", "the-log"):
        continue
    seen0 = {v[0] for v in UL.get(str(u["tick"]), [])}
    hit = None
    for T in range(u["tick"] + 1, u["tick"] + 31):
        new = [v for v in UL.get(str(T), []) if v[0] not in seen0 and v[2] == 0 and v[3] in ("character", "building")]
        if new:
            hit = new[0]
            break
    if hit is not None:
        n += 1
        sx, sy = hit[4] / 1000.0, 32.0 - hit[5] / 1000.0
        ok += int(abs(sx - (u["x"] + 0.5)) <= 1.0 and abs(sy - (u["y"] + 0.5)) <= 1.0)
chk["user_troop_spawn_within_1_tile_of_json_cell"] = [ok, n]
# (c) FL argmax act cells: share on the user's half (y >= 15) for non-spell cards
for nm in ("fl_general", "fl_spec2"):
    acts = [r["act"] for r in M[nm].rows if r["act"] is not None]
    ns = [a for a in acts if a[1] not in ("Fireball", "Log")]
    chk[nm + "_act_cells_troops_on_user_half"] = [sum(1 for a in ns if a[3] >= 15), len(ns)]
    chk[nm + "_summary_checks"] = M[nm].summary["checks"]
    chk[nm + "_dg_record"] = M[nm].summary["dg_rec"]


# ------------------------------------------------------------------ wide match table at the user's play tick
def cell_stats(g, ux, uy):
    p = g.astype(np.float64)
    tot = p.sum()
    if tot <= 0:
        return None
    p = p / tot
    flat = p.ravel()
    rank = int((flat > flat[uy * 18 + ux]).sum()) + 1
    ty, tx = np.unravel_index(int(np.argmax(p)), p.shape)
    m1 = p[max(0, uy - 1):uy + 2, max(0, ux - 1):ux + 2].sum()
    m2 = p[max(0, uy - 2):uy + 3, max(0, ux - 2):ux + 3].sum()
    return dict(rank=rank, top_cell=[int(tx), int(ty)], dist_euc=math.hypot(tx - ux, ty - uy), dist_cheb=max(abs(tx - ux), abs(ty - uy)),
                mass1=float(m1), mass2=float(m2), p_cell=float(flat[uy * 18 + ux]))


WIDE = {m: [] for m in MODELS}
for m in MODELS:
    ts_, pp_ = M[m].decision_series()
    for u in UP:
        o = M[m].at(u["tick"])
        rec = dict(t=u["t"], tick=u["tick"], card=u["card"], x=u["x"], y=u["y"])
        if o is None:
            WIDE[m].append(dict(rec, missing=True)); continue
        hk = o["hand"].index(u["card"]) if u["card"] in o["hand"] else None
        pc = o["pc"]
        rec.update(src_tick=o["src_tick"], p_play=o["p_play"], hand=o["hand"], pc=[float(v) for v in pc])
        if pc.sum() > 0:
            top = int(np.argmax(pc)); rec["top_card"] = o["hand"][top]; rec["p_top"] = float(pc[top])
        else:
            rec["top_card"], rec["p_top"] = None, 0.0
        rec["in_hand"] = hk is not None
        if hk is not None:
            order = np.argsort(-pc, kind="stable")
            rk = int(np.where(order == hk)[0][0]) + 1
            rec.update(p_user_card=float(pc[hk]), card_rank=rk, top1=bool(rk == 1 and pc[hk] > 0), top2=bool(rk <= 2 and pc[hk] > 0),
                       has_grid=bool(o["has_grid"][hk]))
            if m == "xi_r1":
                aff = np.array([1.0 if o["elixir"] >= {"hog-rider": 4, "fireball": 4, "the-log": 2, "ice-golem": 2, "skeletons": 1,
                                                       "musketeer": 4, "cannon": 3, "ice-spirit": 1}[c] else 0.0 for c in o["hand"]])
                pa = pc * aff
                rec["affordable_top1"] = bool(pa.sum() > 0 and int(np.argmax(pa)) == hk)
                rec["p_user_card_affordable_renorm"] = float(pa[hk] / pa.sum()) if pa.sum() > 0 else None
            cs = cell_stats(o["grids"][hk], u["x"], u["y"]) if o["has_grid"][hk] else None
            if cs:
                rec.update(cs)
        # timing
        for w, lab in ((20, "1s"), (40, "2s")):
            sel = (ts_ >= u["tick"] - w) & (ts_ <= u["tick"] + w)
            rec["would_play_within_" + lab] = bool((pp_[sel] >= TAU[m]).any()) if m == "xi_r1" else bool((pp_[sel] > TAU[m]).any())
        WIDE[m].append(rec)


def onsets(m):
    ts_, pp_ = M[m].decision_series()
    on = (pp_ >= TAU[m]) if m == "xi_r1" else (pp_ > TAU[m])
    ons = [int(ts_[i]) for i in range(len(on)) if on[i] and (i == 0 or not on[i - 1])]
    return ts_, on, ons


def summarize(m, lo, hi):
    rows = [r for r in WIDE[m] if lo <= r["t"] < hi and not r.get("missing")]
    n = len(rows)
    f = lambda k: [r[k] for r in rows if k in r and r[k] is not None]
    s = dict(n_plays=n)
    s["card_top1"] = sum(1 for r in rows if r.get("top1"))
    s["card_top2"] = sum(1 for r in rows if r.get("top2"))
    s["mean_p_user_card"] = float(np.mean(f("p_user_card"))) if f("p_user_card") else None
    s["user_card_has_no_candidate"] = sum(1 for r in rows if r.get("in_hand") and not r.get("has_grid"))
    s["user_card_not_in_hand"] = sum(1 for r in rows if not r.get("in_hand"))
    cr = f("rank")
    s["cell_n"] = len(cr)
    s["median_cell_rank"] = float(np.median(cr)) if cr else None
    s["cell_rank1"] = sum(1 for v in cr if v == 1)
    s["median_dist_tiles_euclid"] = float(np.median(f("dist_euc"))) if cr else None
    s["mean_dist_tiles_euclid"] = float(np.mean(f("dist_euc"))) if cr else None
    s["top_cell_within_1_tile_cheb"] = sum(1 for v in f("dist_cheb") if v <= 1)
    s["mean_mass_within_1_tile"] = float(np.mean(f("mass1"))) if cr else None
    s["mean_mass_within_2_tiles"] = float(np.mean(f("mass2"))) if cr else None
    s["would_play_within_1s"] = sum(1 for r in rows if r.get("would_play_within_1s"))
    s["would_play_within_2s"] = sum(1 for r in rows if r.get("would_play_within_2s"))
    if m == "xi_r1":
        s["card_top1_affordable_only"] = sum(1 for r in rows if r.get("affordable_top1"))
    ts_, on, ons = onsets(m)
    ut = np.array([u["tick"] for u in UP])
    o_ = [t for t in ons if lo * 20 <= t < hi * 20]
    s["model_play_onsets"] = len(o_)
    s["onsets_without_user_play_within_2s"] = sum(1 for t in o_ if not (np.abs(ut - t) <= 40).any())
    sel = (ts_ >= lo * 20) & (ts_ < hi * 20)
    s["share_of_time_would_play"] = float(on[sel].mean()) if sel.any() else None
    s["window_s"] = [lo, hi]
    return s


SUMS = {m: {"t<166": summarize(m, 0, SPLIT), "166<=t<=218.1": summarize(m, SPLIT, T_END_REAL + 0.001),
            "all": summarize(m, 0, T_END_REAL + 0.001)} for m in MODELS}
for m in MODELS:
    SUMS[m]["plays_per_game_if_followed"] = SUMS[m]["all"]["model_play_onsets"]
    SUMS[m]["user_plays_same_window"] = 47

# ------------------------------------------------------------------ clip files (render_full.py format, predict_full.py rules)
ts = np.array(REF["t"])
ref_own = [e for e in REF["events"] if e[1] == 0]
CLIPSUM = {}
hand_diff = {}
for m in MODELS:
    rows, rows_full = [], []
    nd = 0
    diff_ranges = []
    zero_pc = 0
    for i, t in enumerate(REF["t"]):
        T = int(round(t * 20))
        o = M[m].at(T)
        hand = o["hand"]
        if None in hand or len(hand) != 4:
            raise SystemExit("hand with a gap at tick %d for %s" % (T, m))
        if sorted(hand) != sorted(REF["hand"][i]):
            nd += 1
            diff_ranges.append(round(t, 2))
        pc = o["pc"]
        if pc.sum() <= 0:
            zero_pc += 1
        top = int(np.argmax(pc))
        g = o["grids"]
        rows.append({"t": t, "hand": hand, "p_play": round(o["p_play"], 5), "pc": [round(float(v), 5) for v in pc], "top": top,
                     "heat": np.round(g[top], 4).tolist(), "heat_all": [np.round(g[k], 4).tolist() for k in range(4)],
                     "src_tick": o["src_tick"]})
        rows_full.append(o)
    # merge consecutive differing rows into ranges
    rngs = []
    for t in diff_ranges:
        if rngs and abs(t - rngs[-1][1] - 0.1) < 1e-6:
            rngs[-1][1] = t
        else:
            rngs.append([t, t])
    hand_diff[m] = dict(rows_differing=nd, ranges=[[round(a, 2), round(b, 2)] for a, b in rngs])
    plays = []
    for e in ref_own:
        j = int(np.searchsorted(ts, e[0])) - 1
        if j < 0 or e[0] - ts[j] > 0.3 or e[2] not in rows[j]["hand"]:
            continue
        r, o = rows[j], rows_full[j]
        hk = r["hand"].index(e[2])
        if o["has_grid"][hk] and o["grids"][hk].sum() > 0:
            c = int(np.argmax(window_scores(o["grids"][hk])))
            cx, cy = c % 18, c // 18
            cell_ok = max(abs(cx - e[4]), abs(cy - e[5])) <= 1
            dist = max(abs(cx - e[4]), abs(cy - e[5]))
            pred = [cx, cy]
        else:
            pred, cell_ok, dist = None, False, None
        pcs = np.array(r["pc"])
        rank = int(np.where(np.argsort(-pcs, kind="stable") == hk)[0][0]) + 1
        q = {"t": e[0], "card": e[2], "x": e[4], "y": e[5], "pred_card": r["hand"][r["top"]],
             "card_ok": bool(r["top"] == hk and pcs[hk] > 0), "p_human_card": float(pcs[hk]), "rank": rank,
             "pred_cell_given_card": pred, "cell_ok": bool(cell_ok), "cell_dist": dist, "p_play_before": r["p_play"],
             "max_p_2s": max(x["p_play"] for x in rows[max(0, j - 20):j + 1])}
        if pred is None:
            q["pred_cell_given_card"] = [e[4], e[5]]
            q["pred_cell_missing"] = "no FL candidate for this card at the row (slot closed: unaffordable or pending)"
        plays.append(q)
    CLIPSUM[m] = {}
    for lab, lo, hi in (("t<166", 0, SPLIT), ("t>=166", SPLIT, 1e9), ("all", 0, 1e9)):
        P_ = [q for q in plays if lo <= q["t"] < hi]
        CLIPSUM[m][lab] = dict(scored=len(P_), card_ok=sum(q["card_ok"] for q in P_), cell_ok=sum(q["cell_ok"] for q in P_),
                               match=sum(q["card_ok"] and q["cell_ok"] for q in P_),
                               timing_at_play=sum(q["p_play_before"] >= TAU[m] if m == "xi_r1" else q["p_play_before"] > TAU[m] for q in P_),
                               timing_within_2s_before=sum(q["max_p_2s"] >= TAU[m] if m == "xi_r1" else q["max_p_2s"] > TAU[m] for q in P_),
                               pred_cell_missing=sum(1 for q in P_ if "pred_cell_missing" in q))
    CLIPSUM[m]["zero_pc_rows"] = zero_pc
    meta = {
        "model": {"fl_general": "FirstLight General checkpoint-step-00000460.pt (shadow, argmax policy)",
                  "fl_spec2": "FirstLight Hog 2.6 specialist 2 hog26-specialist2.pt (shadow, argmax policy)",
                  "xi_r1": "our event policy: card model event_policy/out/xi_r1.pt + timing model t_pre_bin_kin_init.pt"}[m],
        "play_threshold": TAU[m],
        "play_threshold_rule": ("PLAY NOW when p_play > 0.5: p_play is FirstLight's gate probability of PLAY (softmax of its 2-way "
                                "wait/play gate); FL acts by argmax, so it plays exactly when p_play > 0.5 (verified on every decision "
                                "of the run)" if m != "xi_r1" else
                                "PLAY NOW when p_play >= 0.055: p_play is the timing model's P(own play within 0.5 s)"),
        "pc": ("FirstLight's own step-0 card distribution over its LEGAL candidates (FL's masked softmax). A card gets 0 when "
               "crforge's mask closes its slot (not enough elixir) or the card is pending (crforge keeps a played card in the slot "
               "for the 20-tick play delay; adapter v1 removes it from FL's hand). All four 0 = FL has no legal card at that tick "
               "(%d rows)." % zero_pc if m != "xi_r1" else
               "card model distribution over the 4 hand cards (no elixir mask), as in clip_full.json"),
        "heat": "placement distribution over the 32 x 18 grid (heat[y][x]) of the TOP card; heat_all = same for every card in hand "
                "(same order as hand). FL grids are FL's location distribution for that card masked by its placement mask "
                "(as FL's decoder does); a card with no FL candidate has an all-zero grid.",
        "coordinates": "x 0..17 left to right, y 0..31 top to bottom, y = 0 opponent's king row, user's half y 16..31 "
                       "(the RoyaleAPI JSON cell x // 1000, y // 1000; the user's first Hog is at (1, 17)). FL: model cell -> "
                       "native cell (perspective flips, none for owner 0) -> seat-0 tile (17 - nx, ny) -> screen (col, 31 - row). "
                       "Checked: FL's own decoded play cells equal the argmax of the stored grid on every play decision; all "
                       "47 user plays map seat tile -> screen = JSON cell.",
        "clock": ("t is the JSON clock (t_sec = t_tick / 20). The replay issues each recorded play at replay tick = t_tick "
                  "(rp_replay3.py, shift 0), so replay time = tick / 20 = JSON t. Row t uses the replay state at tick round(t * 20) "
                  "(odd ticks 495, 497, ...), i.e. one tick (0.05 s) before the tick the report session's rule "
                  "round((game_t + 0.05) * 20) gives; every row is still before the play it scores. The video clock reads about "
                  "0.18 s later than replay time."),
        "hold_rule": ("FL decides every 5 ticks (0.25 s; ticks divisible by 5, first at tick 90). Each row holds the output of FL's "
                      "last decision at or before the row's tick (src_tick); hand is the replay hand at that decision tick."
                      if m != "xi_r1" else
                      "our model is evaluated at every row's own tick (src_tick = round(t * 20)); no hold."),
        "hand": ("the replay's 4 hand slots at src_tick (crforge state), ordered as the deck in the JSON. Rows whose hand differs "
                 "(as a set) from clip_full.json: %d of %d; ranges (t) %s" % (nd, len(rows), json.dumps(hand_diff[m]["ranges"])))
                if m != "xi_r1" else
                ("our model's own hand convention on the replay's executed plays (deck minus the last 4 own plays; replay slots "
                 "before 4 plays). Rows whose hand differs (as a set) from clip_full.json: %d of %d; ranges %s"
                 % (nd, len(rows), json.dumps(hand_diff[m]["ranges"]))),
        "plays_rules": "predict_full.py: row = last row before the play within 0.3 s, card must be in that row's hand; card_ok = "
                       "top card == played card; cell = argmax of the played card's grid after the 3x3 window score; cell_ok = "
                       "Chebyshev distance <= 1 to the human tile; MATCH = card_ok and cell_ok. FL plays where FL had no grid for "
                       "the played card carry pred_cell_missing and pred_cell_given_card = the human tile (drawn only), cell_ok false.",
        "summary": CLIPSUM[m],
        "caveats": [
            "The state is crforge's reconstruction of the real game (replay v3 of battle 00YYYJLGPQRC, seed 466500), not the real "
            "game; the replay leaves the real game at about 166 s (RESULTS 3.43): numbers before 166 s are the trustworthy ones.",
            "FirstLight sees crforge's state through adapter v1 (fl_seat2.FLSeat2, fixes mult,pend,events,cards,phase); fields "
            "the adapter does not fill (attack state, movement runtime, effect / buff states, visibility, combat hook events) are "
            "zero for FL; own plays reach FL only through the dg shadow recording (FL's own expert aligner), not as "
            "action_executed events.",
            "FirstLight was trained on balance 15.535; crforge plays 16.635.8 (level 11).",
            "Our model sees only the play history, hand, next card and elixir (no board state).",
        ],
    }
    CLIPSUM[m]["_plays"] = plays
    CLIPSUM[m]["_rows"] = rows
    CLIPSUM[m]["_meta"] = meta

chk["fl_decisions_with_empty_slot_shown_as_next_card"] = {k: sorted(v) for k, v in GAP.items()}
json.dump({"checks": chk, "wide_summary": SUMS, "clip_summary": {m: {k: v for k, v in CLIPSUM[m].items() if not k.startswith("_")} for m in MODELS},
           "hand_diff": hand_diff, "wide_rows": WIDE}, open(OUT / "analysis.json", "w"), indent=1, default=str)
pickle.dump(CLIPSUM, open(OUT / "clipsum.pkl", "wb"))
print("ANALYSIS_DONE")
