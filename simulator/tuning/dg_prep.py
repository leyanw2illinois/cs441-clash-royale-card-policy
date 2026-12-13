"""dg (2026-12-10): DAgger rows from dg_harness games (our learner in seat 0, FirstLight shadow on seat 0).
  python dg_prep.py --runs GLOB[,GLOB] --card_out C.npz --time_out T.npz [--round N]
CARD rows (fli_prep.py / cache/hf.npz human-replay format, teacher id 2 = shadow): one row per shadow PLAY decision
on our states: history = both sides' executed plays strictly before t in our frame, hand / next = the card cycle of our
seat (crforge hand at tick 0 + revealed queue, advanced by our executed plays before t, as in fli_prep.py), elixir =
true bar - reserved at t (floored), label = the shadow's card (hand index) and cell (our frame).  Repeated shadow
plays of the same card within 0.5 s are one row.
TIMING rows (tdata.grid_samples + tensorize_t on our side's executed events, exactly the flc / human timing format):
the target is replaced by the shadow: dtn = time from the grid point to the next shadow act tick that plays (so the
binary target "play within 0.5 s" = FirstLight would play at one of the two 0.25 s ticks in [t, t + 0.5)).
Games with a shadow error are skipped.  Extra keys: seed, teacher (2), round, battle_hash.
"""
import argparse
import glob
import json
import math
import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "vendor" / "event_policy"))
import simcore as sc                                   # noqa: E402
from data import tensorize, Vocab, HOG26               # noqa: E402
from live_policy import EventPolicyLive                # noqa: E402
from tdata import grid_samples, tensorize_t            # noqa: E402

EPO = Path.home() / "katacr-reproduction" / "event_policy" / "out"
DT = {"h_card": np.int16, "h_who": np.int8, "h_var": np.int8, "h_age": np.int8, "h_x": np.int8, "h_y": np.int8,
      "h_rank": np.int8, "h_agef": np.float16, "hand": np.int16, "hand_var": np.int8, "next": np.int16, "ctx": np.float32,
      "label": np.int8, "x": np.int8, "y": np.int8, "hog": np.bool_}
HOG = set(HOG26)


class _Ev:
    events = []


def game_rows(g, deck, C):
    """-> (card row dicts with meta, timing view, shadow play times)"""
    ck = sc.card_k
    own = [(float(q[0]), 0, q[1], 0, int(q[2]), int(q[3])) for q in g["plays"]]
    opp = [(float(q[0]), 1, q[1], 0, int(q[2]), int(q[3])) for q in g["opp_plays"]]
    ev = sorted(own + opp, key=lambda e: (e[0], e[1]))
    dg = g["dg"]
    s0 = dg["s0"]
    rows = []
    H = [ck(c) for c in (dg["init_hand"] or [])]
    if len(H) != 4 or None in H or len(set(H)) != 4:
        C["game_bad_init_hand"] += 1
        return rows, ev, s0
    rest = [c for c in deck if c not in H]
    Q = []
    for _, c in dg["reveal"]:
        c = ck(c)
        if c in rest and c not in Q:
            Q.append(c)
    miss = [c for c in rest if c not in Q]
    Q = Q + (miss if len(miss) == 1 else [None] * len(miss))
    j = 0
    last = (-9.0, None)
    for e in s0:
        t, card, x, y, sl, el = e
        while j < len(own) and own[j][0] < t - 1e-9:
            c = own[j][2]
            if c not in H:
                C["cycle_mismatch_games"] += 1
                return rows, ev, s0
            H[H.index(c)] = Q[0]
            Q = Q[1:] + [c]
            j += 1
        C["shadow_play_ticks"] += 1
        if card == last[1] and t - last[0] < 0.5 - 1e-9:
            C["shadow_play_repeat"] += 1
            continue
        last = (t, card)
        if card not in H:
            C["card_drop_not_in_cycle_hand"] += 1
            continue
        if Q[0] is None or None in H:
            C["card_drop_next_unknown"] += 1
            continue
        e_ = _Ev()
        e_.events = [q for q in ev if q[0] < t - 1e-9]
        d = EventPolicyLive.sample(e_, t, list(H), Q[0], math.floor(max(0.0, el) + 1e-9))
        d.update({"label": H.index(card), "card": card, "cell": (int(x), int(y)), "is_hog26": set(H) <= HOG})
        rows.append((d, t))
        C["card_rows"] += 1
    return rows, ev, s0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--card_out", required=True)
    p.add_argument("--time_out", required=True)
    p.add_argument("--round", type=int, default=0)
    p.add_argument("--allow_sh_none", action="store_true")
    a = p.parse_args()
    import torch
    cvoc = Vocab(cards=torch.load(EPO / "pre_v3.pt", map_location="cpu", weights_only=False)["vocab"])
    tvoc = Vocab(cards=torch.load(EPO / "t_pre_bin_kin_init.pt", map_location="cpu", weights_only=False)["vocab"])
    DECKS = json.load(open(HERE / "out" / "bsd" / "bsd_decks.json"))["decks"]
    C = Counter()
    CD, CM, TD, TM = [], [], [], []
    for d in sorted({x for gl in a.runs.split(",") for x in glob.glob(gl)}):
        d = Path(d)
        if not (d / "flt_done.json").is_file():
            C["runs_unfinished"] += 1
            continue
        used = json.loads((d / "bsd_decks_used.json").read_text())
        for line in open(d / "games.jsonl"):
            g = json.loads(line)
            C["games"] += 1
            if g.get("fault") or "dg" not in g:
                C["games_fault"] += 1
                continue
            if g["dg"].get("sh_none") and not a.allow_sh_none:
                C["games_shadow_error"] += 1
                continue
            dk = int(used[str(g["seed"])][0])
            deck = [sc.card_k(c) for c in DECKS[dk]["cf"]]
            rows, ev, s0 = game_rows(g, deck, C)
            for dd, t in rows:
                CD.append(dd)
                CM.append((g["seed"], 0, t, 0, dk, 2))
            if not ev:
                continue
            view = {"battle": "dg%d" % g["seed"], "side": "dg", "player": "dg", "deck": {c: 0 for c in deck},
                    "events": ev, "is_hog26": set(deck) == HOG}
            st = np.array(sorted(e[0] for e in s0)) if s0 else np.zeros(0)
            for r in grid_samples(view):
                k = int(np.searchsorted(st, r["t"] - 1e-6, side="left"))
                r["dtn"] = float(st[k] - r["t"]) if k < len(st) else 1e3
                r["play"] = r["dtn"] < 0.5
                TD.append(r)
                TM.append((g["seed"], dk))
                C["time_rows"] += 1
                C["time_play_rows"] += int(r["play"])
    A = tensorize(CD, cvoc)
    A = {k: v.astype(DT[k]) for k, v in A.items()}
    Mm = np.array(CM, dtype=np.float64).reshape(-1, 6)
    A.update({"seed": Mm[:, 0].astype(np.int64), "seat": Mm[:, 1].astype(np.int8), "t": Mm[:, 2].astype(np.float32),
              "play_idx": Mm[:, 3].astype(np.int16), "deck": Mm[:, 4].astype(np.int8), "teacher": Mm[:, 5].astype(np.int8),
              "round": np.full(len(CD), a.round, np.int8)})
    np.savez(a.card_out, **A)
    T = tensorize_t(TD, tvoc)
    Tm = np.array(TM, dtype=np.int64).reshape(-1, 2)
    T["seed"] = Tm[:, 0]
    T["teacher"] = np.full(len(TD), 2, np.int8)
    T["round"] = np.full(len(TD), a.round, np.int8)
    T["battle_hash"] = np.array([zlib.crc32(("dg%d" % s).encode()) & 0x7FFFFFFF for s in Tm[:, 0]], np.int32)
    np.savez(a.time_out, **T)
    st = dict(C)
    st["time_play_rate"] = round(C["time_play_rows"] / max(1, C["time_rows"]), 4)
    st["card_share"] = {c: round(n / max(1, len(CD)), 3) for c, n in Counter(dd["card"] for dd in CD).most_common()}
    Path(a.card_out).with_suffix(".stats.json").write_text(json.dumps(st, indent=1))
    print("DG_PREP", json.dumps(st), flush=True)


if __name__ == "__main__":
    main()
