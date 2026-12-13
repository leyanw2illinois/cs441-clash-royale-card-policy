"""flc (2026-12-10): timing-model training rows from FirstLight's own games, in EXACTLY the human-replay timing format
(vendored event_policy/tdata.py grid_samples + tensorize_t: every side sampled on a 0.5 s grid from its 4th own play on,
target tbin = time to the next own play binned at T_EDGES; the binary model t_pre_bin_kin_init learns P(tbin == 0) =
"FL plays within the next 0.5 s").  The side's view is built like the human pipeline's side_view: deck, events
(t, who 0 own / 1 opp, card, var 0, x, y) in that side's own cell frame (own king at y = 31).
  General  : FL General's seat in flt runs / fli gv runs (*__fl dirs with flt_done.json; FL = opp_plays, learner = plays,
             both rotated into FL's frame 17 - x, 31 - y).
  Everlight: both seats of fli's Everlight-vs-Everlight games (*__fli dirs with fli_done.json; plays in the seat's own
             frame, the other seat's plays rotated).
  python flc_prep_t.py --general GLOB,GLOB --everlight GLOB --out FILE.npz
Evaluation seeds are refused (236000-239999, 270000-279999, 465000-469999).  Extra keys: seed, teacher (0 / 1),
battle_hash (crc32 of "<seed>:<seat>"; FL validation = seed % 20 == 0, set in flc_train_t.py).
"""
import argparse
import glob
import json
import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "vendor" / "event_policy"))
import simcore as sc                          # noqa: E402
from data import Vocab, HOG26                 # noqa: E402
from tdata import grid_samples, tensorize_t   # noqa: E402


def bad_seed(s):
    return 236000 <= s <= 239999 or 270000 <= s <= 279999 or 465000 <= s <= 469999


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--general", default="")
    p.add_argument("--everlight", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--timing_ckpt", default=str(Path.home() / "katacr-reproduction" / "event_policy" / "out" / "t_pre_bin_kin_init.pt"))
    a = p.parse_args()
    import torch
    vocab = Vocab(cards=torch.load(a.timing_ckpt, map_location="cpu", weights_only=False)["vocab"])
    DECKS = json.load(open(HERE / "out" / "bsd" / "bsd_decks.json"))["decks"]
    W1, H1 = sc.GRID_W - 1, sc.GRID_H - 1
    C = Counter()
    D, M = [], []

    def add(view, seed, seat, teacher):
        rows = grid_samples(view)
        C["sides"] += 1
        C["sides_with_rows"] += bool(rows)
        C["rows_t%d" % teacher] += len(rows)
        C["play_rows_t%d" % teacher] += sum(r["play"] for r in rows)
        for r in rows:
            D.append(r)
            M.append((seed, seat, teacher))

    dirs = sorted({d for g in a.general.split(",") if g for d in glob.glob(g)})
    for d in map(Path, dirs):
        if not (d / "flt_done.json").is_file():
            C["general_runs_skipped_unfinished"] += 1
            continue
        info = json.loads((d / "bsd_run.json").read_text())
        assert info.get("opp") == "fl" and "General" in info.get("card1", ""), d
        used = json.loads((d / "bsd_decks_used.json").read_text())
        for line in open(d / "games.jsonl"):
            g = json.loads(line)
            assert not bad_seed(g["seed"]), g["seed"]
            C["general_games"] += 1
            if g.get("fault"):
                continue
            fk = int(used[str(g["seed"])][1])
            deck = [sc.card_k(c) for c in DECKS[fk]["cf"]]
            ev = [(float(q[0]), 0, q[1], 0, W1 - int(q[2]), H1 - int(q[3])) for q in g["opp_plays"]]
            ev += [(float(q[0]), 1, q[1], 0, W1 - int(q[2]), H1 - int(q[3])) for q in g["plays"]]
            ev.sort(key=lambda e: (e[0], e[1]))
            if not ev:
                continue
            add({"battle": "g%d" % g["seed"], "side": "fl", "player": "fl_general", "deck": {c: 0 for c in deck},
                 "events": ev, "is_hog26": set(deck) == set(HOG26)}, g["seed"], 1, 0)
    dirs = sorted({d for g in a.everlight.split(",") if g for d in glob.glob(g)})
    for d in map(Path, dirs):
        if not (d / "fli_done.json").is_file():
            C["everlight_runs_skipped_unfinished"] += 1
            continue
        for line in open(d / "games.jsonl"):
            g = json.loads(line)
            assert not bad_seed(g["seed"]), g["seed"]
            C["everlight_games"] += 1
            deck = [sc.card_k(c) for c in g["deck_cf"]]
            P = {int(k): [(float(q[0]), sc.card_k(q[1]), int(q[2]), int(q[3])) for q in v["plays"]] for k, v in g["fl"].items()}
            if not P.get(0) and not P.get(1):
                C["everlight_dead_games"] += 1
                continue
            for k in (0, 1):
                ev = [(t, 0, c, 0, x, y) for t, c, x, y in P.get(k, [])]
                ev += [(t, 1, c, 0, W1 - x, H1 - y) for t, c, x, y in P.get(1 - k, [])]
                ev.sort(key=lambda e: (e[0], e[1]))
                if ev:
                    add({"battle": "e%d.%d" % (g["seed"], k), "side": "fl", "player": "everlight",
                         "deck": {c: 0 for c in deck}, "events": ev, "is_hog26": set(deck) == set(HOG26)}, g["seed"], k, 1)
    A = tensorize_t(D, vocab)
    Mm = np.array(M, dtype=np.int64).reshape(-1, 3)
    A["seed"] = Mm[:, 0]
    A["teacher"] = Mm[:, 2].astype(np.int8)
    A["battle_hash"] = np.array([zlib.crc32(("%d:%d" % (s, k)).encode()) & 0x7FFFFFFF for s, k, _ in M], np.int32)
    np.savez(a.out, **A)
    st = dict(C)
    st["rows"] = len(D)
    st["play_rate_t0"] = round(C["play_rows_t0"] / max(1, C["rows_t0"]), 4)
    st["play_rate_t1"] = round(C["play_rows_t1"] / max(1, C["rows_t1"]), 4)
    st["unknown_card_rows"] = int(((A["hand"] == 1).any(1) | (A["h_card"] == 1).any(1)).sum())
    Path(a.out).with_suffix(".stats.json").write_text(json.dumps(st, indent=1))
    print("FLC_PREP_T", a.out, json.dumps(st), flush=True)


if __name__ == "__main__":
    main()
