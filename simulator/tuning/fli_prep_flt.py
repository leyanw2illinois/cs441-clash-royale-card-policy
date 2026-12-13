"""fli (2026-12-09): FirstLight General's plays from the flt games (FL seat 1 against our learner; flt_run.py runs
out/flt/full/gen/r*/fl*__fl) -> rows in the human-replay training format, with EXACTLY the human pipeline's rule
(vendored event_policy/data.py decisions_of: one row per play from the player's 5th play on, hand = deck minus its last
four plays, next = the oldest of them, elixir simulated from the plays, history = both sides' last 40 plays).  NEW file;
flt's outputs are only read.

  python fli_prep_flt.py --runs DIR1,DIR2,... --out FILE.npz

Why: FL General against ITSELF is degenerate in our adapter (dev games: ~6 plays/min, ~128 elixir leaked per game, both
seats waiting at full elixir), while against our learner it plays ~14 plays/min with ~2 elixir leaked; flt already played
3600 such games (rounds 1-3).  The FL plays are recorded there at their command tick in the learner's cell frame
(opp_plays) and the learner's plays at their command tick (plays); both are rotated into FL's frame (17 - x, 31 - y).
Evaluation seeds are refused: 236000-239999 (flt gate = fli FL-General eval), 270000-279999 and 467900-469999 (fli eval).
Same npz layout as fli_prep.py (teacher 0 = general, seat 1).
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "vendor" / "event_policy"))
import simcore as sc                                     # noqa: E402
from data import decisions_of, tensorize, Vocab, HOG26   # noqa: E402

DT = {"h_card": np.int16, "h_who": np.int8, "h_var": np.int8, "h_age": np.int8, "h_x": np.int8, "h_y": np.int8,
      "h_rank": np.int8, "h_agef": np.float16, "hand": np.int16, "hand_var": np.int8, "next": np.int16, "ctx": np.float32,
      "label": np.int8, "x": np.int8, "y": np.int8, "hog": np.bool_}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--vocab_ckpt", default=str(Path.home() / "katacr-reproduction" / "event_policy" / "out" / "pre_v3.pt"))
    a = p.parse_args()
    import torch
    vocab = Vocab(cards=torch.load(a.vocab_ckpt, map_location="cpu", weights_only=False)["vocab"])
    DECKS = json.load(open(HERE / "out" / "bsd" / "bsd_decks.json"))["decks"]
    C = Counter()
    D, M = [], []
    W1, H1 = sc.GRID_W - 1, sc.GRID_H - 1
    for d in [x for x in a.runs.split(",") if x]:
        d = Path(d)
        if not (d / "flt_done.json").is_file():
            C["runs_skipped_unfinished"] += 1
            continue
        info = json.loads((d / "bsd_run.json").read_text())
        assert info.get("opp") == "fl" and "General" in info.get("card1", ""), d
        used = json.loads((d / "bsd_decks_used.json").read_text())
        for line in open(d / "games.jsonl"):
            g = json.loads(line)
            sd = g["seed"]
            assert not (236000 <= sd <= 239999 or 270000 <= sd <= 279999 or 467900 <= sd <= 469999), \
                "evaluation seeds (flt gate / fli eval, full or smoke) must not be used for training"
            C["games"] += 1
            if g.get("fault"):
                C["games_fault"] += 1
                continue
            fk = int(used[str(g["seed"])][1])
            deck = [sc.card_k(c) for c in DECKS[fk]["cf"]]
            ev = [(float(q[0]), 0, q[1], 0, W1 - int(q[2]), H1 - int(q[3])) for q in g["opp_plays"]]
            ev += [(float(q[0]), 1, q[1], 0, W1 - int(q[2]), H1 - int(q[3])) for q in g["plays"]]
            ev.sort(key=lambda e: (e[0], e[1]))
            C["fl_plays"] += len(g["opp_plays"])
            view = {"battle": str(g["seed"]), "side": "fl", "player": "fl_general", "deck": {c: 0 for c in deck},
                    "events": ev, "is_hog26": set(deck) == set(HOG26)}
            rows = decisions_of(view)
            C["rows"] += len(rows)
            C["fl_plays_first4"] += min(4, len(g["opp_plays"]))
            for r in rows:
                D.append(r)
                M.append((g["seed"], 1, r["t"], r["n_own"], fk, 0))
    A = tensorize(D, vocab)
    unk = int(((A["hand"] == 1).any(1) | (A["h_card"] == 1).any(1)).sum())
    A = {k: v.astype(DT[k]) for k, v in A.items()}
    Mm = np.array(M, dtype=np.float64).reshape(-1, 6)
    A.update({"seed": Mm[:, 0].astype(np.int64), "seat": Mm[:, 1].astype(np.int8), "t": Mm[:, 2].astype(np.float32),
              "play_idx": Mm[:, 3].astype(np.int16), "deck": Mm[:, 4].astype(np.int8), "teacher": Mm[:, 5].astype(np.int8)})
    np.savez(a.out, **A)
    st = dict(C)
    st["rows_with_unk_card"] = unk
    st["mapped_share_of_executed_plays"] = round(C["rows"] / max(1, C["fl_plays"]), 4)
    st["mapped_share_after_first4"] = round(C["rows"] / max(1, C["fl_plays"] - C["fl_plays_first4"]), 4)
    st["card_share"] = {c: round(n / max(1, len(D)), 3) for c, n in Counter(r["card"] for r in D).most_common()}
    Path(a.out).with_suffix(".stats.json").write_text(json.dumps(st, indent=1))
    print("FLI_PREP", a.out, json.dumps({k: v for k, v in st.items() if k != "card_share"}), flush=True)


if __name__ == "__main__":
    main()
