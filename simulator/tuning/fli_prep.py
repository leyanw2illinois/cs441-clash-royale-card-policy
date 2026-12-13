"""fli (2026-12-09): FirstLight-vs-FirstLight games (fli_run.py --mode flfl) -> decision rows in the HUMAN-REPLAY training format
(event_policy/data.py: one row per play; hand = the card cycle; model input = what EventPolicyLive.sample builds), i.e. the
format of cache/hf.npz that pre_v3 was trained on.  NEW file.

  python fli_prep.py --runs DIR1,DIR2,... --out FILE.npz

How the replay format handles what the 4-card-hand bs_decisions format could not:
  * Quick consecutive plays: a replay row is one PLAY; the hand is derived from the card cycle (data.decisions_of: a played
    card leaves the hand at once and the queue head replaces it), not read from a screen.  crforge keeps a played card in
    its slot as "pending" for 20 ticks; here the cycle is simulated exactly: H = hand at tick 0 (crforge), Q = the 4 other
    cards in the order crforge reveals them as next_card; per own play (in touch order): row(hand H, next Q[0]); then the
    played slot gets Q[0] and the card goes to the back of Q.  So a second play 0.2 s after the first sees the refilled
    hand, as in a replay.  Checked against crforge's own hand at every play (non-pending cards must be in H).
  * Timing / waiting: in this pipeline "when" is NOT part of these rows; it is the separate timing model (0.5 s grid,
    tdata.py / train_t.py, t_pre_bin_kin_init in the sim) - the rows only carry time features (match time, time since
    the last own / opponent play, history ages) as the human rows do.  fli fine-tunes the card / placement model only.
  * Elixir: replay rows estimate it from the plays; the sim learner reads the true bar (floored).  Here the true bar at
    the touch tick minus crforge's reserved elixir (cards still pending), floored = what the learner would read.
Row time t = the touch tick (command given to crforge = card placed), history = both sides' plays strictly before t in
this seat's frame (perfect information, as replay timestamps), first plays included (the true hand is known at tick 0,
unlike replays, where data.py starts at the 5th play; counted separately).
Drops (counted): card not in the simulated hand (cycle mismatch: the rest of that seat's game is dropped), next card
unknown (game too short to reveal the queue).  Unknown cards map to <unk> (counted, kept).
"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "vendor" / "event_policy"))
import simcore as sc                                   # noqa: E402
from data import tensorize, Vocab, HOG26               # noqa: E402  (vendored, = what the sim learner uses)
from live_policy import EventPolicyLive                # noqa: E402

DT = {"h_card": np.int16, "h_who": np.int8, "h_var": np.int8, "h_age": np.int8, "h_x": np.int8, "h_y": np.int8,
      "h_rank": np.int8, "h_agef": np.float16, "hand": np.int16, "hand_var": np.int8, "next": np.int16, "ctx": np.float32,
      "label": np.int8, "x": np.int8, "y": np.int8, "hog": np.bool_}
HOG = set(HOG26)


class _Ev:
    events = []


def seat_rows(rec, k, C, deck_id, teacher_id):
    R = rec["fl"][str(k)]
    O = rec["fl"].get(str(1 - k))
    ck = lambda c: sc.card_k(c) if c else None
    deck = [ck(c) for c in rec["deck_cf"]]
    H = [ck(c) for c in R["init_hand"]]
    if None in H or len(set(H)) != 4:
        C["seat_bad_init_hand"] += 1
        return []
    rest = [c for c in deck if c not in H]
    Q = []
    for c in (ck(x) for x in R["reveal"]):
        if c in rest and c not in Q:
            Q.append(c)
        if len(Q) == 4:
            break
    miss = [c for c in rest if c not in Q]
    Q = Q + (miss if len(miss) == 1 else [None] * len(miss))
    ev = [(float(p[0]), 0, ck(p[1]), 0, int(p[2]), int(p[3])) for p in R["plays"]]
    if O is not None:
        ev += [(float(p[0]), 1, ck(p[1]), 0, sc.GRID_W - 1 - int(p[2]), sc.GRID_H - 1 - int(p[3])) for p in O["plays"]]
    ev.sort(key=lambda e: (e[0], e[1]))
    out = []
    j = 0
    for p in R["plays"]:
        C["plays"] += 1
        t, card, x, y = float(p[0]), ck(p[1]), int(p[2]), int(p[3])
        hand_cf, pend, next_cf, el, res = p[5], p[6], p[7], float(p[8]), float(p[9])
        if card not in H:
            C["drop_cycle_mismatch"] += 1
            C["drop_after_mismatch"] += len(R["plays"]) - j - 1
            break
        crf = [ck(c) for c, q in zip(hand_cf, pend) if c and not q]
        if not set(crf) <= set(H):
            C["check_crforge_hand_disagree"] += 1
        if any(pend):
            C["plays_with_pending_slot"] += 1
        elif ck(next_cf) != Q[0]:
            C["check_next_disagree"] += 1
        nxt = Q[0]
        if nxt is None:
            C["drop_next_unknown"] += 1
        else:
            e = _Ev()
            e.events = [q for q in ev if q[0] < t - 1e-9]
            elx = math.floor(max(0.0, el - res) + 1e-9)
            d = EventPolicyLive.sample(e, t, list(H), nxt, elx)
            d.update({"label": H.index(card), "card": card, "cell": (x, y), "is_hog26": set(H) <= HOG})
            out.append((d, (rec["seed"], k, t, j, deck_id, teacher_id)))
            C["rows"] += 1
            if j < 4:
                C["rows_first4_own_plays"] += 1
        sl = H.index(card)
        H[sl] = Q[0]
        Q = Q[1:] + [card]
        j += 1
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--vocab_ckpt", default=str(Path.home() / "katacr-reproduction" / "event_policy" / "out" / "pre_v3.pt"))
    a = p.parse_args()
    import torch
    vocab = Vocab(cards=torch.load(a.vocab_ckpt, map_location="cpu", weights_only=False)["vocab"])
    C = Counter()
    D, M = [], []
    per_run = {}
    tids = {"general": 0, "everlight": 1}
    for d in [x for x in a.runs.split(",") if x]:
        d = Path(d)
        info = json.loads((d / "fli_run.json").read_text())
        assert info["mode"] == "flfl", d
        c0 = C["rows"]
        for line in open(d / "games.jsonl"):
            rec = json.loads(line)
            C["games"] += 1
            if rec.get("fault"):
                C["games_fault"] += 1
                continue
            for k in (0, 1):
                R = rec["fl"][str(k)]
                C["fl_requests"] += R["requests"]
                C["crforge_refused"] += R["refused"]
                C["adapter_late_drop"] += int(R["adapter"].get("late_drop", 0))
                C["fl_errors"] += R["n_errors"]
                for dd, m in seat_rows(rec, k, C, info["deck"], tids[info["teacher"]]):
                    D.append(dd); M.append(m)
        per_run[d.name] = {"teacher": info["teacher"], "deck": info["deck"], "rows": C["rows"] - c0}
    A = tensorize(D, vocab)
    unk = int(((A["hand"] == 1).any(1) | (A["h_card"] == 1).any(1)).sum())
    A = {k: v.astype(DT[k]) for k, v in A.items()}
    Mm = np.array(M, dtype=np.float64).reshape(-1, 6)
    A.update({"seed": Mm[:, 0].astype(np.int64), "seat": Mm[:, 1].astype(np.int8), "t": Mm[:, 2].astype(np.float32),
              "play_idx": Mm[:, 3].astype(np.int16), "deck": Mm[:, 4].astype(np.int8), "teacher": Mm[:, 5].astype(np.int8)})
    np.savez(a.out, **A)
    st = dict(C)
    st["rows_with_unk_card"] = unk
    st["mapped_share_of_executed_plays"] = round(C["rows"] / max(1, C["plays"]), 4)
    st["per_run"] = per_run
    st["card_share"] = {c: round(n / max(1, len(D)), 3) for c, n in Counter(dd["card"] for dd in D).most_common()}
    Path(a.out).with_suffix(".stats.json").write_text(json.dumps(st, indent=1))
    print("FLI_PREP", a.out, json.dumps({k: v for k, v in st.items() if k not in ("per_run", "card_share")}), flush=True)


if __name__ == "__main__":
    main()
