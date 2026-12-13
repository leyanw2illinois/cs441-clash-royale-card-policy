"""flrank (2026-12-11): one FirstLight policy in its own process, driven over a pickle pipe by flr_run.py (NEW file).

  python flr_worker.py NAME DEVICE [b1]   (stdin / stdout = protocol; anything printed goes to stderr)
b1: every FL call is one game (FLBatch.step([item])), so each game is bitwise what the single-game in-process FLBatch
runner (flr_ref.py --engine batch --device cuda) produces; a padded multi-game batch flipped 1 of 24 argmax near-ties in
the first pilot (game 299003 seat 1, overtime).

The per-seat logic is fli_harness.py's FirstLight block, unchanged in content:
  every 5 ticks (one padded flt_fl.FLBatch call for all games of this worker): tick 0 start, < 90 observe, then act;
  v1 seat: to_crforge() at the decision; Everlight seat: plan() at the decision, due() every tick (if no action yet),
  submitted(ok) after the crforge step.  fl.step exceptions fall back to one call per game, as there.
Messages (dicts):
  {"op": "step", "res": [(slot, ok)], "new": [(slot, seat, seed)], "slots": [...], "ticks": [...], "obs": (n, D),
   "mask": (n, M)}  -> {"act": {slot: (action, card_cf, hand_slot, col, row)}}
  {"op": "end", "res": [...], "end": [slot, ...]}  -> {"rec": {slot: per-game record}}
  {"op": "quit"}
"res" (crforge's verdict on the commands this worker gave at the previous step) is always applied first.
"""
import hashlib
import os
import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME, DEVICE = sys.argv[1], sys.argv[2]
B1 = len(sys.argv) > 3 and sys.argv[3] == "b1"   # 2026-12-11: batch-size-1 FL calls (default since the rerun)
P_IN = os.fdopen(os.dup(0), "rb")
P_OUT = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)                                  # stray prints of any library -> stderr
sys.path.insert(0, str(HERE))
import flr_common as C                         # noqa: E402

C.setup_tree(NAME)
import numpy as np                             # noqa: E402
import torch                                   # noqa: E402
torch.set_num_threads(1)
import simcore as sc                           # noqa: E402,F401
import bs_harness as BH                        # noqa: E402  (adds the crforge site dir)
import flt_fl                                  # noqa: E402
NR = C.check_tree(NAME)
from crforge_env import LadderConfig, VectorBattle   # noqa: E402

POL = C.POL[NAME]


def send(x):
    pickle.dump(x, P_OUT, protocol=pickle.HIGHEST_PROTOCOL)
    P_OUT.flush()


def main():
    fl = flt_fl.FLBatch(POL["ckpt"], device=DEVICE, fixes=set(POL["fix"].split(",")), adapter=POL["adapter"])
    v = VectorBattle(1, 1, install=str(BH.INSTALL), tables=str(BH.TABLES),
                     config=LadderConfig(decision_ticks=1, max_ticks=int(C.MAX_SECONDS * 20)))
    s = v.schema
    voc = list(v.vocabulary)
    HAND = np.ravel(s.header["hand_card"]).astype(int)
    games = {}
    send({"ready": NAME, "native_runner": NR, "ckpt": str(POL["ckpt"]), "adapter": POL["adapter"],
          "fix": sorted(fl.fixes), "voc_n": len(voc), "voc_hash": hashlib.md5("\n".join(voc).encode()).hexdigest(), "pid": os.getpid(),
          "branch": os.environ.get("FL_BRANCH", ""), "jitter_env": os.environ.get("FL_EV_JITTER"), "b1": B1})
    t_fl = 0.0

    def apply_res(res):
        for slot, ok in res:
            G = games.get(slot)
            if G is None or G["pend"] is None:
                continue
            p = G["pend"]
            G["pend"] = None
            if G["ev"] and p is not None and p is not True:
                G["flg"].seat.submitted(p, bool(ok))
            if not ok:
                G["rec"]["refused"] += 1

    while True:
        try:
            m = pickle.load(P_IN)
        except EOFError:
            break
        op = m["op"]
        if op == "quit":
            send({"bye": True, "timing": fl.timing(), "t_fl": round(t_fl, 1)})
            break
        apply_res(m.get("res", ()))
        if op == "end":
            out = {}
            for slot in m["end"]:
                G = games.pop(slot)
                R = G["rec"]
                out[slot] = {"decisions": R["decisions"], "requests": R["requests"], "refused": R["refused"],
                             "adapter": dict(G["flg"].seat.stats), "n_errors": len(R["err"]), "errors": R["err"][:3]}
                G["flg"].end()
            send({"rec": out})
            continue
        assert op == "step", op
        for slot, seat, seed in m["new"]:
            assert slot not in games, ("slot busy", slot)
            flg = fl.game(s, voc, seat, C.DECK, C.DECK, C.FLAGS, C.episode_id(seed, seat), seed)
            games[slot] = {"flg": flg, "ev": hasattr(flg.seat, "plan"), "seat": seat, "seed": seed, "pend": None,
                           "rec": {"decisions": 0, "requests": 0, "refused": 0, "err": []}}
        slots, ticks, obs, mask = m["slots"], m["ticks"], m["obs"], m["mask"]
        act = {}
        t0 = time.time()
        items, who = [], []
        for j, slot in enumerate(slots):
            if ticks[j] % C.FL_TICKS == 0:
                items.append((games[slot]["flg"], obs[j], mask[j], int(ticks[j])))
                who.append(j)
        if items:
            try:
                if B1:                          # one model call per game: bitwise the single-game runner
                    res = [fl.step([it])[0] for it in items]
                else:
                    res = fl.step(items)
            except Exception:
                res = []
                for it, j in zip(items, who):
                    try:
                        res.append(fl.step([it])[0])
                    except Exception as e2:
                        res.append(None)
                        games[slots[j]]["rec"]["err"].append("t=%.2f %s: %s" % (it[3] / 20, type(e2).__name__,
                                                                                 str(e2)[:160]))
            for (Gf, of, mf, tk), j, r in zip(items, who, res):
                G = games[slots[j]]
                if r is None:
                    continue
                R = G["rec"]
                R["decisions"] += 1
                if any(a.get("kind") == "play_card" for a in r):
                    R["requests"] += 1
                if G["ev"]:
                    Gf.seat.plan(r, of, mf)
                else:
                    a, info = Gf.seat.to_crforge(r, of, mf)
                    if a:
                        act[slots[j]] = (int(a), voc[int(of[HAND[info[0]]])], int(info[0]), int(info[1]), int(info[2]))
                        G["pend"] = True
        for j, slot in enumerate(slots):                # Everlight: give due plays to crforge every tick
            G = games[slot]
            if not G["ev"] or not G["flg"].started or slot in act:
                continue
            of, mf = obs[j], mask[j]
            try:
                a, info, p = G["flg"].seat.due(of, mf)
                G["flg"].seat.pop_dropped()
            except Exception as e:
                G["rec"]["err"].append("t=%.2f %s: %s" % (ticks[j] / 20, type(e).__name__, str(e)[:160]))
                continue
            if a:
                act[slot] = (int(a), voc[int(of[HAND[info[0]]])], int(info[0]), int(info[1]), int(info[2]))
                G["pend"] = p if p is not None else True
        t_fl += time.time() - t0
        send({"act": act})


if __name__ == "__main__":
    main()
