"""2026-12-09: log the cases where crforge closes an affordable, not-pending hand slot (FLSeatEv counter
cf_closed_affordable) during an Everlight dev game.  usage: python ev_probe_closed.py CKPT OUT G SEED0 (FL_BRANCH=everlight)"""
import sys
import numpy as np
import fl_seat_ev
orig = fl_seat_ev.FLSeatEv.observation
N = [0]
def obs(self, o, mask):
    tick = self.h(o, "tick")
    if tick >= 90 and N[0] < 40:
        mk = np.asarray(mask)
        hv, pend, cost = self.hs(o, "hand_card"), self.hs(o, "hand_pending"), self.hs(o, "hand_cost")
        el, res = self.h(o, "elixir") / 1e4, self.h(o, "elixir_reserved") / 1e4
        for sl in range(4):
            op = bool(mk[1 + sl * 576: 1 + (sl + 1) * 576].any())
            if hv[sl] >= 0 and not pend[sl] and cost[sl] <= el - res + 1e-6 and not op:
                N[0] += 1
                print("CL", tick, sl, self.voc[hv[sl]], cost[sl], round(el, 2), res, pend, "q", [(p["slot"], p["stick"]) for p in self.queue],
                      "infl", [(p["slot"], p["run"]) for p in self.inflight], "anyopen", bool(mk[1:].any()), "ow", self.h(o, "overtime"), flush=True)
    return orig(self, o, mask)
fl_seat_ev.FLSeatEv.observation = obs
import fl_exhibition
fl_exhibition.main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[3]) + 1, int(sys.argv[4]))
