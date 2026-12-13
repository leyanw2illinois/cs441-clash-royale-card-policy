"""rs3 (2026-12-10) step 3 generation: xi_gen.py (FL kind) with the best rs3 search arm as the expert (NEW file;
xi_gen / rs3_run / rs3_search are only imported).  "best response to a known opponent".

  python rs3_gen.py --arm R10|R20|R30|Fold [--cut P] --name N --games G --seed0 S --outdir DIR

00:3x update: R* searchers copy FL states with rs3_fast.clone_fast (same searches as clone_fl: 24/24 identical chosen
actions and values on the smoke T20 seeds, about 40x cheaper per copy).  --cut P (gating): a play decision is searched
only if the policy's probability of the card it picked (p_top1) is below P (0.40 = 31 % of play decisions in 8 plain
games); other decisions keep the policy's own choice and give no label row, exactly like an unsearched xi decision.

Same outputs as xi_gen.py (games.jsonl, labels.npz, searches.jsonl, xi_done.json) for --kind fl, card xi_r1, seeds
297000-297599, but the searcher is the rs3 arm's: R* = FLRollSearcher (FL's real network in the rollouts, fair fork,
horizon from the arm name), Fold = rs_search.Searcher with fli_ge rollouts (fair, H10).  The FL opponent is rs3_run.RegFL
(registry needed by FLRollSearcher; same network / adapter as the evaluation)."""
import copy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xi_gen as XG             # noqa: E402
import rs3_run as RR            # noqa: E402
import rs3_search as R3         # noqa: E402
import rs_search as RS          # noqa: E402
import rs3_fast as RF           # noqa: E402
import numpy as np              # noqa: E402
from rs2_run import RollPol     # noqa: E402

ARM = {"name": None, "cut": None}
CUR = {}
GATE = {"play": 0, "searched": 0}


class GatePol:
    """Proxy for the xi policy: after the policy decided, drop the candidate list (= no search, no label row) of play
    decisions whose picked-card probability is >= the cut."""

    def __init__(self, p, cut):
        self._p, self._cut = p, cut
        if not getattr(p, "_p1hook", False):
            cm = p.pol.card_model
            orig = cm.all_placements
            p._lg = []

            def w(b, _o=orig):
                r = _o(b)
                p._lg.append(r[0].softmax(-1).float().cpu().numpy())
                return r
            cm.all_placements = w
            p._p1hook = True

    def __getattr__(self, k):
        return getattr(self._p, k)

    def decide_batch(self, reqs, *a, **k):
        self._p._lg.clear()
        out = self._p.decide_batch(reqs, *a, **k)
        P = np.concatenate(self._p._lg) if self._p._lg else None
        ok = P is not None and len(P) == len(reqs)
        for i, d in enumerate(out):
            if d is None or not d.get("play") or not d.get("cands"):
                continue
            GATE["play"] += 1
            if ok and d.get("slot_index") is not None and float(P[i][int(d["slot_index"])]) >= self._cut:
                d.pop("cands", None)
                d.pop("_A", None)
            else:
                GATE["searched"] += 1
        return out


class GateRouter(XG.XIRouter):
    def __init__(self, pol, *a, **k):
        if ARM["cut"] is not None:
            pol = GatePol(pol, ARM["cut"])
        super().__init__(pol, *a, **k)


class GenSearcher:
    """Factory used in place of xi_gen.XISearcher (xi_gen builds the searcher before the FL batch exists)."""

    def __new__(cls, pol, dtk, n_slots, **kw):
        arm = ARM["name"]
        kw["mode"] = "fair"
        if arm == "Fold":
            kw["H"] = 10.0
            rp = RollPol(pol, RS.RSPolicy(XG.FR.resolve("fli_ge"), XG.FR.TIMING, pol.dev, mode="greedy"), 0)
            return RS.Searcher(rp, dtk, n_slots, **kw)
        kw["H"] = float(arm[1:])
        S = R3.FLRollSearcher(pol, n_slots, None, {}, CUR["seed0"], pre={}, check=0, **kw)
        CUR["searcher"] = S
        return S


class GenFL(RR.RegFL):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        S = CUR.get("searcher")
        if S is not None:
            fr = copy.copy(self)
            fr.t = {q: 0.0 for q in self.t}
            fr.n = {"act": 0, "calls": 0}
            S.fl, S.reg, S.pre = fr, self.reg, self.pre
            self.searcher = S


def main():
    av = sys.argv[1:]
    i = av.index("--arm")
    ARM["name"] = av[i + 1]
    del av[i:i + 2]
    assert ARM["name"] in ("R10", "R20", "R30", "Fold")
    if "--cut" in av:
        i = av.index("--cut")
        ARM["cut"] = float(av[i + 1])
        del av[i:i + 2]
    s0 = int(av[av.index("--seed0") + 1]); n = int(av[av.index("--games") + 1])
    assert 297000 <= s0 and s0 + n - 1 <= 297599, "rs3 generation seeds 297000-297599"
    CUR["seed0"] = s0
    XG.XISearcher = GenSearcher
    XG.XIRouter = GateRouter
    R3.clone_fl = RF.clone_fast
    import atexit
    atexit.register(lambda: print("RS3_GATE", ARM, GATE, flush=True))
    XG.FR.flt_fl.FLBatch = GenFL
    sys.argv = [sys.argv[0]] + av + ["--kind", "fl", "--card", "xi_r1", "--seed_lo", "297000", "--seed_hi", "297599"]
    XG.main()


if __name__ == "__main__":
    main()
