"""rs3 (2026-12-10): calibration for search gating (NEW file, measurement only).

  python rs3_cal.py [--games 8] [--seed0 294200]   -> out/rs3/prof/cal.json, cal.txt

Plain games (xi_r1 vs FirstLight General, mode off, rs3_run harness).  Seat 0's router asks the policy for its K6
candidate list at every decision (as the searcher would; the policy's own choice is unchanged) and records, for every
play decision (= every decision the rs3 searcher would search), the policy's probability of the card it picked (top-1 affordable card; read from the card model's output)
and p_play.  Output: count of play decisions per game and the quantiles of p_top1, i.e. which cutoff searches which
fraction of the decisions."""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np              # noqa: E402
import rs3_run as RR            # noqa: E402

OUT = HERE / "out" / "rs3" / "prof"
REC = []


def hook(pol):
    """Keep the card model's per-slot probabilities of the last decide call (rs_search drops them from d["cands"])."""
    if getattr(pol, "_p1hook", False):
        return
    cm = pol.pol.card_model
    orig = cm.all_placements
    pol._lg = []

    def w(b, _o=orig):
        r = _o(b)
        pol._lg.append(r[0].softmax(-1).float().cpu().numpy())
        return r
    cm.all_placements = w
    pol._p1hook = True


class CalRouter(RR.HogRouter):
    def decide_batch(self, reqs):
        pol = self.by_seat[self.ss]
        hook(pol)
        pol._lg.clear()
        idx = [i for i, r in enumerate(reqs) if int(r.get("seat", 0)) == self.ss]
        for i in idx:
            reqs[i]["want_cands"] = self.K
        out = super().decide_batch(reqs)
        P = np.concatenate(pol._lg) if pol._lg else None
        if P is None or len(P) != len(idx):
            return out
        for j, i in enumerate(idx):
            d = out[i]
            if d is not None and d.get("play") and d.get("slot_index") is not None:
                REC.append([int(reqs[i]["g"]), float(reqs[i]["t_look"]), float(P[j][int(d["slot_index"])]),
                            float(d.get("p_play", -1.0))])
        return out


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--games", type=int, default=8)
    p.add_argument("--seed0", type=int, default=294200)
    a = p.parse_args()
    assert 294200 <= a.seed0 and a.seed0 + a.games - 1 <= 294219
    RR.HogRouter = CalRouter
    sys.argv = ["rs3_run.py", "--name", "CAL%d" % a.seed0, "--mode", "off", "--games", str(a.games), "--seed0",
                str(a.seed0), "--outdir", str(OUT)]
    RR.main()
    P = np.array([r[2] for r in REC])
    qs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    cut = {"%.1f" % q: round(float(np.quantile(P, q)), 4) for q in qs}
    frac = {"%.2f" % c: round(float((P < c).mean()), 3) for c in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)}
    res = {"games": a.games, "play_decisions": len(REC), "per_game": round(len(REC) / a.games, 1),
           "p_top1_quantiles": cut, "share_below_cutoff": frac, "rec": REC}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cal.json").write_text(json.dumps(res))
    L = ["rs3 gating calibration: %d plain games, %d play decisions (%.1f per game)" % (a.games, len(REC), len(REC) / a.games),
         "p_top1 quantiles: %s" % cut, "share of play decisions with p_top1 < cutoff: %s" % frac]
    (OUT / "cal.txt").write_text("\n".join(L) + "\n")
    print("RS3_CAL_DONE\n" + "\n".join(L), flush=True)


if __name__ == "__main__":
    main()
