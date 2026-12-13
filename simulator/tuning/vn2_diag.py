"""vn2 (2026-12-10) step 1: diagnose vn_v1 on its own data (out/vn/gen) -> out/vn2/diag.txt (NEW file)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vn_train as VT          # noqa: E402
import vn2_common as C         # noqa: E402

O = HERE / "out" / "vn2"


def main():
    O.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    A = VT.load_all(HERE / "out" / "vn" / "gen")
    ck = torch.load(HERE / "out" / "vn" / "ckpt" / "vn_v1.pt", map_location="cpu", weights_only=False)
    trunk, _ = VT.load_model(ck["init"], dev)
    m = VT.VNet(trunk, int(ck["d"]), bool(ck["towers"])).to(dev)
    m.load_state_dict(ck["state"])
    TF = VT.tower_feats(A["towers"].astype(np.float32))
    Gc = np.clip(A["G"], -8, 8)
    ho = (A["seed"] % 10) == 0
    rng = np.random.default_rng(0)
    tr = rng.choice(np.where(~ho)[0], 20000, replace=False)
    va = np.where(ho)[0]
    L = []
    for name, idx in (("train(20k sample)", tr), ("held-out", va)):
        p = VT.predict(m, A, TF, idx, dev)
        for gn, gv in (("FL", 1), ("mirror", 0)):
            k = A["grp"][idx] == gv
            y, q = Gc[idx][k], p[k]
            L.append("%-17s %-6s n %6d | target mean %+.2f sd %.2f | V mean %+.2f sd %.2f | MSE %.2f corr %.3f" % (
                name, gn, k.sum(), y.mean(), y.std(), q.mean(), q.std(), np.mean((y - q) ** 2), np.corrcoef(y, q)[0, 1]))
    # data checks
    g, co, ce = C.gso(A["towers"][:, :6])
    L.append("tower feature ranges: own/enemy hp/max min %.3f max %.3f; hp > max rows %d" % (
        TF[:, :6].min(), TF[:, :6].max(), int((A["towers"][:, :6] > np.array([C.PMAX, C.PMAX, C.KMAX] * 2)).sum())))
    for gn, gv in (("FL", 1), ("mirror", 0)):
        k = A["grp"] == gv
        key = A["seed"][k] * 2 + A["seat"][k]
        last = {}
        for i, kk in zip(np.where(k)[0], key):
            if kk not in last or A["t"][i] > A["t"][last[kk]]:
                last[kk] = i
        li = np.array(list(last.values()))
        L.append("%s: games(seat-games) %d, final G mean %+.2f sd %.2f, clipped %.3f, W/D/L %s | last traced row: G so far vs final G corr %.3f, mean |diff| %.2f, t_last mean %.0f" % (
            gn, len(li), A["G"][li].mean(), A["G"][li].std(), float((np.abs(A["G"][li]) > 8).mean()),
            np.bincount(A["wdl"][li], minlength=3).tolist(), np.corrcoef(g[li], A["G"][li])[0, 1],
            np.abs(g[li] - A["G"][li]).mean(), A["t"][li].mean()))
        if gv == 0:
            s0 = {int(A["seed"][i]): A["G"][i] for i in li if A["seat"][i] == 0}
            s1 = {int(A["seed"][i]): A["G"][i] for i in li if A["seat"][i] == 1}
            com = sorted(set(s0) & set(s1))
            L.append("mirror seat flip check: max |G(seat0) + G(seat1)| over %d games = %.4f" % (
                len(com), max(abs(s0[s] + s1[s]) for s in com)))
    txt = "\n".join(L)
    (O / "diag.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
