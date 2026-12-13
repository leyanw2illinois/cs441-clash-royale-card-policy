"""vn2 (2026-12-10) stage B runner: vn_run.py with the vn2 leaf (NEW file; vn_run / vn_search imported, not changed).

Same arguments as vn_run.py; --vnet is a vn2_train checkpoint (mlp, v2 or v2f).  Leaf input at the rollout end:
vn2_common.feats (towers, crowns, G so far, t, both elixirs from the policy ctx, opponent-is-FL flag = 1 for --opp fl,
board from the rollout observation) + for v2 / v2f the xi_r1 model input; V = fitted baseline + residual."""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vn_run as VR             # noqa: E402
import vn_search as VS          # noqa: E402
import vn_train as VT           # noqa: E402
import vn2_common as C          # noqa: E402
import vn2_train as V2          # noqa: E402
import policy_batch as PB       # noqa: E402
import simcore as sc            # noqa: E402

FLF = [0]


def load_leaf(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    trunk, vocab = VT.load_model(ck["init"], dev)
    m = V2.Leaf(ck["model"], trunk if ck["model"] != "mlp" else None, int(ck["d"])).to(dev)
    m.load_state_dict(ck["state"])
    m.eval()
    m.coef = np.asarray(ck["coef"])
    return m, vocab


class VSearcher2(VS.VSearcher):
    @torch.no_grad()
    def _vbatch(self, js_ks, hists):
        t0 = time.time()
        R, m = self.R, self.vnet
        dev = next(m.head.parameters()).device
        samples, tw, ts, bf, ok = [], [], [], [], []
        for (j, k), h in zip(js_ks, hists):
            o = R.observations[j, k]
            ids = o[self.HAND]
            if (ids < 0).any():
                ok.append(False)
                continue
            hand = [sc.card_k(self.voc[int(c)]) for c in ids]
            t = o[self.Hd["tick"]] / 20.0
            self.vs.events = h.events
            d = self.vs.sample(t, hand, sc.card_k(self.voc[int(o[self.Hd["next_card"]])]),
                               math.floor(o[self.Hd["elixir"]] / 10000.0 + 1e-9))
            d["is_hog26"] = set(hand) <= PB.HOG26_SET
            samples.append(d)
            tw.append([float(o[q]) for q in self.T6])
            ts.append(float(t))
            n = int(o[self.Hd["entity_count"]])
            E = None
            if n:
                c = self.s.columns(o)
                E = {q: np.asarray(c[q][:n]) for q in ("kind", "side", "row", "hp")}
            bf.append(C.board_feats(E))
            ok.append(True)
        self.vs.events = []
        out = np.full(len(js_ks), np.nan, np.float32)
        if samples:
            A = PB.tensorize(samples, self.vvocab)
            Fx, g = C.feats(np.asarray(tw, np.float32), A["ctx"][:, 5] * 10, A["ctx"][:, 6] * 10, np.asarray(ts), FLF[0],
                            np.stack(bf))
            base = C.base_pred(m.coef, FLF[0], np.asarray(ts), g).astype(np.float32)
            b = VT.to_batch(A, np.arange(len(samples)), dev) if m.model != "mlp" else None
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=m.model != "mlp" and dev.type == "cuda"):
                v = m(b, torch.as_tensor(Fx, device=dev), torch.as_tensor(base, device=dev))[0].float().cpu().numpy()
            out[np.array(ok)] = v
        self.stats["v_rows"] += len(samples)
        self.stats["v_fallback"] += len(js_ks) - len(samples)
        self.stats["v_s"] += time.time() - t0
        return out


VS.load_vnet = load_leaf
VS.VSearcher = VSearcher2

if __name__ == "__main__":
    av = sys.argv
    FLF[0] = 1 if "--opp" in av and av[av.index("--opp") + 1] == "fl" else 0
    VR.main()
