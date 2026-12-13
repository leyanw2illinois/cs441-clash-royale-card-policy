"""vn2 (2026-12-10): vn_gen.py with board features (NEW file; vn_gen imported, not changed).

Same arguments / outputs as vn_gen.py.  rows.npz "towers" gets 18 columns: the 10 tower values of vn_gen + the 8 board
features of vn2_common.board_feats (entities of the traced seat at the look, seat frame)."""
import numpy as np

import vn_gen as VG
import vn2_common as C


class TracePolicy2(VG.TracePolicy):
    def decide_batch(self, reqs):
        out = VG.BSBatchPolicy.decide_batch(self, reqs)
        A = VG.LAST["A"]
        for i, r in enumerate(reqs):
            key = (int(r["g"]), int(r["seat"]))
            self.cnt[key] += 1
            if self.cnt[key] % self.every:
                continue
            for k in VG.SAVE_KEYS:
                self.R[k].append(np.array(A[k][i]))
            self.R["towers"].append(np.concatenate([np.array(r["towers"], np.float32),
                                                    C.board_feats(r["board_raw"][0])]))
            self.R["t"].append(float(r["t_look"]))
            self.R["seed"].append(self.seed0 + key[0])
            self.R["seat"].append(key[1])
            self.R["deck"].append(self.decks[key[0]])
        return out


VG.TracePolicy = TracePolicy2

if __name__ == "__main__":
    VG.main()
