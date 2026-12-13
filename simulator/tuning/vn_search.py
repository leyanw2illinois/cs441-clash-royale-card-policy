"""vn (2026-12-10) stage B: rollout search with a learned value net at the leaf (NEW file; rs_search only imported).

VSearcher = rs_search.Searcher whose rollout-end evaluation is
    leaf = (1 - alpha) * old_leaf + alpha * V(state at rollout end)         (G units; alpha 1 = V leaf, 0.5 = mix)
Rollouts that end the game keep the exact terminal value: V := G at the end (clipped to [-8, 8]).
V input = what vn_train.py trained on: the xi_r1 model input of the searching seat at the rollout end (history of
the rollout, hand / next / elixir / t from the observation; h_var / hand_var zeroed) + tower features.  _run is the
rs_search source with only its last loop replaced (patched from inspect.getsource, asserted to match once)."""
import inspect
import math
import sys
import textwrap
from pathlib import Path

import numpy as np
import torch

import rs_search as RS
import policy_batch as PB
import simcore as sc

EP = Path.home() / "katacr-reproduction" / "event_policy"
sys.path.insert(0, str(EP))
import vn_train as VT                 # noqa: E402
from eval_external import load_model  # noqa: E402

TK6 = ("own_left_hp", "own_right_hp", "own_king_hp", "enemy_left_hp", "enemy_right_hp", "enemy_king_hp")
_OLD = '''        for j, (a, c, r) in enumerate(tasks):
            S = st_[j]
            if not S["done"]:
                S["val"] = self.value(j, S["k"])
            res[a][c].append(S["val"][0])
            raw[a][c].append(S["val"][1])'''
_NEW = '''        self._leaf_end(tasks, st_, res, raw)'''


def _patched_run():
    src = textwrap.dedent(inspect.getsource(RS.Searcher._run))
    old = "\n".join(line[4:] if line.startswith("    ") else line for line in _OLD.split("\n"))
    new = "\n".join(line[4:] if line.startswith("    ") else line for line in _NEW.split("\n"))
    assert src.count(old) == 1, "rs_search._run changed; leaf patch does not apply"
    src = src.replace(old, new)
    ns = dict(RS.__dict__)
    exec(compile(src, "vn_search<_run>", "exec"), ns)
    return ns["_run"]


def load_vnet(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    trunk, vocab = load_model(ck["init"], dev)
    m = VT.VNet(trunk, int(ck["d"]), bool(ck["towers"])).to(dev)
    m.load_state_dict(ck["state"])
    return m.eval(), vocab


class VSearcher(RS.Searcher):
    def __init__(self, *a, vnet=None, vvocab=None, vsampler=None, alpha=1.0, **k):
        super().__init__(*a, **k)
        self.vnet, self.vvocab, self.vs, self.alpha = vnet, vvocab, vsampler, float(alpha)
        hx = lambda q: int(np.ravel(self.s.header[q])[0])
        self.T6 = [hx(q) for q in TK6]
        self.stats.update({"v_rows": 0, "v_fallback": 0, "v_s": 0.0, "v_terminal": 0})

    @torch.no_grad()
    def _vbatch(self, js_ks, hists):
        import time
        t0 = time.time()
        R = self.R
        samples, tw, ok = [], [], []
        for (j, k), h in zip(js_ks, hists):
            o = R.observations[j, k]
            ids = o[self.HAND]
            if (ids < 0).any():
                ok.append(False)
                continue
            hand = [sc.card_k(self.voc[int(c)]) for c in ids]
            self.vs.events = h.events
            d = self.vs.sample(o[self.Hd["tick"]] / 20.0, hand, sc.card_k(self.voc[int(o[self.Hd["next_card"]])]),
                               math.floor(o[self.Hd["elixir"]] / 10000.0 + 1e-9))
            d["is_hog26"] = set(hand) <= PB.HOG26_SET
            samples.append(d)
            tw.append([float(o[q]) for q in self.T6])
            ok.append(True)
        self.vs.events = []
        out = np.full(len(js_ks), np.nan, np.float32)
        if samples:
            A = PB.tensorize(samples, self.vvocab)
            idx = np.arange(len(samples))
            b = VT.to_batch(A, idx, self.vnet.head[0].weight.device)
            tf = torch.as_tensor(VT.tower_feats(np.asarray(tw, np.float32)), device=b["hand"].device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=b["hand"].is_cuda):
                v = self.vnet(b, tf)[0].float().cpu().numpy()
            out[np.array(ok)] = v
        self.stats["v_rows"] += len(samples)
        self.stats["v_fallback"] += len(js_ks) - len(samples)
        self.stats["v_s"] += time.time() - t0
        return out

    def _leaf_end(self, tasks, st_, res, raw):
        al = self.alpha
        pend = []
        for j, (a, c, r) in enumerate(tasks):
            S = st_[j]
            if S["done"]:
                self.stats["v_terminal"] += 1
                S["leaf"] = (1 - al) * S["val"][0] + al * float(np.clip(S["val"][1], -8, 8))
            else:
                S["val"] = self.value(j, S["k"])
                pend.append(j)
        if pend:
            V = self._vbatch([(j, st_[j]["k"]) for j in pend], [st_[j]["hs"][st_[j]["k"]] for j in pend])
            for j, v in zip(pend, V):
                S = st_[j]
                if not np.isfinite(v):
                    v = float(np.clip(S["val"][1], -8, 8))
                S["leaf"] = (1 - al) * S["val"][0] + al * float(v)
        for j, (a, c, r) in enumerate(tasks):
            res[a][c].append(st_[j]["leaf"])
            raw[a][c].append(st_[j]["val"][1])


VSearcher._run = _patched_run()
