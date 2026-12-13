"""2026-12-08 per-decision diagnostics for fl_exhibition.py (FL_DIAG=1): one json line per FL act.
Fields: g, tick, el (crforge elixir), res (reserved), pend (pending slots), een (crforge enemy elixir count),
gl (gate logits [wait, act]), pa (P(act) at T=1), req (FL's requested plays: card, slot, native grid, offset),
ex (executed: crforge slot, col, row in the seat frame, card), acc (crforge accepted the command),
sc (tensorizer match scalars 0..17), fc (argmax card / model-frame cell when the gate is forced to ACT; only when the
real gate said WAIT and a deploy candidate is legal), ne (entities in the observation), nev (events)."""
import json

import torch

from native_runner.training.v4.tensors import CANDIDATE_DEPLOY


class Diag:
    def __init__(self, svc, path):
        self.svc = svc
        self.f = open(path, "a")
        self.model = svc.loaded.model
        self.logits = None
        self.ctx = None
        self.rec = None
        self.model.gate_head.register_forward_hook(self._gate_hook)
        orig = self.model.forward

        def fwd(batch, state, **kw):
            c = orig(batch, state, **kw)
            self.ctx = (batch, c)
            return c
        self.model.forward = fwd

    def _gate_hook(self, mod, inp, out):
        self.logits = out.detach().float().reshape(-1).tolist()

    def before(self, g, tick, of, ob, schema):
        H = schema.header
        h = lambda k, i=0: int(of[H[k][i]])
        self.rec = {"g": g, "tick": tick, "el": h("elixir") / 1e4, "res": h("elixir_reserved") / 1e4,
                    "pend": [int(of[i]) for i in H["hand_pending"]], "een": h("enemy_elixir") / 1e4,
                    "ne": len(ob["entities"]), "nev": len(ob["events"])}

    def after(self, actions, a, info, fl):
        r = self.rec
        lg = self.logits
        r["gl"] = [round(x, 3) for x in lg] if lg else None
        if lg:
            r["pa"] = round(float(torch.softmax(torch.tensor(lg), 0)[1]), 4)
        r["req"] = [[x.get("card_id"), x.get("hand_slot"), x.get("target_grid"), x.get("execute_offset_ticks")]
                    for x in actions if x.get("kind") == "play_card"]
        r["ex"] = list(info) if info else None
        batch, ctx = self.ctx if self.ctx else (None, None)
        if batch is not None:
            r["sc"] = [round(float(x), 4) for x in batch.match_scalars[0].tolist()]
            if not r["req"]:
                try:
                    cand = batch.candidates
                    deploy_ok = bool(((cand.variant == CANDIDATE_DEPLOY) & cand.mask).any())
                    if deploy_ok:
                        with torch.inference_mode():
                            out = self.model.act_after_preselected_act(batch, ctx, validate=False)
                        ci = int(out.actions.candidate_index[0, 0])
                        cell = int(out.actions.target_cell[0, 0])
                        r["fc"] = [int(cand.native_visible_card_id[0, ci]), cell % 18, cell // 18]
                except Exception as e:  # diagnostics must never break a game
                    r["fc_err"] = type(e).__name__
        self.ctx = None
        if a:
            return                      # written by accepted()
        self.f.write(json.dumps(r) + "\n")

    def accepted(self, ok):
        if self.rec is not None:
            self.rec["acc"] = bool(ok)
            self.f.write(json.dumps(self.rec) + "\n")
            self.f.flush()
            self.rec = None
