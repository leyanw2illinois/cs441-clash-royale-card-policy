"""fl_hm (2026-12-11): shadow FirstLight on the user's seat (seat 0) of the crforge replay v3 (NEW file).

Used by rp_flshadow.py.  Each Shadow wraps a dg_fl.DGBatch (the dg shadow: it observes seat 0 through adapter v1,
records the plays the seat really executed into FL's own history / LSTM, and never acts in the game).  The model's act
call is wrapped (on this process's model object only) so that, besides the argmax decision FL would take, the full
step-0 output is kept: gate probabilities (wait / play), the candidate distribution (legal = FL's own masked
distribution; raw = softmax over the hand candidates without the legality mask) and, for every hand card, the location
distribution over the 18 x 32 grid (masked by the card's placement mask as FL's decoder does).  The wrapped act runs
exactly model.forward + model._select_action(sample=False), i.e. model.act.
Grids are stored in the SCREEN frame of the RoyaleAPI JSON: x 0..17 left to right, y 0..31 top to bottom, y = 0 the
opponent's king row; derived as model cell -> native (perspective flips) -> seat-0 tile (tile_of) -> (col, 31 - row).
"""
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

KR = Path.home() / "katacr-reproduction"
os.environ.setdefault("FL_ROOT", str(KR / "third_party" / "FirstLight_CR"))
for p_ in (os.environ["FL_ROOT"], str(KR / "third_party" / "fl_pylib"), str(KR / "sim" / "fl_adapter"),
           str(KR / "sim" / "tuning")):
    if p_ not in sys.path:
        sys.path.append(p_)

import torch                                                                   # noqa: E402
import dg_fl                                                                   # noqa: E402
from native_runner.training.v4.decoding import ShadowCandidateLegality         # noqa: E402
from native_runner.training.v4.model import _distribution                      # noqa: E402
from native_runner.training.v4.tensors import GATE_ACT, CANDIDATE_DEPLOY       # noqa: E402
from fl_seat import CARD_ID                                                    # noqa: E402

FLC = Path(os.environ["FL_ROOT"]) / "checkpoints"
CK = {"fl_general": FLC / "General" / "checkpoint-step-00000460.pt",
      "fl_spec2": FLC / "2_6hog_expert" / "hog26-specialist2.pt"}
FIX = ("mult", "pend", "events", "cards", "phase")          # adapter v1 (flt_run.py V1_FIX)


def _extras(m, mb, ctx):
    cand = mb.candidates
    sh = ShadowCandidateLegality(cand, m.config)
    legal = sh.candidate_mask()
    gl = m.gate_head(ctx.policy_context)
    gmask = torch.stack((torch.ones_like(legal[:, 0]), legal.any(dim=-1)), dim=-1)
    gp = _distribution(gl, mask=gmask, temperature=1.0, validate=False).probs
    dc = m._decoder_context(m.decoder_initial(ctx.policy_context), ctx.encoded)
    cl = m.candidate_logits(dc, ctx.encoded.candidate_memory)
    cp = _distribution(cl, mask=legal, temperature=1.0, validate=False).probs
    pl = sh.placement()
    C = cand.mask.shape[1]
    loc = []
    for c in range(C):
        ll, _ = m._location_logits(dc, ctx.encoded.candidate_memory[:, c], ctx.encoded.spatial_memory)
        loc.append(ll[0].float().cpu().numpy())
    f = lambda t: t[0].detach().float().cpu().numpy()
    return {"p_act": float(gp[0, GATE_ACT]), "gate_logits": f(gl).tolist(), "legal": f(legal) > 0.5,
            "present": f(cand.mask) > 0.5, "variant": f(cand.variant).astype(int), "slot": f(cand.native_hand_slot).astype(int),
            "card_id": f(cand.native_visible_card_id).astype(np.int64), "cl": f(cl), "cp": f(cp), "placement": f(pl) > 0.5,
            "loc": np.stack(loc), "cost": f(cand.cost), "elixir": float(cand.elixir[0])}


def _softmax_masked(ll, mask):
    z = np.where(mask, ll.astype(np.float64), -np.inf)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class Shadow:
    def __init__(self, name, schema, voc, deck0, opp_deck, flags0, seed, device):
        self.name, self.voc = name, list(voc)
        self.B = dg_fl.DGBatch(CK[name], device=device, fixes=set(FIX), adapter="fl_seat2:FLSeat2")
        self.G = self.B.game(schema, self.voc, 0, list(deck0), list(opp_deck), list(flags0), "rpsh-%s" % name, seed)
        self.win, self.rows, self.x, self.cache = [], [], None, {}
        self.chk = Counter()
        self.opp_seen = defaultdict(Counter)          # crforge row name -> Counter((card_id, gid, kind))
        self.opp_events = Counter()
        m = self.B.model

        def act_x(mb, st, episode_start=None, validate=True):
            ctx = m.forward(mb, st, episode_start=episode_start, validate=validate)
            self.x = _extras(m, mb, ctx)
            return m._select_action(mb, ctx, sample=False, validate=validate)
        m.act = act_x

    def add_play(self, tick, slot, cf, col, row):
        self.win.append((int(tick), (int(slot), cf, int(col), int(row))))

    def step(self, o, mask, tick, hand_cf, pend, units_by_id):
        self.x = None
        r = self.B.step_shadow([(self.G, o, mask, int(tick), self.win)])[0]
        self.win = []
        ob = self.G.last_ob
        if ob is not None:
            for e in ob.entities:
                if e.owner == 1:
                    u = units_by_id.get(e.entity_id - 1000)
                    self.opp_seen[u["name"] if u else "?"][(e.card_id, int(e.native_data_global_id), e.entity_kind)] += 1
            for ev in ob.events:
                if ev.event_type == "action_executed" and ev.owner == 1:
                    self.opp_events[str(ev.card_id)] += 1
        if r is None:
            return None
        x = self.x
        if x is None:
            self.chk["no_extras"] += 1
            return None
        persp = self.G.tz.perspective
        fx, fy = bool(persp.flip_x), bool(persp.flip_y)
        row = {"tick": int(tick), "p_act": x["p_act"], "gate_logits": x["gate_logits"], "hand": list(hand_cf),
               "pend": [int(p) for p in pend], "elixir_fl": x["elixir"], "flip": [fx, fy]}
        present, legal, var, slot = x["present"], x["legal"], x["variant"], x["slot"]
        idx = []
        for k in range(4):
            cs = [c for c in range(len(var)) if var[c] == CANDIDATE_DEPLOY and slot[c] == k and present[c]]
            idx.append(cs[0] if cs else None)
            if len(cs) > 1:
                self.chk["dup_slot_candidate"] += 1
        raw_l = np.array([x["cl"][c] if c is not None else -np.inf for c in idx], np.float64)
        pc_raw = np.zeros(4) if not np.isfinite(raw_l).any() else np.exp(raw_l - raw_l[np.isfinite(raw_l)].max())
        pc_raw = pc_raw / max(pc_raw.sum(), 1e-12)
        pc_leg = np.array([x["cp"][c] if c is not None and legal[c] else 0.0 for c in idx])
        other_legal = float(sum(x["cp"][c] for c in range(len(var)) if legal[c] and c not in idx))
        grids, src = np.zeros((4, 32, 18), np.float32), []
        for k, c in enumerate(idx):
            if c is None:
                src.append("no_candidate")
                continue
            cid = int(x["card_id"][c])
            if CARD_ID.get(hand_cf[k]) != cid:
                self.chk["card_id_mismatch"] += 1
            pm = x["placement"][c]
            if pm.any():
                self.cache[hand_cf[k]] = pm
                p, s_ = _softmax_masked(x["loc"][c], pm), "placement"
            elif hand_cf[k] in self.cache:
                p, s_ = _softmax_masked(x["loc"][c], self.cache[hand_cf[k]]), "cached_placement"
            else:
                p, s_ = _softmax_masked(x["loc"][c], np.ones_like(pm)), "unmasked"
            nat = p[:, ::-1] if fx else p                 # model [y][x] -> native [y][x]
            nat = nat[::-1, :] if fy else nat
            grids[k] = nat[::-1, ::-1]                    # native -> screen: x_s = 17 - nx, y_s = 31 - ny
            src.append(s_)
            self.chk["grid_" + s_] += 1
        row.update(cand=[None if c is None else int(c) for c in idx], legal=[bool(c is not None and legal[c]) for c in idx],
                   pc_legal=pc_leg.tolist(), pc_raw=pc_raw.tolist(), p_other_legal=other_legal, grid_src=src,
                   cost=[None if c is None else float(x["cost"][c]) for c in idx])
        play = next((a for a in r if a.get("kind") == "play_card"), None)
        if play is not None:
            col, rw = self.G.seat.tile_of(*[int(z) for z in play["target_grid"]])
            sx, sy = int(col), 31 - int(rw)
            sl = int(play["hand_slot"])
            row["act"] = [sl, hand_cf[sl] if 0 <= sl < 4 else None, sx, sy]
            g = grids[sl] if 0 <= sl < 4 else None
            if g is not None:
                ay, ax = np.unravel_index(int(np.argmax(g)), g.shape)
                self.chk["act_cell_eq_argmax" if (ax, ay) == (sx, sy) else "act_cell_ne_argmax"] += 1
            k_top = int(np.argmax(pc_leg)) if pc_leg.sum() > 0 else -1
            self.chk["act_slot_eq_top" if k_top == sl else "act_slot_ne_top"] += 1
            self.chk["act_with_p_act_gt_half" if row["p_act"] > 0.5 else "act_with_p_act_le_half"] += 1
        else:
            row["act"] = None
            self.chk["wait_with_p_act_le_half" if row["p_act"] <= 0.5 else "wait_with_p_act_gt_half"] += 1
        row["grids"] = grids.astype(np.float16)
        self.rows.append(row)
        return row

    def summary(self):
        return {"name": self.name, "ckpt": str(CK[self.name]), "fixes": list(FIX), "decisions": len(self.rows),
                "checks": dict(self.chk), "dg_rec": dict(self.B.rec), "dg_rec_err": list(self.B.rec_err),
                "adapter_stats": dict(self.G.seat.stats),
                "perspective": self.G.tz.perspective.to_dict() if self.G.tz is not None else None,
                "episode": self.G.seat.episode().to_dict(),
                "opp_seen": {k: [[list(map(str, kk)), n] for kk, n in v.items()] for k, v in self.opp_seen.items()},
                "opp_action_executed_card_ids": dict(self.opp_events)}
