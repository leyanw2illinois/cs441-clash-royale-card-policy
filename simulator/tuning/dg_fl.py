"""dg (2026-12-10): FirstLight SHADOW for DAgger labels (NEW file; flt_fl.py / fl_adapter are only imported).

DGBatch(FLBatch) adds step_shadow(items): a FirstLight game (FLGame, any seat) that OBSERVES a seat it does not control.
items = [(FLGame, obs_row, mask_row, tick, window)], called on the same 5-tick grid as the real FL (tick % 5 == 0).
At every act tick (>= 90) it returns what FL would do there (decoded action dicts, as FLBatch.step), but its own
answer is NOT recorded as FL's previous action.  Instead, before the next observation is tensorized, the action the
seat really executed in the window [d, d + 5) of the last act tick d is recorded (window = [(source_tick,
(hand_slot, crforge card name, col, row))], built into an ActionSequenceV4 with FirstLight's own expert aligner
native_runner.training.v4.expert.build_expert_action_batch, then tz.record_action), so the shadow's history, LSTM
state and previous-action input follow the real trajectory.  Windows that cannot be aligned (e.g. the card was not
a legal candidate at d) are recorded as WAIT and counted in .rec.
"""
import json
import time
from collections import Counter

import torch

import flt_fl as F
from native_runner.contracts import ActionV1, ActionKind, TargetKind
from native_runner.training.v4.expert import build_expert_action_batch, TimedExpertActionV4
from fl_seat import CARD_ID


class DGBatch(F.FLBatch):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.rec = Counter()
        self.rec_err = []
        self.t["shadow"] = 0.0

    def _record(self, G, window):
        hb, d = G.sh_hb
        tz = G.tz
        own = tz.perspective.actor_owner
        acts = []
        if len(window) > 2:
            self.rec["window_gt2"] += 1
        for j, (stick, info) in enumerate(window[:2]):
            sl, vname, col, row = info
            cid = CARD_ID.get(vname)
            ax, ay = G.seat.nat_cell(int(col), int(row))
            a = ActionV1(owner=own, kind=ActionKind.PLAY_CARD, hand_slot=int(sl), card_id=cid,
                         target_kind=TargetKind.GRID, target_grid=(int(ax), int(ay)))
            st = int(stick)
            if not d <= st < d + 5:
                self.rec["window_tick_clamped"] += 1
                st = min(max(st, d), d + 4)
            acts.append(TimedExpertActionV4(source_tick=st, action=a, source_index=j))
        kw = dict(decision_ticks_by_row=[d], perspectives=[tz.perspective], config=tz.config, validate=False)
        try:
            seq = build_expert_action_batch(hb, [acts], **kw)
            self.rec["rec_act" if acts else "rec_wait"] += 1
        except Exception as e:
            self.rec["rec_fail_" + type(e).__name__] += 1
            if len(self.rec_err) < 8:
                self.rec_err.append("%s: %s" % (type(e).__name__, str(e)[:240]))
            seq = build_expert_action_batch(hb, [[]], **kw)
        tz.record_action(seq, hb, row=0, validate=False)

    @torch.inference_mode()
    def step_shadow(self, items):
        out = [None] * len(items)
        act = []
        t0 = time.perf_counter()
        for j, (G, of, mf, tick, window) in enumerate(items):
            ob = G._ob(of, mf)
            G.last_ob = ob
            if not G.started:
                ep = G.seat.episode()
                el = float(of[G.seat.H["elixir"][0]]) / 1e4
                G.tz = F.build_episode_tensorizer_v4(ep, actor_owner=ob.owner)
                G.tz.start_episode(ob, initial_elixir={0: el, 1: el})
                G.state = self.model.initial_state(1, device=self.dev)
                G.started = True
                G.sh_hb = None
            elif ob.tick < F.FIRST_POLICY_DECISION_TICK:
                G.tz.tensorize(ob, validate=False)
                if window:
                    self.rec["window_before_first_act"] += 1
            else:
                if getattr(G, "sh_hb", None) is not None:
                    self._record(G, window)
                elif window:
                    self.rec["window_before_first_act"] += 1
                act.append((j, G, ob))
        if act:
            hbs = [G.tz.tensorize(ob, validate=False) for _, G, ob in act]
            hb = hbs[0] if len(hbs) == 1 else F.concatenate_padded_tensor_records(tuple(hbs))
            st = F.RecurrentPolicyStateV4(hidden=torch.cat([G.state.hidden for _, G, _ in act]),
                                          cell=torch.cat([G.state.cell for _, G, _ in act]))
            es = torch.tensor([G.first for _, G, _ in act], dtype=torch.bool, device=self.dev)
            mb = hb.to_model_input(self.dev)
            if self.sample:
                o = self.model.sample_for_ppo_rollout(mb, st, episode_start=es, validate=False)
            else:
                o = self.model.act(mb, st, episode_start=es, validate=False)
            acts = o.actions.to("cpu")
            nh, nc = o.next_state.hidden, o.next_state.cell
            for i, (j, G, ob) in enumerate(act):
                tz = G.tz
                dec = F.decode_action_sequence_v4(
                    acts, hb.candidates, row=i, observation=ob, catalog=tz.catalog, deck=tz.deck,
                    card_costs=tz.card_costs, ability_id_by_vocab_id=tz.ability_id_by_vocab_id,
                    horizontal_mirror=tz.perspective.horizontal_mirror,
                    hand_slot_permutation=tz.perspective.hand_slot_permutation, config=tz.config,
                    base_latency_ticks=1, base_latency_ms=0.0, validate=False)
                G.sh_hb = (hbs[i], int(ob.tick))
                G.state = F.RecurrentPolicyStateV4(hidden=nh[i:i + 1].clone(), cell=nc[i:i + 1].clone())
                G.first = False
                G.n_act += 1
                out[j] = [a.to_dict() for a in dec.actions]
            self.rec["shadow_act"] += len(act)
        self.t["shadow"] += time.perf_counter() - t0
        return out
