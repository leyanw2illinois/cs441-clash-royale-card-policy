"""flt (2026-12-09): batched FirstLight opponent for many parallel crforge games (NEW file; fl_adapter/ is only imported).

Why in-process batching (not an inference server): per FL decision the CPU work (adapter observation ~2 ms, V4 tensorize
~3 ms, decode + record ~0.3 ms) is larger than the GPU work once batched (model.act 0.8 ms per decision at batch 64), so
the observation and tensorizer work has to be spread over several worker processes anyway; giving each worker its own
copy of the model (about 1 GB GPU) and batching that worker's games avoids an IPC hop that would have to ship the
padded V4 tensors (or the observations) between processes.

FLBatch(ckpt, device, fixes, adapter="fl_seat2:FLSeat2", roundtrip=False, sample=False)
  .game(schema, vocab, seat, deck_cf, opp_deck_cf, flags, episode_id, seed) -> FLGame
  .step(list of (FLGame, obs_row, mask_row, tick)) -> list of FL action lists (dicts as serve_policy returns them) or
        None (start / observe ticks).  Exactly the v1 PolicyService sequence per game: tick 0 (first call) start,
        tick < 90 observe (tensorize only), afterwards act: tensorize, one padded batch for all games of the call,
        model.act (argmax; sample_for_ppo_rollout with sample=True), per-row decode + record_action, LSTM state per game.
roundtrip=True sends every observation / episode through to_dict -> json -> from_mapping like the v1 RPC path.
The adapter class (module:Class in sim/fl_adapter or sim/tuning) and the checkpoint are parameters so another FL branch
(Everlight) can be dropped in.
"""
import importlib
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
FLA = HERE.parent / "fl_adapter"
if str(FLA) not in sys.path:
    sys.path.append(str(FLA))

from native_runner.contracts import EpisodeConfigV1, ObservationV1                          # noqa: E402
from native_runner.training.v4.policy_session import load_policy_v4                          # noqa: E402
from native_runner.training.v4.factory import build_episode_tensorizer_v4                    # noqa: E402
from native_runner.training.v4.decoding import decode_action_sequence_v4                     # noqa: E402
from native_runner.training.v4.expert import FIRST_POLICY_DECISION_TICK                      # noqa: E402
from native_runner.training.v4.tensors import RecurrentPolicyStateV4, concatenate_padded_tensor_records  # noqa: E402


def load_adapter(spec):
    mod, cls = spec.split(":")
    return getattr(importlib.import_module(mod), cls)


class FLGame:
    def __init__(self, owner, seat):
        self.B, self.seat = owner, seat
        self.tz = None
        self.state = None
        self.first = True
        self.started = False
        self.n_act = 0
        self.last_ob = None

    def _ob(self, of, mf):
        ob = self.seat.observation(of, mf)
        if self.B.roundtrip:
            ob = ObservationV1.from_mapping(json.loads(json.dumps(ob.to_dict())))
        return ob

    def end(self):
        if self.tz is not None:
            self.tz.end_episode()
        self.tz = None
        self.state = None


class FLBatch:
    def __init__(self, ckpt, device="cuda", fixes=None, adapter="fl_seat2:FLSeat2", roundtrip=False, sample=False):
        self.dev = torch.device(device)
        self.loaded = load_policy_v4(ckpt, device=self.dev)
        self.model = self.loaded.model
        self.ckpt = str(ckpt)
        self.adapter = adapter
        self.Seat = load_adapter(adapter)
        self.fixes = fixes
        self.roundtrip, self.sample = bool(roundtrip), bool(sample)
        self.t = {"obs": 0.0, "tensorize": 0.0, "model": 0.0, "decode": 0.0}
        self.n = {"act": 0, "calls": 0}

    def game(self, schema, vocab, seat, deck, opp_deck, flags, episode_id, seed):
        kw = {} if self.fixes is None else {"fixes": self.fixes}
        return FLGame(self, self.Seat(schema, vocab, seat, deck, opp_deck, flags, episode_id, seed, **kw))

    @torch.inference_mode()
    def step(self, items):
        out = [None] * len(items)
        act = []
        t0 = time.perf_counter()
        for j, (G, of, mf, tick) in enumerate(items):
            ob = G._ob(of, mf)
            G.last_ob = ob
            if not G.started:
                ep = G.seat.episode()
                if self.roundtrip:
                    ep = EpisodeConfigV1.from_mapping(json.loads(json.dumps(ep.to_dict())))
                el = float(of[G.seat.H["elixir"][0]]) / 1e4
                G.tz = build_episode_tensorizer_v4(ep, actor_owner=ob.owner)
                G.tz.start_episode(ob, initial_elixir={0: el, 1: el})
                G.state = self.model.initial_state(1, device=self.dev)
                G.started = True
            elif ob.tick < FIRST_POLICY_DECISION_TICK:
                G.tz.tensorize(ob, validate=False)
            else:
                act.append((j, G, ob))
        t1 = time.perf_counter()
        self.t["obs"] += t1 - t0
        if not act:
            return out
        hbs = [G.tz.tensorize(ob, validate=False) for _, G, ob in act]
        hb = hbs[0] if len(hbs) == 1 else concatenate_padded_tensor_records(tuple(hbs))
        t2 = time.perf_counter()
        st = RecurrentPolicyStateV4(hidden=torch.cat([G.state.hidden for _, G, _ in act]),
                                    cell=torch.cat([G.state.cell for _, G, _ in act]))
        es = torch.tensor([G.first for _, G, _ in act], dtype=torch.bool, device=self.dev)
        mb = hb.to_model_input(self.dev)
        if self.sample:
            o = self.model.sample_for_ppo_rollout(mb, st, episode_start=es, validate=False)
        else:
            o = self.model.act(mb, st, episode_start=es, validate=False)
        acts = o.actions.to("cpu")
        nh, nc = o.next_state.hidden, o.next_state.cell
        t3 = time.perf_counter()
        for i, (j, G, ob) in enumerate(act):
            tz = G.tz
            dec = decode_action_sequence_v4(
                acts, hb.candidates, row=i, observation=ob, catalog=tz.catalog, deck=tz.deck, card_costs=tz.card_costs,
                ability_id_by_vocab_id=tz.ability_id_by_vocab_id, horizontal_mirror=tz.perspective.horizontal_mirror,
                hand_slot_permutation=tz.perspective.hand_slot_permutation, config=tz.config, base_latency_ticks=1,
                base_latency_ms=0.0, validate=False)
            tz.record_action(acts, hb, row=i, validate=False)
            G.state = RecurrentPolicyStateV4(hidden=nh[i:i + 1].clone(), cell=nc[i:i + 1].clone())
            G.first = False
            G.n_act += 1
            out[j] = [a.to_dict() for a in dec.actions]
        t4 = time.perf_counter()
        self.t["tensorize"] += t2 - t1
        self.t["model"] += t3 - t2
        self.t["decode"] += t4 - t3
        self.n["act"] += len(act)
        self.n["calls"] += 1
        return out

    def timing(self):
        n = max(1, self.n["act"])
        return {"per_act_ms": {k: round(1000 * v / n, 3) for k, v in self.t.items()}, "acts": self.n["act"],
                "calls": self.n["calls"], "mean_batch": round(self.n["act"] / max(1, self.n["calls"]), 1)}
