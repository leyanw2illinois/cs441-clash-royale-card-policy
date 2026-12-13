"""dissect (2026-12-11): input-blanking probe on FirstLight General (FL's own seat, games FL General vs xi_r1).

Runs flt_run.main unchanged except that flt_fl.FLBatch is replaced by ProbeFL. Before every FL decision the FL game
(tensorizer, recurrent state, adapter seat) is copied with rs3_fast.clone_fast. After the real step, a decision is probed
if FL played a card (all) or waited (with prob P_WAIT). A probe rebuilds the same observation from the copy, then
tensorizes it on 8 separate copies: full, and one input group neutralised at a time. All 8 go through one argmax
forward from the same pre-decision LSTM state. Rows go to out/dissect/probe_rows.jsonl.
Env: DISSECT_P_WAIT (default 0.10), DISSECT_MAX (default 2400 probed states).
"""
import dataclasses as dc
import json
import os
import random
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flt_run as FR                     # noqa: E402
from rs3_fast import clone_fast          # noqa: E402
from native_runner.training.v4.model import _distribution            # noqa: E402
from native_runner.training.v4.decoding import ShadowCandidateLegality, decode_action_sequence_v4  # noqa: E402
from native_runner.training.v4.tensors import (RecurrentPolicyStateV4, concatenate_padded_tensor_records,  # noqa: E402
                                               GATE_ACT, TARGET_GRID)

OUT = HERE / "out" / "dissect"
ROWS = OUT / os.environ.get("DISSECT_ROWS", "probe_rows.jsonl")
P_WAIT = float(os.environ.get("DISSECT_P_WAIT", "0.10"))
MAXN = int(os.environ.get("DISSECT_MAX", "2400"))
GROUPS = os.environ.get("DISSECT_GROUPS", "full,enemy_units,own_units,tower_hp,events,enemy_info,own_elixir,clock").split(",")
W = 18


def _players(ob, fn_own=None, fn_enemy=None):
    out = []
    for p in ob.players:
        if p.owner == ob.owner and fn_own:
            p = fn_own(p)
        elif p.owner != ob.owner and fn_enemy:
            p = fn_enemy(p)
        out.append(p)
    return tuple(out)


def neutral_obs(ob, g):
    me = ob.owner
    if g == "enemy_units":
        return dc.replace(ob, entities=tuple(e for e in ob.entities if not (e.owner is not None and e.owner != me)))
    if g == "own_units":
        return dc.replace(ob, entities=tuple(e for e in ob.entities if e.owner != me))
    if g == "tower_hp":
        tw = tuple(dc.replace(t, hitpoints=t.max_hitpoints) for t in ob.towers)
        return dc.replace(ob, towers=tw, players=_players(ob, lambda p: dc.replace(p, crowns=0), lambda p: dc.replace(p, crowns=0)))
    if g == "events":
        return dc.replace(ob, events=())
    if g == "enemy_info":
        return dc.replace(ob, opponent_belief=None, players=_players(ob, None, lambda p: dc.replace(
            p, hand=(), next_card=None, cycle=(), revealed_cards=(), elixir_exact=None, elixir_visible=None)))
    if g == "own_elixir":
        return dc.replace(ob, players=_players(ob, lambda p: dc.replace(p, elixir_exact=5.0, elixir_visible=5.0)))
    if g == "clock":
        return dc.replace(ob, time=dc.replace(ob.time, remaining_ms=240_000, elixir_multiplier=1.0), phase="normal")
    if g == "noop":
        return dc.replace(ob)
    if g == "clock_rem":
        return dc.replace(ob, time=dc.replace(ob.time, remaining_ms=240_000))
    if g == "clock_mult":
        return dc.replace(ob, time=dc.replace(ob.time, elixir_multiplier=1.0), phase="normal")
    return ob


def neutral_tz(Gv, g):
    tz = Gv.tz
    if g == "enemy_info":
        tz._opponent_revealed.clear()
        tz._opponent_evolution_revealed.clear()


def neutral_batch(hb, g):
    if g != "enemy_info":
        return hb
    # no tracker information: the encoding the tensorizer uses when it has no tracker ("unknown", [0, 10])
    ms = hb.match_scalars.clone()
    ms[:, 15] = 1.0
    ms[:, 16] = 1.0
    oc = hb.opponent_cards
    ids = torch.zeros_like(oc.card_vocab_id)
    ids[:, 8] = oc.card_vocab_id.new_tensor(UNK[0]) if UNK[0] is not None else ids[:, 8]
    mask = torch.zeros_like(oc.mask)
    mask[:, 8] = True
    rf = torch.zeros_like(oc.runtime_features)
    rf[:, 8, 15] = 1.0
    oc2 = dc.replace(oc, card_vocab_id=ids, runtime_form=torch.zeros_like(oc.runtime_form),
                     role_bits=torch.zeros_like(oc.role_bits), runtime_features=rf, mask=mask)
    return dc.replace(hb, match_scalars=ms, opponent_cards=oc2)


UNK = [None]


def first_joint(model, mb, ctx):
    """P over {wait} + {(candidate c, cell x)} for the first micro action, temperature 1 (as argmax act uses)."""
    cand = mb.candidates
    B, C = cand.mask.shape
    sh = ShadowCandidateLegality(cand, model.config)
    legal = sh.candidate_mask()
    gl = model.gate_head(ctx.policy_context)
    gm = torch.stack((torch.ones(B, dtype=torch.bool, device=gl.device), legal.any(-1)), -1)
    pg = _distribution(gl, mask=gm, temperature=1.0, validate=False).probs[:, GATE_ACT]
    dbase = model.decoder_initial(ctx.policy_context)
    dctx = model._decoder_context(dbase, ctx.encoded)
    pc = _distribution(model.candidate_logits(dctx, ctx.encoded.candidate_memory), mask=legal, temperature=1.0,
                       validate=False).probs
    pc = pc * legal
    pc = pc / pc.sum(-1, keepdim=True).clamp_min(1e-12)
    blocks = []
    for c in range(C):
        ci = torch.full((B,), c, dtype=torch.long, device=gl.device)
        mem = model._selected_candidate_memory(ctx.encoded.candidate_memory, ci)
        ll, _ = model._location_logits(dctx, mem, ctx.encoded.spatial_memory)
        pl = sh.selected_placement(ci).flatten(1)
        pd = _distribution(ll.flatten(1).float(), mask=pl, temperature=1.0, validate=False).probs
        grid = (cand.target_mode[:, c] == TARGET_GRID)
        one = torch.zeros_like(pd)
        one[:, 0] = 1.0
        pd = torch.where(grid[:, None], pd, one)
        blocks.append(pc[:, c:c + 1] * pd)
    joint = torch.cat([(1 - pg)[:, None]] + [pg[:, None] * b for b in blocks], dim=-1)
    return joint.float(), pg.float(), pc.float()


def counts(hb):
    out = {}
    for f in dc.fields(hb):
        v = getattr(hb, f.name)
        m = getattr(v, "mask", None)
        if torch.is_tensor(m):
            out[f.name] = int(m.sum())
    return out


class ProbeFL(FR.flt_fl.FLBatch):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.rng = random.Random(20261211)
        self.n_probe = 0
        self.n_seen = {"play": 0, "wait": 0}
        self.tp = {"clone": 0.0, "probe": 0.0}
        self.fh = open(ROWS, "a")

    @torch.inference_mode()
    def step(self, items):
        t0 = time.perf_counter()
        snaps = {}
        if self.n_probe < MAXN:
            for j, (G, of, mf, tick) in enumerate(items):
                if G.started and G.tz is not None:
                    snaps[j] = clone_fast(G, self)
        self.tp["clone"] += time.perf_counter() - t0
        out = super().step(items)
        t1 = time.perf_counter()
        sel = []
        for j, S in snaps.items():
            if out[j] is None or self.n_probe + len(sel) >= MAXN:
                continue
            play = len(out[j]) > 0 and "policy_wait_mode" not in json.dumps(out[j])
            self.n_seen["play" if play else "wait"] += 1
            if play or self.rng.random() < P_WAIT:
                sel.append((j, S, play))
        if sel:
            self._probe(items, out, sel)
        self.tp["probe"] += time.perf_counter() - t1
        return out

    def _probe(self, items, out, sel):
        hbs, Gs, meta = [], [], []
        for j, S, play in sel:
            G, of, mf, tick = items[j]
            ob = S._ob(of, mf)
            if UNK[0] is None:
                from native_runner.training.v4.catalog import UNKNOWN_CARD_VOCAB_ID
                UNK[0] = int(UNKNOWN_CARD_VOCAB_ID)
            for g in GROUPS:
                Gv = clone_fast(S, self)
                neutral_tz(Gv, g)
                obv = neutral_obs(ob, g)
                hb = neutral_batch(Gv.tz.tensorize(obv, validate=False), g)
                hbs.append(hb)
                Gs.append((Gv, obv))
            meta.append((j, S, play, ob))
        hb = concatenate_padded_tensor_records(tuple(hbs))
        n = len(GROUPS)
        st = RecurrentPolicyStateV4(hidden=torch.cat([S.state.hidden for _, S, _, _ in meta for _ in range(n)]),
                                    cell=torch.cat([S.state.cell for _, S, _, _ in meta for _ in range(n)]))
        es = torch.tensor([S.first for _, S, _, _ in meta for _ in range(n)], dtype=torch.bool, device=self.dev)
        mb = hb.to_model_input(self.dev)
        ctx = self.model.forward(mb, st, episode_start=es, validate=False)
        o = self.model._select_action(mb, ctx, sample=False, validate=False)
        joint, pg, pc = first_joint(self.model, mb, ctx)
        acts = o.actions.to("cpu")
        gate = acts.gate.tolist()
        ci = acts.candidate_index[:, 0].tolist()
        cell = acts.target_cell[:, 0].tolist()
        nmic = acts.micro_action_count.tolist()
        uid = mb.candidates.uid.cpu()
        for k, (j, S, play, ob) in enumerate(meta):
            base = k * n
            Gv, obv = Gs[base]
            try:
                dec = decode_action_sequence_v4(
                    acts, hb.candidates, row=base, observation=obv, catalog=Gv.tz.catalog, deck=Gv.tz.deck,
                    card_costs=Gv.tz.card_costs, ability_id_by_vocab_id=Gv.tz.ability_id_by_vocab_id,
                    horizontal_mirror=Gv.tz.perspective.horizontal_mirror,
                    hand_slot_permutation=Gv.tz.perspective.hand_slot_permutation, config=Gv.tz.config,
                    base_latency_ticks=1, base_latency_ms=0.0, validate=False)
                full_matches_real = [a.to_dict() for a in dec.actions] == out[j]
            except Exception as e:  # noqa: BLE001
                full_matches_real = "err:" + type(e).__name__
            p0 = joint[base]
            row = {"tick": int(ob.tick), "phase": str(ob.phase), "remaining_ms": ob.time.remaining_ms,
                   "real_play": bool(play), "full_matches_real": full_matches_real,
                   "n_entities": len(ob.entities), "n_events_obs": len(ob.events), "counts": counts(hbs[base]),
                   "v": {}}
            for gi, g in enumerate(GROUPS):
                b = base + gi
                q = joint[b]
                same_uid = bool(torch.equal(uid[base], uid[b]))
                tv = float(0.5 * (p0 - q).abs().sum()) if same_uid else None
                kl = float((p0 * (p0.clamp_min(1e-12).log() - q.clamp_min(1e-12).log())).sum()) if same_uid else None
                row["v"][g] = {"gate": int(gate[b]), "nmic": int(nmic[b]), "ci": int(ci[b]), "cell": int(cell[b]),
                               "p_act": round(float(pg[b]), 5), "tv": tv, "kl": kl,
                               "tv_gate": abs(float(pg[base]) - float(pg[b])), "same_uid": same_uid}
            self.fh.write(json.dumps(row) + "\n")
            self.n_probe += 1
        self.fh.flush()

    def timing(self):
        t = super().timing()
        t["probe"] = {"n_probe": self.n_probe, "seen": self.n_seen, "sec": {k: round(v, 1) for k, v in self.tp.items()}}
        return t


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    FR.flt_fl.FLBatch = ProbeFL
    FR.main()
