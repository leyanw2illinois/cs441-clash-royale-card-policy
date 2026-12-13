"""hyb_trace (2026-12-12): replay ONE recorded hybrid game through hyb_harness.run, unchanged, and dump a per-tick trace
for the heatmap videos (NEW file; hyb_run / hyb_harness / bs_policy / dg_fl are only imported, never edited).

How it stays the same game: the game is played by HH.run itself, with the objects hyb_run.main builds (same specs,
DGBatch(spec2 / general, fixes V1, adapter fl_seat2:FLSeat2), BSBatchPolicy(xi_r1 + TIMING, greedy, seed0 = the
run's lo), arm, deck 0, threads 2).  Nothing the harness computes is replaced.  The trace is taken by observers:
  - crforge_env.VectorBattle -> a subclass whose step() first records the target env's observation (the one the
    harness has just decided on) and the harness's Game object (mode, counters, plays, pending command);
  - bs_harness.ModelSeat / DGBatch.game -> wrappers that find the harness's Game object for the target seed;
  - policy.decide_batch and policy.pol.card_model.all_placements -> pass-through wrappers that keep the timing
    head's p_play, the card softmax and the placement log-probs of the target game's request;
  - DGBatch(spec2).step_shadow, its model's act(), FirstLight's model._distribution -> pass-through wrappers that keep
    the gate / candidate / location distributions of the target row (the row is found through the target game's own
    tensor record in concatenate_padded_tensor_records; each FL record is checked against the action FL returned).
Every wrapper returns exactly what it got; the only side effects are extra GPU -> CPU copies.

Batching: GPU results can differ in the last bits with the batch composition, so a single-env replay may diverge.
--mode auto runs a single-env replay first and, if it does not reproduce the recorded row, re-runs this script with
--mode batch: the same seeds / envs as the recorded process (inferred from games.jsonl: the rows sharing the target's
seed - g offset were one process; n = min(envs, hi - start + 1), the queue ran --envs 32 --max_new 32) and traces only
the target env.

usage (from ~/katacr-reproduction/sim/tuning):
  python hyb_trace.py --run c_A_gen_c1 --seed 8102269 --tag gen_win_8102269 [--mode auto|single|batch]
     -> out/hyb/trace/<tag>.trace.json.gz, out/hyb/trace/<tag>_<mode>/{games.jsonl,meta.json,compare.txt}
  agent / opp / seat / rule / lo / hi come from out/hyb/runs/<run>/run.json (CLI flags override).
Prints the agent's and the opponent's plays (time, card, cell, who) next to the recorded row and a verdict line
TRACE_VERDICT <tag> <mode> REPRODUCED | DIVERGED.

Trace (gzip JSON, version 1):
  meta    run / seed / specs / mode / batch seeds / tau 0.055 / fl gate 0.5 / frame notes / flag bits / kinds
  names   entity row names (frames refer to them by index)
  frames  every --every ticks (default 2 = 0.1 s) + the final observation:
          {t, tick, mode 'A'|'D', el [agent, opp], hand [4 card or null], hpend [4 0/1], next, tw [6 hp], twmax [6],
           e [[id, side(0 agent,1 enemy), kind(1 char,2 tower,3 proj,4 area), name_idx, x, y, hp, max_hp, flags,
               deploy_ms, hp_src(0 agent view, 1 filled from the other seat, -1 unknown)]]}
          x, y: milli-tiles in the agent seat's frame (own king Y = 3000; display row = 32 - Y/1000).
  ours    one per free look of our model on the agent seat (decide_batch row):
          {t (look tick time), t_p (perception time), p (timing p_play), tau, hand, pc [4 card probs], pick (slot of
           the best affordable card, as greedy), card, cell [x, y] (its 3x3-window argmax among legal cells or the
           committed cell), legal_mass, heat [[cell_idx, p]] (raw placement probs of the pick >= heat_min, cell_idx =
           y*18+x in the agent cell frame), play (model wanted to play), reason, mode, sup (play suppressed: FL mode)}
  fl      one per FL decision (every 5 ticks from tick 90) of the shadow FL on the agent seat:
          {t, gate (P(ACT)), act (gate argmax), cards {card: p}, top, cell [x, y] (location argmax for the top
           candidate, agent cell frame), heat [[cell_idx, p]] (location probs of that candidate), mode, exec (FL's
           play was executed), ret [card, x, y] | null (what step_shadow returned), ok (derived == returned), row_src}
  plays   [{t, seat (0 agent / 1 opp), who ('model' | 'fl'), mode, card, x, y (agent cell frame), x_raw, y_raw}]
  events  [{t, type: 'commit' | 'dropped' | 'our_sup' | 'fl_sup' | 'clash' | 'refused', ...}]
  result  the trace run's games.jsonl row for the seed; check {reproduced, diffs, mode}
Cell frame: x = column 0..17 (left to right as the agent sees it), y = 0..31, 0 = enemy back line (sc.own_tile_to_cell).
Opponent plays are converted from the opponent's own cell frame (17 - x, 31 - y).
"""
import argparse
import gzip
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hyb_run as HR  # noqa: E402  (sets FL_ROOT / sys.path exactly as the recorded runs; main() is not run)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as TF  # noqa: E402
import simcore as sc  # noqa: E402
import bs_harness as BH  # noqa: E402
import hyb_harness as HH  # noqa: E402
import policy_batch as PB  # noqa: E402
import dg_fl  # noqa: E402
import crforge_env  # noqa: E402
from bs_policy import BSBatchPolicy  # noqa: E402
from ck_run_cfg import resolve, TIMING  # noqa: E402
from fl_seat import CARD_ID  # noqa: E402

RUNS = HERE / "out" / "hyb" / "runs"
TRACE = HERE / "out" / "hyb" / "trace"
ID2CF = {v: k for k, v in CARD_ID.items()}
GW, GH = sc.GRID_W, sc.GRID_H


def card_of_fl_id(cid):
    n = ID2CF.get(int(cid)) if cid is not None else None
    if n is None:
        return None
    try:
        return sc.card_k(n)
    except Exception:
        return n


def sparse(p, thr):
    p = np.asarray(p, np.float64).reshape(-1)
    idx = np.flatnonzero(p >= thr)
    return [[int(i), round(float(p[i]), 4)] for i in idx]


def find_game(depth=8):
    """The harness's Game object from the call stack (Game.__init__ builds ModelSeat / FL games)."""
    f = sys._getframe(2)
    for _ in range(depth):
        if f is None:
            break
        s_ = f.f_locals.get("self")
        if s_ is not None and type(s_).__name__ == "Game" and hasattr(s_, "seed"):
            return s_
        f = f.f_back
    return None


class Tracer:
    def __init__(self, seed, g_target, a, every, heat_min, spec_fl, fl_mode):
        self.seed, self.g, self.a, self.every, self.heat_min, self.spec_fl = int(seed), int(g_target), int(a), every, \
            heat_min, spec_fl
        self.fl_mode = fl_mode            # mode in which FL controls the hybrid seat ('D' for agent A), None otherwise
        self.G = None
        self.env = None
        self.v = None
        self.names, self.name_ix = [], {}
        self.frames, self.ours, self.fl, self.plays, self.events = [], [], [], [], []
        self.nplays = [0, 0]
        self.prev_m = {"our_sup": 0, "fl_sup": 0, "clash": 0, "dropped": 0}
        self.prev_ref = 0
        self.prev_pending = None
        self.final = False
        self.diag = Counter()
        self.perm = None
        self.idx = None

    # ------------------------------------------------------------------ registration
    def register(self, G):
        if G is not None and self.G is None and int(G.seed) == self.seed:
            self.G = G
            self.diag["game_registered"] += 1

    def on_reset(self, seeds):
        seeds = [int(x) for x in seeds]
        self.env = seeds.index(self.seed) if (self.seed in seeds and not self.final) else None

    def on_reset_env(self, i, seed):
        if seed == self.seed and not self.final:
            self.env = i
        elif i == self.env:
            self.env = None

    def _setup(self, v):
        s = v.schema
        hx = lambda k: int(np.ravel(s.header[k])[0])
        self.idx = {k: hx(k) for k in ("tick", "elixir", "next_card", "entity_count") + HH.CELL_KEYS + HH.MAXK}
        self.HAND = np.ravel(s.header["hand_card"]).astype(int)
        self.HPEND = np.ravel(s.header["hand_pending"]).astype(int)
        self.voc = list(v.vocabulary)
        self.ecols = [k for k in ("id", "side", "kind", "row", "x", "y", "hp", "max_hp", "flags", "deploy_ms")
                      if k in s.entity]

    def name(self, row):
        nm = self.voc[row] if 0 <= row < len(self.voc) else "?"
        j = self.name_ix.get(nm)
        if j is None:
            j = self.name_ix[nm] = len(self.names)
            self.names.append(nm)
        return j

    def ck(self, vid):
        if vid < 0:
            return None
        try:
            return sc.card_k(self.voc[int(vid)])
        except Exception:
            return self.voc[int(vid)]

    # ------------------------------------------------------------------ frames
    def frame(self, v, i, final=False):
        if self.idx is None:
            self._setup(v)
        I = self.idx
        s = v.schema
        o = v.observations[i, self.a]
        oo = v.observations[i, 1 - self.a]
        tick = int(o[I["tick"]])
        n = int(o[I["entity_count"]])
        E = []
        if n:
            c = s.columns(o)
            col = {k: np.asarray(c[k][:n]).astype(np.int64) for k in self.ecols}
            other = {}
            n2 = int(oo[I["entity_count"]])
            if n2:
                c2 = s.columns(oo)
                for j in range(n2):
                    other[int(c2["id"][j])] = (int(c2["hp"][j]), int(c2["max_hp"][j]), int(c2["kind"][j]))
            for j in range(n):
                hp, mx, src = int(col["hp"][j]), int(col["max_hp"][j]), 0
                if hp < 0 or mx < 0:
                    q = other.get(int(col["id"][j]))
                    if q is not None and q[2] == int(col["kind"][j]) and q[0] >= 0:
                        hp, mx, src = q[0], q[1], 1
                    else:
                        src = -1
                E.append([int(col["id"][j]), int(col["side"][j]), int(col["kind"][j]), self.name(int(col["row"][j])),
                          int(col["x"][j]), int(col["y"][j]), hp, mx, int(col["flags"][j]),
                          int(col["deploy_ms"][j]) if "deploy_ms" in col else 0, src])
        G = self.G
        self.frames.append({
            "t": round(tick / 20.0, 2), "tick": tick, "mode": G.mode if G is not None else None,
            "el": [round(float(o[I["elixir"]]) / 1e4, 3), round(float(oo[I["elixir"]]) / 1e4, 3)],
            "hand": [self.ck(int(x)) for x in o[self.HAND]], "hpend": [int(x) for x in o[self.HPEND]],
            "next": self.ck(int(o[I["next_card"]])),
            "tw": [int(o[I[q]]) for q in HH.CELL_KEYS], "twmax": [int(o[I[q]]) for q in HH.MAXK],
            "e": E, **({"final": 1} if final else {})})

    def collect(self, t_now):
        """New plays / counter changes of the harness's Game since the last call."""
        G = self.G
        if G is None:
            return
        for k in (0, 1):
            P = G.plays[k]
            for p in P[self.nplays[k]:]:
                t, card, x, y, src, md = p
                seat = 0 if k == self.a else 1
                xx, yy = (x, y) if seat == 0 else (GW - 1 - x, GH - 1 - y)
                self.plays.append({"t": t, "seat": seat, "who": src, "mode": md, "card": card, "x": int(xx),
                                   "y": int(yy), "x_raw": int(x), "y_raw": int(y)})
            self.nplays[k] = len(P)
        m = G.m
        if True:
            for key in ("our_sup", "fl_sup", "clash"):
                if m[key] > self.prev_m[key]:
                    self.events.append({"t": t_now, "type": key, "n": m[key] - self.prev_m[key]})
            if m["dropped"] > self.prev_m["dropped"]:
                P = self.prev_pending or {}
                self.events.append({"t": t_now, "type": "dropped", "card": P.get("card"), "x": P.get("x"),
                                    "y": P.get("y"), "t_look": P.get("t_look")})
        if G.refused[self.a] > self.prev_ref:
            self.events.append({"t": t_now, "type": "refused"})
        self.prev_ref = G.refused[self.a]
        self.prev_m = {k: m[k] for k in ("our_sup", "fl_sup", "clash", "dropped")}
        S = G.S.get(self.a) if hasattr(G, "S") else None
        pend = getattr(getattr(S, "sched", None), "pending", None) if S is not None else None
        if pend is not None and pend is not self.prev_pending:
            self.events.append({"t": t_now, "type": "commit", "card": pend.get("card"), "x": pend.get("x"),
                                "y": pend.get("y"), "t_look": pend.get("t_look"), "submit_t": pend.get("submit_t")})
        self.prev_pending = pend

    def pre_step(self, v):
        if self.env is None or self.G is None or self.final:
            return
        i = self.env
        if self.idx is None:
            self._setup(v)
        tick = int(v.observations[i, self.a, self.idx["tick"]])
        self.collect(round(tick / 20.0, 2))
        if tick % self.every == 0:
            self.frame(v, i)

    def post_step(self, v):
        if self.env is None or self.G is None or self.final:
            return
        if v.dones[self.env]:
            self.frame(v, self.env, final=True)
            self.final = True

    # ------------------------------------------------------------------ our model
    @torch.no_grad()
    def on_ours(self, reqs, out, ap):
        if self.G is None:
            return
        logits, lp = ap
        for i, r in enumerate(reqs):
            if int(r["g"]) != self.g or int(r["seat"]) != self.a:
                continue
            d = out[i]
            pc = logits[i].float().softmax(-1).cpu().numpy()
            hand, el = r["hand"], r["elixir"]
            pick = None
            for k in np.argsort(-pc):
                if el is None or float(el) >= PB.cost_of(hand[k]):
                    pick = int(k)
                    break
            rec = {"t": round(float(r["t_look"]), 2), "t_p": round(float(r["t"]), 2), "p": round(float(d["p_play"]), 5),
                   "tau": float(d["tau"]), "hand": list(hand), "pc": [round(float(q), 4) for q in pc], "pick": pick,
                   "card": hand[pick] if pick is not None else None, "cell": None, "legal_mass": None, "heat": [],
                   "play": bool(d["play"]), "reason": d["reason"], "mode": self.G.mode, "el": el}
            if pick is not None:
                p = lp[i, pick].float().exp().reshape(PB.H, PB.W)
                m = np.ascontiguousarray(r["legal"](hand[pick]), dtype=bool)
                rec["heat"] = sparse(p.cpu().numpy(), self.heat_min)
                rec["legal_mass"] = round(float(p.cpu().numpy()[m].sum()), 4)
                if m.any():
                    sc_ = TF.avg_pool2d(p.view(1, 1, PB.H, PB.W), 3, 1, 1, count_include_pad=True) + 1e-6 * p.view(
                        1, 1, PB.H, PB.W)
                    mk = torch.as_tensor(m, device=sc_.device).view(1, 1, PB.H, PB.W)
                    cell = int(torch.where(mk, sc_, torch.full_like(sc_, -1.0)).view(-1).argmax())
                    rec["cell"] = [cell % PB.W, cell // PB.W]
            if d["play"]:
                rec["card"], rec["cell"] = d["card"], [int(d["x"]), int(d["y"])]
            rec["sup"] = bool(d["play"]) and self.fl_mode is not None and self.G.mode == self.fl_mode
            self.ours.append(rec)
            self.diag["ours_records"] += 1

    # ------------------------------------------------------------------ FirstLight
    def fl_perm(self, Gf):
        """model-grid cell (gy * 18 + gx) -> agent cell index (y * 18 + x)."""
        if self.perm is None:
            pers = Gf.tz.perspective
            perm = np.zeros(GW * GH, np.int64)
            for gy in range(GH):
                for gx in range(GW):
                    nx, ny = pers._grid([gx, gy])
                    col, row = Gf.seat.tile_of(int(nx), int(ny))
                    x, y = sc.own_tile_to_cell(col, row)
                    perm[gy * GW + gx] = y * GW + x
            self.perm = perm
        return self.perm

    def on_fl(self, items, res, j, cap, tick):
        G, Gf = self.G, items[j][0]
        acts = cap["acts"]
        if not acts:
            self.diag["fl_no_act_call"] += 1
            return
        row, row_src, A = None, None, None
        hb_id = cap["hb_ids"][-1] if cap["hb_ids"] else None
        if hb_id is not None:
            for ids in cap["cats"]:
                if hb_id in ids:
                    row, row_src = ids.index(hb_id), "concat"
                    A = next((a for a in acts if a["B"] == len(ids)), None)
                    break
        if row is None and len(acts) == 1 and acts[0]["B"] == 1:
            row, row_src, A = 0, "single", acts[0]
        if row is None:  # all active games step in lockstep: rank of the target among items at an act tick
            act_items = [q for q in range(len(items)) if items[q][3] >= 90]
            if j in act_items:
                row, row_src = act_items.index(j), "rank"
                A = next((a for a in acts if a["B"] == len(act_items)), acts[-1])
        if row is None or A is None:
            self.diag["fl_row_unknown"] += 1
            return
        c0, c1 = A["calls"]
        calls = cap["calls"][c0:c1]
        if len(calls) < 3 or calls[0].shape[1] != 2 or calls[2].shape[1] != GW * GH:
            self.diag["fl_calls_unexpected"] += 1
            return
        pg, pcand, ploc = calls[0][row].numpy(), calls[1][row].numpy(), calls[2][row].numpy()
        cat = Gf.tz.catalog
        cards = {}
        cm = A["cmask"][row].numpy().astype(bool)
        vid = A["vid"][row].numpy()
        cand_card = []
        for c in range(len(pcand)):
            nm = None
            if c < len(cm) and cm[c]:
                try:
                    nm = card_of_fl_id(cat.raw_card_id(int(vid[c])))
                except Exception:
                    nm = "vid%d" % int(vid[c])
                cards[nm] = round(cards.get(nm, 0.0) + float(pcand[c]), 4)
            cand_card.append(nm)
        top_c = int(np.argmax(pcand))
        perm = self.fl_perm(Gf)
        loc = np.zeros(GW * GH)
        loc[perm] = ploc
        cell_m = int(np.argmax(ploc))
        cell = int(perm[cell_m])
        gate_act = int(np.argmax(pg)) == 1
        # what the model returned for this row (argmax decode) and what step_shadow returned to the harness
        ok_model = (int(A["gate"][row]) == int(gate_act)) and (
            not gate_act or (int(A["cidx"][row, 0]) == top_c and int(A["tcell"][row, 0]) == cell_m))
        ret = None
        r = res[j] if res is not None and j < len(res) else None
        if r:
            pl = [x for x in r if x.get("kind") == "play_card"]
            if pl:
                nx, ny = pl[0]["target_grid"]
                col, row_ = Gf.seat.tile_of(int(nx), int(ny))
                x, y = sc.own_tile_to_cell(col, row_)
                ret = [card_of_fl_id(pl[0].get("card_id")), int(x), int(y)]
        ok_ret = (ret is None) == (not gate_act) and (
            ret is None or (ret[0] == cand_card[top_c] and ret[1] == cell % GW and ret[2] == cell // GW))
        self.fl.append({"t": round(tick / 20.0, 2), "gate": round(float(pg[1]), 5), "act": gate_act, "cards": cards,
                        "top": cand_card[top_c], "cell": [cell % GW, cell // GW], "heat": sparse(loc, self.heat_min),
                        "mode": G.mode, "exec": bool(ret) and G.mode == self.fl_mode, "ret": ret, "ok": bool(ok_model and ok_ret),
                        "row_src": row_src})
        self.diag["fl_records"] += 1
        self.diag["fl_ok" if ok_model and ok_ret else "fl_mismatch"] += 1


# ---------------------------------------------------------------------------------------------- hooks
FCAP = {"on": False, "in": 0, "calls": [], "acts": [], "cats": [], "hb_ids": []}


def install_global_hooks(TR):
    import native_runner.training.v4.model as FLM
    _VB = crforge_env.VectorBattle

    class TracedVB(_VB):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            TR.v = self

        def reset(self, seeds, *a, **k):
            r = super().reset(seeds, *a, **k)
            TR.on_reset(seeds)
            return r

        def reset_env(self, index, seed):
            r = super().reset_env(index, seed)
            TR.on_reset_env(int(index), int(seed))
            return r

        def step(self, actions=None):
            try:
                TR.pre_step(self)
            except Exception as e:  # an observer bug must not stop or change the game
                TR.diag["pre_step_error:" + type(e).__name__] += 1
                if TR.diag["pre_step_error:" + type(e).__name__] == 1:
                    print("pre_step error (first):", repr(e)[:300], flush=True)
            r = super().step(actions)
            try:
                TR.post_step(self)
            except Exception as e:
                TR.diag["post_step_error:" + type(e).__name__] += 1
            return r

    crforge_env.VectorBattle = TracedVB

    _MS = BH.ModelSeat

    def ModelSeatT(*a, **k):
        ms = _MS(*a, **k)
        TR.register(find_game())
        return ms
    BH.ModelSeat = ModelSeatT

    _dist = FLM._distribution

    def dist_w(logits, *a, **k):
        d = _dist(logits, *a, **k)
        if FCAP["on"] and FCAP["in"]:
            FCAP["calls"].append(d.probs.detach().float().cpu())
        return d
    FLM._distribution = dist_w

    mods = [dg_fl]
    try:
        import flt_fl
        mods.append(flt_fl)
    except Exception:
        pass
    for mod in mods:
        f0 = getattr(mod, "concatenate_padded_tensor_records", None)
        if f0 is None:
            continue

        def cat_w(recs, *a, _f0=f0, **k):
            if FCAP["on"]:
                FCAP["cats"].append([id(r) for r in recs])
            return _f0(recs, *a, **k)
        mod.concatenate_padded_tensor_records = cat_w


def install_instance_hooks(TR, fls, policy):
    for nm, fl in fls.items():
        g0 = fl.game

        def game_w(*a, _g0=g0, **k):
            Gf = _g0(*a, **k)
            TR.register(find_game())
            return Gf
        fl.game = game_w
        if nm != TR.spec_fl:
            continue
        mdl = getattr(fl, "model", None)
        if mdl is None:
            mdl = getattr(getattr(fl, "loaded", None), "model", None)
        for meth in ("act", "sample_for_ppo_rollout", "act_after_preselected_act", "sample_after_preselected_act"):
            orig = getattr(mdl, meth, None) if mdl is not None else None
            if orig is None:
                continue

            def act_w(*a, _o=orig, _n=meth, **k):
                FCAP["in"] += 1
                n0 = len(FCAP["calls"])
                try:
                    out = _o(*a, **k)
                finally:
                    FCAP["in"] -= 1
                if FCAP["on"]:
                    batch = a[0] if a else k.get("batch")
                    cand = batch.candidates
                    FCAP["acts"].append({"meth": _n, "calls": (n0, len(FCAP["calls"])), "B": int(cand.mask.shape[0]),
                                         "vid": cand.visible_card_vocab_id.detach().cpu(),
                                         "cmask": cand.mask.detach().cpu(),
                                         "gate": out.actions.gate.detach().cpu(),
                                         "cidx": out.actions.candidate_index.detach().cpu(),
                                         "tcell": out.actions.target_cell.detach().cpu()})
                return out
            setattr(mdl, meth, act_w)
        s0 = fl.step_shadow

        def shadow_w(items, _s0=s0):
            G = TR.G
            Gf = G.F.get(TR.a) if (G is not None and not TR.final) else None
            j = next((q for q, it in enumerate(items) if it[0] is Gf), None) if Gf is not None else None
            if j is None:
                return _s0(items)
            tz = getattr(Gf, "tz", None)
            if tz is not None and not getattr(tz, "_hyb_trace_wrapped", False):
                t0 = tz.tensorize

                def tens_w(*a, _t0=t0, **k):
                    rec = _t0(*a, **k)
                    if FCAP["on"]:
                        FCAP["hb_ids"].append(id(rec))
                    return rec
                tz.tensorize = tens_w
                tz._hyb_trace_wrapped = True
            FCAP.update(on=True, calls=[], acts=[], cats=[], hb_ids=[])
            try:
                res = _s0(items)
            finally:
                FCAP["on"] = False
            try:
                TR.on_fl(items, res, j, dict(FCAP), int(items[j][3]))
            except Exception as e:  # never let the observer change the game
                TR.diag["fl_hook_error:" + type(e).__name__] += 1
                if TR.diag["fl_hook_error:" + type(e).__name__] == 1:
                    print("fl hook error (first):", repr(e)[:300], flush=True)
            # the tensorize wrapper might be installed only now (tz is built at the first call)
            tz = getattr(Gf, "tz", None)
            if tz is not None and not getattr(tz, "_hyb_trace_wrapped", False):
                t0 = tz.tensorize

                def tens_w2(*a, _t0=t0, **k):
                    rec = _t0(*a, **k)
                    if FCAP["on"]:
                        FCAP["hb_ids"].append(id(rec))
                    return rec
                tz.tensorize = tens_w2
                tz._hyb_trace_wrapped = True
            return res
        fl.step_shadow = shadow_w

    if policy is not None:
        cm = policy.pol.card_model
        ap0 = cm.all_placements
        cap = {}

        def ap_w(*a, **k):
            r = ap0(*a, **k)
            cap["ap"] = r
            return r
        cm.all_placements = ap_w
        d0 = policy.decide_batch

        def dec_w(reqs):
            cap.clear()
            out = d0(reqs)
            if reqs and "ap" in cap:
                try:
                    TR.on_ours(reqs, out, cap["ap"])
                except Exception as e:
                    TR.diag["ours_hook_error:" + type(e).__name__] += 1
                    if TR.diag["ours_hook_error:" + type(e).__name__] == 1:
                        print("ours hook error (first):", repr(e)[:300], flush=True)
            return out
        policy.decide_batch = dec_w


# ---------------------------------------------------------------------------------------------- compare
def fmt_play(p):
    return "%7.2f %-11s (%2d,%2d) %-5s %s" % (p[0], p[1], p[2], p[3], p[4], p[5] if p[5] is not None else "")


def compare(rec, ref):
    diffs = []
    for k in ("result", "winner", "t_end", "crowns_for", "crowns_against", "towers_end"):
        if rec.get(k) != ref.get(k):
            diffs.append("%s: trace %s recorded %s" % (k, rec.get(k), ref.get(k)))
    for k in ("plays", "opp_plays"):
        a, b = rec.get(k, []), ref.get(k, [])
        if a != b:
            n = next((q for q in range(min(len(a), len(b))) if a[q] != b[q]), min(len(a), len(b)))
            diffs.append("%s: first difference at #%d of %d / %d: trace %s | recorded %s" % (
                k, n, len(a), len(b), a[n] if n < len(a) else None, b[n] if n < len(b) else None))
    return diffs


def side_by_side(rec, ref):
    lines = []
    for k in ("plays", "opp_plays"):
        a, b = rec.get(k, []), ref.get(k, [])
        lines.append("== %s (trace %d, recorded %d)" % (k, len(a), len(b)))
        for q in range(max(len(a), len(b))):
            x = fmt_play(a[q]) if q < len(a) else "-"
            y = fmt_play(b[q]) if q < len(b) else "-"
            lines.append("%s %-44s | %s" % ("  " if (q < len(a) and q < len(b) and a[q] == b[q]) else "!!", x, y))
    lines.append("result trace %s / recorded %s, t_end %s / %s, crowns %s:%s / %s:%s" % (
        rec.get("result"), ref.get("result"), rec.get("t_end"), ref.get("t_end"), rec.get("crowns_for"),
        rec.get("crowns_against"), ref.get("crowns_for"), ref.get("crowns_against")))
    return lines


# ---------------------------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--run", required=True, help="recorded run dir under out/hyb/runs")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--mode", default="auto", choices=["auto", "single", "batch"])
    p.add_argument("--agent", choices=sorted(HR.AGENTS))
    p.add_argument("--opp", choices=sorted(HR.OPPS))
    p.add_argument("--seat", type=int, choices=[0, 1])
    p.add_argument("--rule", type=int, choices=[16000, 19000])
    p.add_argument("--lo", type=int, help="the run's --lo (policy seed0); default run.json")
    p.add_argument("--hi", type=int)
    p.add_argument("--envs", type=int, default=32, help="--envs of the recorded process (queue: 32)")
    p.add_argument("--max_new", type=int, default=32, help="--max_new of the recorded process (queue: 32)")
    p.add_argument("--batch_start", type=int, help="override the inferred first seed of the recorded process")
    p.add_argument("--batch_n", type=int, help="override the inferred number of seeds of the recorded process")
    p.add_argument("--every", type=int, default=2)
    p.add_argument("--heat_min", type=float, default=0.002)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()

    rd = RUNS / a.run
    rj = json.load(open(rd / "run.json")) if (rd / "run.json").is_file() else {}
    agent = a.agent or rj.get("agent")
    opp = a.opp or rj.get("opp")
    seat = a.seat if a.seat is not None else rj.get("seat")
    rule = a.rule or rj.get("rule")
    lo = a.lo if a.lo is not None else rj.get("lo")
    hi = a.hi if a.hi is not None else rj.get("hi")
    assert None not in (agent, opp, seat, rule, lo, hi), "run.json missing: give --agent --opp --seat --rule --lo --hi"
    rows = []
    for line in open(rd / "games.jsonl"):
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    ref = next(r for r in rows if r["seed"] == a.seed)
    off = a.seed - int(ref["g"])
    grp = sorted(r["seed"] for r in rows if r["seed"] - int(r["g"]) == off)
    b_start = a.batch_start if a.batch_start is not None else off
    b_n = a.batch_n or min(a.max_new if a.max_new > 0 else 10 ** 9, hi - b_start + 1)
    print("recorded: run %s seed %d g %d -> process start %d, rows with that offset %d (%s..%s), contiguous %s; "
          "batch replay would use seeds %d..%d (%d), envs %d" % (
              a.run, a.seed, ref["g"], off, len(grp), grp[0], grp[-1], grp == list(range(off, off + len(grp))),
              b_start, b_start + b_n - 1, b_n, min(a.envs, b_n)), flush=True)

    mode = "single" if a.mode == "auto" else a.mode
    if mode == "single":
        seeds, n_envs, g_t = [a.seed], 1, 0
    else:
        seeds = list(range(b_start, b_start + b_n))
        n_envs, g_t = min(a.envs, len(seeds)), seeds.index(a.seed)
    out = TRACE / ("%s_%s" % (a.tag, mode))
    out.mkdir(parents=True, exist_ok=True)
    for f in ("games.jsonl", "meta.json"):
        if (out / f).exists():
            (out / f).unlink()

    torch.set_num_threads(1)
    specs = [None, None]
    specs[seat] = dict(HR.AGENTS[agent])
    specs[1 - seat] = dict(HR.OPPS[opp])
    names = sorted({sp["fl"] for sp in specs if sp["kind"] in ("fl", "hyb")})
    hyb_fl = specs[seat].get("fl") if specs[seat]["kind"] == "hyb" else None
    TR = Tracer(a.seed, g_t, seat, a.every, a.heat_min, hyb_fl, specs[seat].get("fl_mode"))
    install_global_hooks(TR)
    fls = {nm: dg_fl.DGBatch(HR.FL_ALIAS[nm], device="cuda", fixes=set(HR.V1_FIX), adapter="fl_seat2:FLSeat2")
           for nm in names}
    need_ours = any(sp["kind"] in ("ours", "hyb") for sp in specs)
    policy = BSBatchPolicy(resolve(str(HR.CARD)), TIMING, "cuda", mode="greedy", seed0=lo, temp=1.0, tau_lo=0.035,
                           tau_hi=0.085, log=False) if need_ours else None
    install_instance_hooks(TR, fls, policy)
    live = sc.LiveParams(lock_mean=1.0, r_troop=0.6, opp_info="perfect")
    arm = {"name": "trace_" + a.tag, "tau": 0.055, "shield": False, "shield_opts": None, "live": live, "legal": "mask",
           "log_ticks": False, "strict": False}
    t0 = time.time()
    print("replay %s: seeds %d..%d (%d), envs %d, target g %d" % (mode, seeds[0], seeds[-1], len(seeds), n_envs, g_t),
          flush=True)
    meta = HH.run(specs, seeds, out, fls, policy, arm, agent_seat=seat, rule_y=rule, n_envs=n_envs,
                  threads=a.threads, deck=HR.DECKS[0]["cf"], flags=HR.DECKS[0]["flags"])
    TR.collect(TR.frames[-1]["t"] if TR.frames else 0.0)
    wall = time.time() - t0
    recs = {}
    for line in open(out / "games.jsonl"):
        r = json.loads(line)
        recs[r["seed"]] = r
    rec = recs.get(a.seed)
    diffs = compare(rec, ref) if rec is not None else ["no trace record for the seed"]
    ok = not diffs
    lines = ["hyb_trace %s mode %s seed %d run %s: %s (wall %.0f s)" % (a.tag, mode, a.seed, a.run,
                                                                         "REPRODUCED" if ok else "DIVERGED", wall)]
    lines += ["diff: " + d for d in diffs]
    if mode == "batch":
        same = sum(1 for s_, r in recs.items() for q in rows if q["seed"] == s_ and not compare(r, q))
        lines.append("batch: %d of %d replayed games equal their recorded rows" % (same, len(recs)))
    if rec is not None:
        lines += side_by_side(rec, ref)
    lines.append("diag " + json.dumps(dict(TR.diag)))
    lines.append("frames %d ours %d fl %d plays %d events %d" % (len(TR.frames), len(TR.ours), len(TR.fl),
                                                                  len(TR.plays), len(TR.events)))
    txt = "\n".join(lines)
    print(txt, flush=True)
    (out / "compare.txt").write_text(txt + "\n")
    trace = {"version": 1,
             "meta": {"run": a.run, "seed": a.seed, "agent": agent, "opp": opp, "seat": seat, "rule_y": rule,
                      "lo": lo, "hi": hi, "specs": specs, "replay_mode": mode, "replay_seeds": [seeds[0], seeds[-1]],
                      "n_envs": n_envs, "every_ticks": a.every, "heat_min": a.heat_min, "tau_ours": 0.055,
                      "fl_gate": 0.5, "fl_mode": specs[seat].get("fl_mode"), "fl_net": hyb_fl,
                      "flag_bits": dict(TR.v.schema.flags) if TR.v is not None else {},
                      "kinds": dict(TR.v.schema.kinds) if TR.v is not None else {},
                      "cell_frame": "x col 0..17, y 0..31 (0 = enemy back line), agent seat frame",
                      "entity_frame": "milli-tiles, agent seat frame, own king Y=3000",
                      "created": time.strftime("%Y-%m-%d %H:%M:%S"), "wall_s": round(wall, 1),
                      "harness_meta_steps": meta.get("steps")},
             "names": TR.names, "frames": TR.frames, "ours": TR.ours, "fl": TR.fl, "plays": TR.plays,
             "events": TR.events, "result": rec, "recorded": ref,
             "check": {"reproduced": ok, "diffs": diffs, "mode": mode, "diag": dict(TR.diag)}}
    TRACE.mkdir(parents=True, exist_ok=True)
    dst = TRACE / ("%s.trace.json.gz" % a.tag) if ok else TRACE / ("%s_%s_DIVERGED.trace.json.gz" % (a.tag, mode))
    with gzip.open(dst, "wt") as f:
        json.dump(trace, f, separators=(",", ":"))
    print("TRACE_FILE", dst, round(dst.stat().st_size / 1e6, 2), "MB", flush=True)
    print("TRACE_VERDICT %s %s %s" % (a.tag, mode, "REPRODUCED" if ok else "DIVERGED"), flush=True)
    if not ok and a.mode == "auto":
        print("single-env replay diverged; re-running with the recorded batch composition", flush=True)
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--run", a.run, "--seed", str(a.seed), "--tag",
               a.tag, "--mode", "batch", "--envs", str(a.envs), "--max_new", str(a.max_new), "--every", str(a.every), "--heat_min",
               str(a.heat_min), "--threads", str(a.threads)]
        for k in ("agent", "opp", "seat", "rule", "lo", "hi", "batch_start", "batch_n"):
            v_ = getattr(a, k)
            if v_ is not None:
                cmd += ["--" + k, str(v_)]
        sys.stdout.flush()
        os.execv(sys.executable, cmd)  # a fresh process: no second JVM / model copy in this one
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
