"""FLSeatEv (2026-12-09): the adapter for FirstLight's yes-delay branch model "Everlight"
(third_party/FirstLight_CR_yes_delay @ d29716d, checkpoint third_party/fl_everlight/v15-general-il100-kl5e-2-v80.pt).
Needs the yes-delay code tree on PYTHONPATH (source env_ev.sh); the main tree cannot load the checkpoint.

What native yes-delay BattleEnvV1 shows (battle_env.py / cr_native_env.py / tensorizer.py of that branch) and how
this seat reproduces it from crforge:
  * A touch at decision tick d executes at d + max(1, execute_offset_ticks) + 20 (+ 0..3 ticks card jitter in PPO
    training, shared by the cards of one decision).  Until then the card STAYS in the hand, the elixir is NOT spent
    and is listed as reserved, the slot is blocked.  crforge does the same with its own 20-tick PLAY_DELAY, so the v1
    "pend" rewrite is wrong here and is refused; the raw v0 picture (FLSeat) is the native picture.
  * Own in-flight commands are listed in observation.pending_actions (from the decision tick on); the tensorizer turns
    them into card-token features 16-20 (pending flag, ticks left [neutralised to 0 by the checkpoint's config],
    target x/y, ability flag).  Opponent commands stay hidden until they run (crforge's enemy_play rows enter at the
    run tick, as before).
  * Delay-aware legality: a slot is legal when its cost is affordable at some touch bin k = 0..4 of the decision
    window, e(k) = max(e0, min(10, e0 + regen * k)), e0 = raw - reserved.  crforge's mask opens a slot only when it
    is affordable now, so near-miss slots get the last landing tiles crforge showed for that card while the field
    (towers alive, buildings) is unchanged; otherwise they stay closed (counted near_no_mask).
  * The checkpoint decodes with delay_policy "earliest": the bin is the first one at which the chosen card is
    affordable.  plan() queues each play_card micro-action; due() gives it to crforge at d + max(1, offset) + jitter
    (one crforge command per tick; a play crforge's mask still closes waits up to MAX_LATE ticks, then is dropped).
    crforge then runs it 20 ticks later, i.e. at the native execution tick.
Switches: FL_FIX as in fl_seat2 without pend/ghost (default mult,events,cards,phase), FL_EV_JITTER (default 3 =
PPO training; 0 = no jitter), jitter drawn from Random("fl-ev-jitter:<seed>:<seat>").
"""
from __future__ import annotations

import os
import random
from dataclasses import replace

import numpy as np

from native_runner.contracts import ActionKind, ActionV1, PendingActionV1
from native_runner.building_placement_profiles import building_placement_profile

from fl_seat import CARD_ID
from fl_seat2 import FLSeat2, parse_fixes

BRANCH = "everlight"
DEFAULT_FIX = "mult,events,cards,phase"
SLOT = 576
BINS = 5
MAX_LATE = 10


def everlight_selected():
    """True when the caller asked for the Everlight branch (env FL_BRANCH=everlight)."""
    return os.environ.get("FL_BRANCH", "").strip().lower() == BRANCH


def check_code_tree():
    """The yes-delay code tree must be the one on the path (its tensorizer has the pending card features)."""
    from native_runner.training.v4 import config as _c
    if not hasattr(_c, "PENDING_TICKS_REMAINING_FEATURE_INDEX"):
        raise RuntimeError("FL_BRANCH=everlight needs the yes-delay FirstLight tree (source env_ev.sh)")


class FLSeatEv(FLSeat2):
    """Same constructor as FLSeat2 (schema, vocab, seat, deck_names, opp_deck_names, flags, episode_id, seed)."""

    def __init__(self, *a, fixes=None, jitter=None, **k):
        if fixes is None:
            fixes = parse_fixes(os.environ.get("FL_FIX") or DEFAULT_FIX)
        fixes = set(fixes)
        bad = fixes & {"pend", "ghost"}
        if bad:
            raise ValueError(f"FL_FIX {sorted(bad)} rewrites the in-flight state; Everlight sees it natively")
        super().__init__(*a, fixes=fixes, **k)
        self.jitter = int(os.environ.get("FL_EV_JITTER", "3")) if jitter is None else int(jitter)
        self.rng = random.Random(f"fl-ev-jitter:{self.seed}:{self.seat}")
        self.queue = []       # planned plays not yet given to crforge
        self.inflight = []    # given to crforge, not yet run
        self.dropped = []
        self.seg_cache = {}   # crforge vocab id -> (field key, landing tiles [32][18] seat frame)

    # ------------------------------------------------------------------ helpers
    def _field_key(self, o):
        cols = self.s.columns(o)
        out = []
        for j in range(self.h(o, "entity_count")):
            kind = int(cols["kind"][j])
            if kind == 2 and int(cols["hp"][j]) > 0:
                out.append((2, int(cols["id"][j])))
            elif kind not in (2, 3, 4) and int(cols["flags"][j]) & self.F["building"]:
                out.append((1, int(cols["id"][j])))
        return tuple(sorted(out))

    def _pm_entry(self, seg, card, cost, form):
        nat = seg[:, ::-1] if self.seat == 0 else seg[::-1, :]
        entry = {"card_id": card, "effective_cost": float(cost), "form_code": form, "shape": [32, 18],
                 "row_major": nat.tolist()}
        prof = building_placement_profile(card)
        if prof is not None and prof.footprint_width_tiles:
            w, hh = prof.footprint_width_tiles, prof.footprint_height_tiles
            entry.update(footprint_width_tiles=w, footprint_height_tiles=hh,
                         model_subcell_offset=[0.5 if w % 2 == 0 else 0.0, 0.5 if hh % 2 == 0 else 0.0])
        return entry

    def _retire(self, o, tick):
        pend = self.hs(o, "hand_pending")
        keep = []
        for p in self.inflight:
            if tick >= p["run"] and (not pend[p["slot"]] or tick >= p["run"] + 5):
                continue
            keep.append(p)
        self.inflight = keep

    # ------------------------------------------------------------------ observation
    def observation(self, o, mask):
        tick = self.h(o, "tick")
        self._retire(o, tick)
        ob = super().observation(o, mask)
        mk = np.asarray(mask)
        hand_v, pend_cf = self.hs(o, "hand_card"), self.hs(o, "hand_pending")
        costs, forms = self.hs(o, "hand_cost"), self.hs(o, "hand_form")
        fkey = self._field_key(o)
        segs = [mk[1 + sl * SLOT: 1 + (sl + 1) * SLOT].reshape(32, 18).astype(bool) for sl in range(4)]
        for sl in range(4):
            if hand_v[sl] >= 0 and segs[sl].any():
                self.seg_cache[hand_v[sl]] = (fkey, segs[sl].copy())
        el = self.h(o, "elixir") / 1e4
        res = self.h(o, "elixir_reserved") / 1e4 + sum(p["cost"] for p in self.queue)
        e0 = max(0.0, el - res)
        fb = self.h(o, "full_bar_ms")
        regen = 500.0 / fb if fb > 0 else 500.0 / 28000.0          # elixir per 50 ms tick
        window = [max(e0, min(10.0, e0 + regen * k)) for k in range(BINS)]
        busy = {sl for sl in range(4) if pend_cf[sl]} | {p["slot"] for p in self.queue}
        open_slots, pm, why, afb = [], {}, {}, {}
        for sl in range(4):
            ok = False
            if hand_v[sl] < 0:
                why[str(sl)] = "empty"
            elif sl in busy:
                why[str(sl)] = "pending"
            else:
                cost = float(costs[sl])
                b = next((k for k in range(BINS) if cost <= window[k] + 1e-6), None)
                afb[str(sl)] = b
                seg = segs[sl] if segs[sl].any() else None
                if b is None:
                    why[str(sl)] = "insufficient_elixir"
                elif seg is None and b == 0:
                    why[str(sl)] = "crforge_closed"
                    if tick >= 90:                 # crforge's start cooldown closes every slot before tick 90
                        self.stats["cf_closed_affordable"] += 1
                        self.stats["cf_closed:" + self.voc[hand_v[sl]]] += 1
                else:
                    if seg is None:
                        c = self.seg_cache.get(hand_v[sl])
                        if c is not None and c[0] == fkey:
                            seg = c[1]
                            self.stats["near_cached_mask"] += 1
                        else:
                            self.stats["near_no_mask"] += 1
                    if seg is None:
                        why[str(sl)] = "no_landing_tiles_known"
                    else:
                        ok = True
                        why[str(sl)] = "legal"
                        if b > 0:
                            self.stats["near_open"] += 1
                        c = CARD_ID.get(self.voc[hand_v[sl]])
                        pm[str(sl)] = self._pm_entry(seg, c, cost, forms[sl])
            open_slots.append(ok)
        pending = []
        for p in sorted(self.queue + self.inflight, key=lambda q: (q["dtick"], q["stick"])):
            act = ActionV1.from_mapping(p["act"])
            if act.card_id is None:
                act = replace(act, card_id=p["card"])
            pending.append(PendingActionV1(action=act, requested_tick=p["dtick"],
                                           expected_execution_tick=max(p["dtick"], p["exp"]), status="queued"))
        reasons = dict(ob.action_mask.reasons)
        reasons.update({"decision_ready": True, "slots": why, "raw_elixir": el, "reserved_elixir": res,
                        "effective_elixir": e0, "elixir_regen_per_tick": regen, "touch_window_elixir": tuple(window),
                        "affordable_from_bin": {"slots": afb, "abilities": {}},
                        "pending_action_count": len(pending)})
        kinds = dict(ob.action_mask.kinds)
        kinds[ActionKind.PLAY_CARD.value] = any(open_slots)
        amask = replace(ob.action_mask, kinds=kinds, hand_slots=tuple(open_slots), placement_masks=pm, reasons=reasons)
        if pending:
            self.stats["obs_pending"] += 1
        return replace(ob, action_mask=amask, pending_actions=tuple(pending))

    # ------------------------------------------------------------------ action
    def plan(self, actions, o, mask):
        """Queue FL's play_card micro-actions of this decision; returns the queued records (dicts)."""
        plays = [a for a in actions if a.get("kind") == "play_card"]
        if not plays:
            return []
        tick = self.h(o, "tick")
        j = self.rng.randrange(self.jitter + 1) if self.jitter > 0 else 0
        hand_v, costs = self.hs(o, "hand_card"), self.hs(o, "hand_cost")
        out = []
        for a in plays:
            sl = int(a["hand_slot"])
            off = int(a.get("execute_offset_ticks") or 1)
            b = (a.get("metadata") or {}).get("policy_delay_offset_bin")
            stick = tick + max(1, off) + j
            c = CARD_ID.get(self.voc[hand_v[sl]]) if hand_v[sl] >= 0 else None
            p = {"dtick": tick, "stick": stick, "exp": stick + self.s.play_delay_ticks, "slot": sl, "card": c,
                 "cost": float(costs[sl]) if hand_v[sl] >= 0 else 0.0, "act": a, "bin": b, "jit": j, "late": 0}
            self.queue.append(p)
            out.append(p)
            self.stats[f"bin{b}"] += 1
        if len(plays) > 1:
            self.stats["multi_play_decisions"] += 1
        return out

    def due(self, o, mask):
        """At most one queued play whose touch tick has come -> (crforge action, info, record) or (0, None, None)."""
        if not self.queue:
            return 0, None, None
        tick = self.h(o, "tick")
        p = min(self.queue, key=lambda q: (q["stick"], q["dtick"]))
        if p["stick"] > tick:
            return 0, None, None
        sl = p["slot"]
        seg = np.asarray(mask)[1 + sl * SLOT: 1 + (sl + 1) * SLOT]
        if not seg.any():
            p["late"] += 1
            if p["late"] > MAX_LATE:
                self.queue.remove(p)
                self.dropped.append(p)
                self.stats["late_drop"] += 1
            else:
                self.stats["late_tick"] += 1
            return 0, None, None
        self.queue.remove(p)
        a, info = FLSeat2.to_crforge(self, [p["act"]], o, mask)
        if not a:
            self.dropped.append(p)
            return 0, None, None
        p["sub"] = tick
        p["run"] = tick + self.s.play_delay_ticks
        self.inflight.append(p)
        self.stats["touch_late_ticks"] += tick - p["stick"]
        return a, info, p

    def submitted(self, p, ok):
        """crforge's verdict on a command given by due(); a refused one leaves the in-flight list."""
        if not ok and p in self.inflight:
            self.inflight.remove(p)
            self.own_cmds = [c for c in self.own_cmds if c[0] != p["run"]]
            self.stats["cf_refused"] += 1

    def pop_dropped(self):
        d, self.dropped = self.dropped, []
        return d

    def to_crforge(self, actions, o, mask):
        raise RuntimeError("FLSeatEv: use plan() at the decision and due() every tick")
