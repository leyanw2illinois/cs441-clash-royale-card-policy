"""FLSeat v1 (2026-12-08): the v0 adapter (fl_seat.FLSeat) plus switchable corrections of the observation contract.

Each fix only makes the crforge state read the way FirstLight's native BattleEnvV1 would present the same state;
none of them chooses or filters a FirstLight action.  Switches (FL_FIX, comma list):

  mult   time.elixir_multiplier.  v0 sent 2800 / full_bar_ms, but crforge's full_bar_ms is the time to fill the
         whole 10-elixir bar (28000 / 14000 / 9333 ms), so v0 told FL the rate was 0.1 / 0.2 / 0.3.  Native sends
         visible_rate / base = 1 / 2 / 3 (native_runner/timeline.py phase()).  Fixed: 28000 / full_bar_ms.
  pend   crforge's 20-tick command delay.  While a play waits, crforge keeps the card in the hand (pending), keeps
         the elixir unspent and lists it as reserved; native FL runs a play 1-5 ticks after the decision, so at
         its next decision the elixir is spent, the slot is empty awaiting refill, the card sits at the back of the
         cycle and the action_executed event has been emitted (training never saw reserved > 0 or a pending slot).
         Fixed: elixir_exact = elixir - reserved, reserved = 0, pending cards removed from the hand and appended to
         the cycle in play order, own action_executed emitted at the decision tick + 1.  The units themselves still
         appear 20 ticks later (crforge cannot be told to run them earlier).
  ghost  (with pend) the units of an own play that is still waiting are shown as deploying entities at the play
         point (archetype of the card's summoned character / building / spell, remaining deploy = wait + the
         row's deploy time), as native shows them from the tick after the play.  Purely positional; no hp
         or attack beyond the card's static max hp.
  phase  phase string "normal" (native section name) instead of "regulation" (no feature reads it; cosmetic).
  events the snapshot-diff events native BattleEnvV1 derives itself between two observations (battle_env.py
         _append_transition_events): spawn, damage (FAIR snapshot contract: victim + amount, no source),
         death_or_despawn, tower_damage, tower_destroyed, target_acquire / target_change / target_lose.  v0 sent only
         action_executed, which the V4 tensorizer ignores, so FL's event encoder always saw an empty window.
         Native events from its hook ring (attack_start/hit, projectile_spawn/impact, effects) stay missing.
  cards  source card of deployed objects whose row is not named like the card (Skeleton -> Skeletons, the rolling
         Log, the Fireball projectile) and the deployment's causal group (the 3 Skeletons of one play are one
         DEPLOYMENT group, a spell one VOLLEY), as native fills cardId / causal_group from its deploy hooks; v0 left
         card_id None for them (an unknown-card singleton group per skeleton).
"""
from __future__ import annotations

import os
from collections import Counter

from native_runner.contracts import EntityStateV1, EventV1, PlayerStateV1, TimeStateV1, ENTITY_RUNTIME_SEMANTIC_FIELDS
from dataclasses import replace

from fl_seat import FLSeat, CARD_ID, IDMAP, prov

FIXES_ALL = ("mult", "pend", "ghost", "phase", "events", "cards")

# Hog 2.6 ghosts: card -> (crforge row name of the deployed object, count, entity kind, deploy ms).  The deploy ms are
# the 16.635.8 rows' DeployTime (1000 ms for troops / buildings); spells get no ghost (native shows a projectile
# only after the cast, which the 1 s wait also delays, but a projectile row needs a flight path we do not have).
GHOSTS = {
    "HogRider": ("HogRider", 1, "troop", 1000),
    "Musketeer": ("Musketeer", 1, "troop", 1000),
    "Cannon": ("Cannon", 1, "building", 1000),
    "IceGolemite": ("IceGolemite", 1, "troop", 1000),
    "IceSpirits": ("IceSpirits", 1, "troop", 1000),
    "Skeletons": ("Skeleton", 3, "troop", 1000),
}


# deployed rows -> card (rows named exactly like their card are already mapped by v0)
ROW_CARD = {"Skeleton": "Skeletons", "LogProjectile": "Log", "LogProjectileRolling": "Log", "FireballSpell": "Fireball"}
GID_CARD = {int(IDMAP[r]["fl_gid"]): CARD_ID[c] for r, c in ROW_CARD.items() if IDMAP.get(r) and IDMAP[r].get("fl_gid")}


def parse_fixes(text):
    out = set(t.strip() for t in (text or "").split(",") if t.strip())
    if "all" in out:
        out = set(FIXES_ALL)
    bad = out - set(FIXES_ALL)
    if bad:
        raise ValueError(f"unknown FL_FIX {sorted(bad)}")
    return out


class FLSeat2(FLSeat):
    def __init__(self, *a, fixes=None, **k):
        super().__init__(*a, **k)
        self.fixes = parse_fixes(os.environ.get("FL_FIX", "")) if fixes is None else set(fixes)
        self.pending_play_order = []          # (cmd_tick, card_id, slot) of own plays not yet run
        self.ghost_n = 0
        self.prev_ents = None
        self.prev_towers = None

    # ------------------------------------------------------------------ observation
    def observation(self, o, mask):
        ob = super().observation(o, mask)
        tick = self.h(o, "tick")
        changes = {}
        if "mult" in self.fixes:
            fb = self.h(o, "full_bar_ms")
            mult = float(round(28000.0 / fb, 2)) if fb > 0 else 1.0
            changes["time"] = replace(ob.time, elixir_multiplier=mult)
        if "phase" in self.fixes and ob.phase == "regulation":
            changes["phase"] = "normal"
        if "pend" in self.fixes:
            pend = self.hs(o, "hand_pending")
            self.pending_play_order = [p for p in self.pending_play_order if p[0] + self.s.play_delay_ticks > tick]
            own = self.seat
            me = next(p for p in ob.players if p.owner == own)
            res = self.h(o, "elixir_reserved") / 10000.0
            el = self.h(o, "elixir") / 10000.0
            if any(pend) or res > 0:
                self.stats["obs_pending"] += 1
                hand_v = self.hs(o, "hand_card")
                cid = lambda v: CARD_ID.get(self.voc[v]) if v >= 0 else None
                pend_cards = [cid(hand_v[sl]) for sl in range(4) if pend[sl] and hand_v[sl] >= 0]
                ordered = [p[1] for p in sorted(self.pending_play_order) if p[1] in pend_cards]
                ordered += [c for c in pend_cards if c not in ordered]
                hand = tuple(c for c in me.hand if c not in pend_cards)
                md = dict(me.metadata)
                sbc = {k: v for k, v in md["hand_slot_by_card"].items() if int(k) not in pend_cards}
                rt = {str(sl): v for sl, v in md["hand_runtime_by_slot"].items() if int(sl) in sbc.values()}
                cyc = [c for c in me.cycle if c not in ordered] + ordered
                eff = max(0.0, el - res)
                me2 = replace(me, elixir_exact=eff, elixir_visible=float(int(eff)), hand=hand, cycle=tuple(cyc),
                              metadata={"hand_slot_by_card": sbc, "hand_runtime_by_slot": rt})
                players = tuple(me2 if p.owner == own else p for p in ob.players)
                changes["players"] = players
                reasons = dict(ob.action_mask.reasons)
                reasons["reserved_elixir"] = 0.0
                reasons["effective_elixir"] = eff
                changes["action_mask"] = replace(ob.action_mask, reasons=reasons)
            if "ghost" in self.fixes and self.pending_play_order:
                ghosts = []
                for (ct, card, sl, pos) in self.pending_play_order:
                    name = next((n for n, c in CARD_ID.items() if c == card), None)
                    g = GHOSTS.get(name)
                    if g is None:
                        continue
                    row, cnt, kind, dep = g
                    m = IDMAP.get(row)
                    if m is None or m.get("fl_gid") is None:
                        continue
                    wait_ms = 50 * max(0, ct + self.s.play_delay_ticks - tick)
                    for i in range(cnt):
                        dx = (i - (cnt - 1) / 2.0) * 400.0
                        eid = 900000 + (ct * 8 + sl) * 4 + i
                        self.first_seen.setdefault(eid, ct + 1)
                        ghosts.append(EntityStateV1(
                            entity_id=eid, owner=own, card_id=card, entity_kind=kind, position=(pos[0] + dx, pos[1]),
                            velocity=(0.0, 0.0), hitpoints=None, max_hitpoints=None,
                            age_ms=50 * (tick - self.first_seen[eid]), visible_target=None,
                            native_data_global_id=int(m["fl_gid"]),
                            deployment_runtime={"version": "deployment-runtime.v1", "phase": "deploying",
                                                "remaining_native_ms": wait_ms + dep, "remaining_wall_ms": wait_ms + dep,
                                                "configured_deploy_time_ms": None, "observed_step_native_ms": 50,
                                                "observed_tick": tick, "complete": True},
                            runtime_provenance=prov(ENTITY_RUNTIME_SEMANTIC_FIELDS, {"deployment_runtime"})))
                if ghosts:
                    self.ghost_n += len(ghosts)
                    changes["entities"] = tuple(ob.entities) + tuple(ghosts)
        if changes:
            ob = replace(ob, **changes)
        if "cards" in self.fixes:
            ob = self._cards(ob)
        if "events" in self.fixes:
            ob = self._diff_events(ob, tick)
        return ob

    def _cards(self, ob):
        from native_runner.contracts import CausalGroupKind, CausalGroupRefV1
        out, n = [], 0
        for e in ob.entities:
            card = e.card_id if e.card_id is not None else GID_CARD.get(int(e.native_data_global_id))
            if card is None or e.causal_group is not None:
                out.append(e); continue
            born = self.first_seen.get(e.entity_id, ob.tick) if e.entity_id < 900000 else (e.entity_id - 900000) // 32
            kind = CausalGroupKind.VOLLEY if e.entity_kind == "projectile" else (
                CausalGroupKind.PERSISTENT_EFFECT if e.entity_kind in ("area", "effect") else CausalGroupKind.DEPLOYMENT)
            ref = CausalGroupRefV1(kind=kind, handle=f"adapter:{e.owner}:{card}:{born}", source_card_id=int(card))
            out.append(replace(e, card_id=int(card), causal_group=ref)); n += 1
        self.stats["card_grouped"] += n
        return replace(ob, entities=tuple(out))

    def _diff_events(self, ob, tick):
        from native_runner.battle_env import _fair_snapshot_damage_contract
        cur = {e.entity_id: e for e in ob.entities if e.entity_id < 900000}
        tw = {t.entity_id: t for t in ob.towers}
        prev, prevt = self.prev_ents, self.prev_towers
        self.prev_ents, self.prev_towers = cur, tw
        if prev is None:
            return ob
        ev = []
        for eid, e in cur.items():
            old = prev.get(eid)
            if old is None:
                ev.append(EventV1(tick=tick, event_type="spawn", owner=e.owner, entity_id=eid, card_id=e.card_id,
                                  position=e.position))
                continue
            if old.hitpoints is not None and e.hitpoints is not None and int(e.hitpoints) < int(old.hitpoints):
                amt = float(int(old.hitpoints) - int(e.hitpoints))
                combat, cprov = _fair_snapshot_damage_contract(tick=tick, target_entity=eid, target_card_id=e.card_id,
                                                               position=e.position, amount=amt)
                ev.append(EventV1(tick=tick, event_type="damage", owner=e.owner, entity_id=eid, card_id=e.card_id,
                                  position=e.position, data={"amount": int(amt), "remaining_hp": int(e.hitpoints)},
                                  combat=combat, runtime_provenance=cprov))
            if old.visible_target != e.visible_target:
                et = ("target_acquire" if old.visible_target is None else "target_lose" if e.visible_target is None
                      else "target_change")
                data = {"target_entity": e.visible_target} if e.visible_target is not None else {}
                ev.append(EventV1(tick=tick, event_type=et, owner=e.owner, entity_id=eid, card_id=e.card_id,
                                  position=e.position, data=data))
        for eid, old in prev.items():
            if eid not in cur:
                ev.append(EventV1(tick=tick, event_type="death_or_despawn", owner=old.owner, entity_id=eid,
                                  card_id=old.card_id, position=old.position))
        for eid, t in tw.items():
            old = prevt.get(eid)
            if old is None:
                continue
            if t.hitpoints < old.hitpoints:
                amt = float(old.hitpoints - t.hitpoints)
                combat, cprov = _fair_snapshot_damage_contract(tick=tick, target_entity=eid, target_card_id=None,
                                                               position=t.position, amount=amt)
                ev.append(EventV1(tick=tick, event_type="tower_damage", owner=t.owner, entity_id=eid, position=t.position,
                                  data={"amount": amt, "remaining_hp": t.hitpoints}, combat=combat,
                                  runtime_provenance=cprov))
            if old.active and not t.active and t.hitpoints <= 0:
                ev.append(EventV1(tick=tick, event_type="tower_destroyed", owner=t.owner, entity_id=eid,
                                  position=t.position, data={"tower_kind": t.tower_kind}))
        if ev:
            self.stats["diff_events"] += len(ev)
            ob = replace(ob, events=tuple(ob.events) + tuple(ev))
        return ob

    # ------------------------------------------------------------------ action
    def to_crforge(self, actions, o, mask):
        a, info = super().to_crforge(actions, o, mask)
        if info and "pend" in self.fixes:
            tick = self.h(o, "tick")
            run, c, pos = self.own_cmds[-1]
            # native emits action_executed when the play runs (1-5 ticks after the decision); show it then
            self.own_cmds[-1] = (tick + 1, c, pos)
            self.pending_play_order.append((tick, c, info[0], pos))
        return a, info
