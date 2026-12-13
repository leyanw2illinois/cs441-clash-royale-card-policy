"""Minimal adapter: one crforge seat observation (schema 4) -> FirstLight ObservationV1, FL action -> crforge action.

Frames.  FL's native arena is the battle's own frame: owner 0's king at low y (FL tensorizer rotates owner 1 itself).
crforge battle frame has side 0 at low y; seat 0's frame is x' = 18000 - x, y' = y; seat 1's x' = x, y' = 32000 - y.
So native = (18000 - x', y') for seat 0 and (x', 32000 - y') for seat 1; tiles likewise (col, row) -> native cell.
What is filled: towers, entities (archetype by name -> FL global id; kind; hp; velocity; target; deploy runtime;
projectile aim; age), own hand / next / deck / queue / forms / elixir, enemy revealed cards, crowns, clock, crforge's
placement masks, action_executed events for both sides' plays.  Not filled (None -> zero features): attack_state,
movement_runtime, effect_states, visibility/shield/capture/... runtimes, causal groups, combat events."""
from __future__ import annotations

import gzip
import json
import os
from collections import Counter

import numpy as np

from native_runner.contracts import (ActionKind, ActionMaskV1, EpisodeConfigV1, EntityStateV1, EventV1,
                                     ObservationTier, ObservationV1, PlayerStateV1, ProjectilePhase,
                                     ProjectileStateV1, TimeStateV1, TowerStateV1, SemanticProvenanceV1,
                                     SemanticEvidenceLevel, ENTITY_RUNTIME_SEMANTIC_FIELDS, PROJECTILE_STATE_FIELDS)


def prov(fields, present):
    return SemanticProvenanceV1(field_evidence={f: (SemanticEvidenceLevel.NATIVE_DERIVED if f in present
                                                    else SemanticEvidenceLevel.UNKNOWN) for f in fields})
from native_runner.building_placement_profiles import building_placement_profile

FL = os.path.join(os.environ["FL_ROOT"], "native_runner", "data", "competitive")
HERE = os.path.dirname(os.path.abspath(__file__))
SUPPORT = {c["name"]: c for c in json.load(open(os.path.join(FL, "card_support.json")))["supported_cards"]}
CARD_ID = {n: int(c["card_id"]) for n, c in SUPPORT.items()}
IDMAP = json.load(open(os.path.join(HERE, "identity_map.json")))["map"]
EID0 = 1000                                   # FL entity id = EID0 + crforge seat id
DEPLOYING = 4


class FLSeat:
    def __init__(self, schema, vocab, seat, deck_names, opp_deck_names, flags, episode_id, seed):
        self.s, self.voc, self.seat = schema, list(vocab), int(seat)
        self.H = schema.header
        self.E = schema.entity
        self.F = schema.flags
        self.deck = [CARD_ID[n] for n in deck_names]
        self.opp_deck = [CARD_ID[n] for n in opp_deck_names]
        self.flags = list(flags)
        self.episode_id = episode_id
        self.seed = seed
        self.first_seen = {}
        self.seen_enemy_plays = set()
        self.own_cmds = []                    # (run_tick, card_id, native_xy)
        self.events = []                      # EventV1 not yet sent
        self.stats = Counter()

    # ------------------------------------------------------------------ frames
    def nat_pos(self, x, y):
        return (18000.0 - x, float(y)) if self.seat == 0 else (float(x), 32000.0 - y)

    def nat_vec(self, dx, dy):
        return (-float(dx), float(dy)) if self.seat == 0 else (float(dx), -float(dy))

    def nat_cell(self, col, row):
        return (17 - col, row) if self.seat == 0 else (col, 31 - row)

    def tile_of(self, nx, ny):
        return (17 - nx, ny) if self.seat == 0 else (nx, 31 - ny)

    def h(self, o, k, i=0):
        return int(o[self.H[k][i]])

    def hs(self, o, k):
        return [int(o[i]) for i in self.H[k]]

    # ------------------------------------------------------------------ episode
    def episode(self):
        d0, d1 = (self.deck, self.opp_deck) if self.seat == 0 else (self.opp_deck, self.deck)
        f0 = self.flags if self.seat == 0 else [0] * 8
        f1 = [0] * 8 if self.seat == 0 else self.flags
        return EpisodeConfigV1(ruleset_id="crforge-16.635.8-adapter-v0", deck0=tuple(d0), deck1=tuple(d1), seed=self.seed,
                               decision_hz=4.0, tags={"deck0_form_availability": f0, "deck1_form_availability": f1})

    # ------------------------------------------------------------------ observation
    def observation(self, o, mask):
        s, H, E = self.s, self.H, self.E
        tick = self.h(o, "tick")
        own, enemy = self.seat, 1 - self.seat
        name = lambda vid: self.voc[vid] if vid >= 0 else None
        cid = lambda vid: CARD_ID.get(name(vid)) if vid >= 0 else None
        # entities and towers
        towers, ents = [], []
        n = self.h(o, "entity_count")
        cols = s.columns(o)
        for j in range(n):
            g = lambda k: int(cols[k][j])
            kind, side, rid = g("kind"), g("side"), g("row")
            eid = EID0 + g("id")
            owner = own if side == 0 else (enemy if side == 1 else None)
            pos = self.nat_pos(g("x"), g("y"))
            if kind == 2:
                rn = name(rid)
                maxhp = max(1.0, float(g("max_hp")))
                hp = min(max(0.0, float(g("hp"))), maxhp)
                if rn == "KingTower":
                    tk, troop = "king", None
                else:
                    tk, troop = ("princess_left" if pos[0] < 9000 else "princess_right"), 159000000
                tgt = g("target")
                towers.append(TowerStateV1(entity_id=eid, owner=owner, tower_kind=tk, position=pos, hitpoints=hp,
                                           max_hitpoints=maxhp, tower_troop_id=troop,
                                           active=bool(g("flags") & self.F["awake"]) and hp > 0,
                                           visible_target=(EID0 + tgt if tgt >= 0 else None)))
                continue
            rn = name(rid)
            if rn is None:                     # an enemy tunnelling trail: no row shown
                self.stats["skip_trail"] += 1
                continue
            m = IDMAP.get(rn)
            if m is None or m["fl_gid"] is None and not m["fl_key"].startswith("form:"):
                self.stats["skip_unknown:" + rn] += 1
                continue
            gid = m["fl_gid"] if m["fl_gid"] is not None else m["cf_gid"]
            self.first_seen.setdefault(eid, tick)
            if kind == 3:
                ek = "projectile"
            elif kind == 4:
                ek = "area"
            else:
                ek = "building" if g("flags") & self.F["building"] else "troop"
            hp = mhp = None
            if kind == 1:
                mhp = float(max(1, g("max_hp")))
                hp = float(g("hp")) if g("hp") >= 0 else mhp
                hp = min(max(hp, 0.0), mhp)
            tgt = g("target")
            proj = None
            if kind == 3:
                ax, ay = g("aim_x"), g("aim_y")
                proj = ProjectileStateV1(projectile_id=f"p{eid}", phase=ProjectilePhase.IN_FLIGHT,
                                         target_position=(self.nat_pos(ax, ay) if ax >= 0 else None),
                                         provenance=prov(PROJECTILE_STATE_FIELDS, {"phase", "target_position"} if ax >= 0 else {"phase"}))
            dep = None
            if kind == 1:
                dms = max(0, g("deploy_ms"))
                dep = {"version": "deployment-runtime.v1", "phase": "deploying" if dms > 0 else "active",
                       "remaining_native_ms": dms, "remaining_wall_ms": dms, "configured_deploy_time_ms": None,
                       "observed_step_native_ms": 50, "observed_tick": tick, "complete": True}
            dt = max(1, self.h(o, "decision_ticks"))
            ents.append(EntityStateV1(entity_id=eid, owner=owner, card_id=CARD_ID.get(rn), entity_kind=ek, position=pos,
                                      velocity=tuple(v / dt for v in self.nat_vec(g("dx"), g("dy"))), hitpoints=hp,
                                      max_hitpoints=mhp, age_ms=50 * (tick - self.first_seen[eid]),
                                      visible_target=(EID0 + tgt if tgt >= 0 else None), native_data_global_id=int(gid),
                                      deployment_runtime=dep, projectile_state=proj,
                                      runtime_provenance=prov(ENTITY_RUNTIME_SEMANTIC_FIELDS,
                                                              ({"deployment_runtime"} if dep else set())
                                                              | ({"projectile_state"} if proj else set()))))
        # own player
        hand_v = self.hs(o, "hand_card")
        pend = self.hs(o, "hand_pending")
        forms = self.hs(o, "hand_form")
        costs = self.hs(o, "hand_cost")
        hand, slot_by_card, rt = [], {}, {}
        for sl, v in enumerate(hand_v):
            if v >= 0:
                c = cid(v)
                hand.append(c); slot_by_card[str(c)] = sl; rt[str(sl)] = {"form_code": forms[sl]}
        queue = [cid(v) for v in self.hs(o, "queue") if v >= 0]
        queue += [c for c in self.deck if c not in hand and c not in queue]   # cards in transit go to the back
        nxt = cid(self.h(o, "next_card")) if self.h(o, "next_card") >= 0 else None
        el = self.h(o, "elixir") / 10000.0
        res = self.h(o, "elixir_reserved") / 10000.0
        seen = [cid(v) for v in self.hs(o, "enemy_seen") if v >= 0]
        cr_own, cr_en = self.h(o, "crowns"), self.h(o, "crowns_enemy")
        me = PlayerStateV1(owner=own, crowns=cr_own, elixir_exact=el, elixir_visible=float(int(el)), hand=tuple(hand),
                           next_card=nxt, deck=tuple(self.deck), cycle=tuple(queue), private_state_visible=True,
                           metadata={"hand_slot_by_card": slot_by_card, "hand_runtime_by_slot": rt})
        op = PlayerStateV1(owner=enemy, crowns=cr_en, revealed_cards=tuple(dict.fromkeys(c for c in seen if c)))
        players = (me, op) if own == 0 else (op, me)
        # events: plays of both sides at their run tick
        n_ep = len(self.H["enemy_play_card"])
        for r in range(n_ep):
            card = int(o[self.H["enemy_play_card"][r]])
            ago = int(o[self.H["enemy_play_ticks"][r]])
            if card < 0 or ago <= 0:
                continue
            run = tick - ago
            key = (card, run)
            if key in self.seen_enemy_plays:
                continue
            self.seen_enemy_plays.add(key)
            px, py = int(o[self.H["enemy_play_x"][r]]), int(o[self.H["enemy_play_y"][r]])
            self.events.append(EventV1(tick=max(run, tick - 4), event_type="action_executed", owner=enemy,
                                       card_id=cid(card), position=(self.nat_pos(px, py) if px >= 0 else None),
                                       data={"kind": "play_card", "source": "crforge_enemy_play_row"}))
        for cmd in list(self.own_cmds):
            if cmd[0] <= tick:
                self.own_cmds.remove(cmd)
                self.events.append(EventV1(tick=cmd[0], event_type="action_executed", owner=own, card_id=cmd[1],
                                           position=cmd[2], data={"kind": "play_card", "source": "crforge_own_run"}))
        evs = tuple(e for e in self.events if e.tick <= tick)
        self.events = [e for e in self.events if e.tick > tick]
        # action mask
        mk = np.asarray(mask)
        open_slots, pm = [], {}
        for sl in range(4):
            seg = mk[1 + sl * 576: 1 + (sl + 1) * 576].reshape(32, 18).astype(bool)
            ok = bool(seg.any()) and hand_v[sl] >= 0 and not pend[sl]
            open_slots.append(ok)
            if not ok:
                continue
            nat = seg[:, ::-1] if self.seat == 0 else seg[::-1, :]   # [row][col] seat -> [y][x] native
            c = cid(hand_v[sl])
            entry = {"card_id": c, "effective_cost": float(costs[sl]), "form_code": forms[sl], "shape": [32, 18],
                     "row_major": nat.tolist()}
            prof = building_placement_profile(c)
            if prof is not None and prof.footprint_width_tiles:
                w, hh = prof.footprint_width_tiles, prof.footprint_height_tiles
                entry.update(footprint_width_tiles=w, footprint_height_tiles=hh,
                             model_subcell_offset=[0.5 if w % 2 == 0 else 0.0, 0.5 if hh % 2 == 0 else 0.0])
            pm[str(sl)] = entry
        amask = ActionMaskV1(kinds={ActionKind.WAIT.value: True, ActionKind.PLAY_CARD.value: any(open_slots)},
                             hand_slots=tuple(open_slots), placement_masks=pm,
                             reasons={"effective_elixir": max(0.0, el - res), "reserved_elixir": res})
        fb = self.h(o, "full_bar_ms")
        mult = round(2800.0 / fb, 3) if fb > 0 else 1.0
        tm = TimeStateV1(elapsed_ms=self.h(o, "time_ms"), remaining_ms=max(0, 300000 - 50 * tick),
                         elixir_multiplier=mult)
        return ObservationV1(tier=ObservationTier.FAIR, tick=tick, owner=own, time=tm,
                             phase=("overtime" if self.h(o, "overtime") else "regulation"), players=players,
                             towers=tuple(towers), entities=tuple(ents), events=evs, action_mask=amask,
                             episode_id=self.episode_id)

    # ------------------------------------------------------------------ action
    def to_crforge(self, actions, o, mask):
        """First play_card of the FL turn -> crforge action int (0 = wait).  Snaps to the nearest open tile."""
        plays = [a for a in actions if a.get("kind") == "play_card"]
        if not plays:
            return 0, None
        if len(plays) > 1:
            self.stats["dropped_second_play"] += 1
        a = plays[0]
        sl = int(a["hand_slot"])
        nx, ny = a["target_grid"]
        col, row = self.tile_of(int(nx), int(ny))
        seg = np.asarray(mask)[1 + sl * 576: 1 + (sl + 1) * 576].reshape(32, 18).astype(bool)
        if not seg[row, col]:
            rr, cc = np.nonzero(seg)
            if len(rr) == 0:
                self.stats["play_slot_closed"] += 1
                return 0, None
            k = int(np.argmin((rr - row) ** 2 + (cc - col) ** 2))
            row, col = int(rr[k]), int(cc[k])
            self.stats["play_snapped"] += 1
        if int(a.get("execute_offset_ticks") or 0):
            self.stats["offset_ignored"] += 1
        tick = self.h(o, "tick")
        c = CARD_ID.get(self.voc[int(o[self.H["hand_card"][sl]])])
        if a.get("card_id") is not None and int(a["card_id"]) != c:
            self.stats["card_mismatch"] += 1
        self.own_cmds.append((tick + self.s.play_delay_ticks, c, self.nat_pos(col * 1000 + 500, row * 1000 + 500)))
        return self.s.play(sl, col, row), (sl, col, row, c)
