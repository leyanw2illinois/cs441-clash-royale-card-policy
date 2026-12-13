"""crforge games against ghost opponents (gh_, 2026-12-07): seat 0 = our model (bs_harness.ModelSeat, the same look /
lock / latency scheduler, opponent-information channel and request format as bs_harness, board_raw included), seat 1 =
a ghost replaying the opponent side of a FirstLight replay (gh_core.GhostScript).

Game g = (ghost entry e, repetition r) with g = e * reps + r, crforge seed seed0 + g; records carry "ghost" (entry id)
and "rep", so runs with the same seed0 and reps are paired by (ghost, rep).  All cells in the records are in seat 0's
cell frame (18 x 32, enemy king y = 0).

Scoring: a game is cut at the replay's end tick (gh_core.cut_tick) and scored from the tower HPs at that moment
(crowns from towers; winner by crowns, equal = draw); a game crforge ends earlier is scored at its end.
Ghost deal: crforge shuffles each deck from the battle seed, so seat 1's deck is passed pre-arranged (gh_deal) such that
crforge deals it in a deal order that fits the ghost's plays: the pool's reconstructed order, or for a deck with a
starting-hand rule (Elixir Collector) the first other fitting order the shuffle can deal ("deal_try" = its index;
-1 = none, the deck is then passed as reconstructed).  On the first step both seats' hands and next cards are compared
with the oracle ("deal_match" seat 1, "deal0_match" seat 0)."""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

import bs_harness as BH
import cardnames as cn
import gh_core as gc
import gh_deal as gd
import simcore as sc

TOWER6 = ("own_left_hp", "own_right_hp", "own_king_hp", "enemy_left_hp", "enemy_right_hp", "enemy_king_hp")


def run(arm: dict, entries: list, reps: int, seed0: int, out_dir: Path, policy, deck0, slots0=None, n_envs=64,
        threads=2, cut_mode="replay_end", cut_pad_s=3.0, slack_ticks=gc.SLACK_TICKS, snap=1, max_seconds=400.0,
        progress_every=60.0, vb_factory=None, deal_oracle=None):
  """arm: name, tau, live (simcore.LiveParams), legal ("mask" | "live"), strict, shield (must be False).
  deck0: 8 crforge names of our deck (slots0: their flags).  entries: gh_pool entries (ghost decks in kebab names).
  deal_oracle: gh_deal.DealOracle-like (.arrange, .dealt); default: crforge's own (None with a vb_factory = the deck is
  passed in the reconstructed order, as a fake env deals in the given order)."""
  assert not arm.get("shield"), "the ghost harness has no threat shield"
  out_dir.mkdir(parents=True, exist_ok=True)
  n_games = len(entries) * reps
  n_envs = min(n_envs, n_games)
  if vb_factory is None:
    from crforge_env import LadderConfig, VectorBattle
    v = VectorBattle(n_envs, threads, install=str(BH.INSTALL), tables=str(BH.TABLES),
                     config=LadderConfig(decision_ticks=BH.DECISION_TICKS, max_ticks=int(max_seconds * 20)))
  else:
    v = vb_factory(n_envs)
  oracle = deal_oracle if deal_oracle is not None else (gd.DealOracle(v._tables) if vb_factory is None else None)
  s = v.schema
  voc = list(v.vocabulary)
  EVO, HERO = int(s.slot_evolution), int(s.slot_hero)
  hx = lambda k: int(np.ravel(s.header[k])[0])
  H = {k: hx(k) for k in ("tick", "elixir", "next_card", "entity_count") + BH.TOWER_KEYS +
       ("own_right_max_hp", "enemy_right_max_hp")}
  HAND = np.ravel(s.header["hand_card"]).astype(int)
  HPEND = np.ravel(s.header["hand_pending"]).astype(int)
  I = {k: int(np.ravel(s.info[k])[0]) for k in ("winner", "crowns_0", "crowns_1", "illegal_0", "illegal_1", "fault",
                                                "truncated")}
  SLOT = BH.SLOT
  MAXK = ("own_left_max_hp", "own_right_max_hp", "own_king_max_hp", "enemy_left_max_hp", "enemy_right_max_hp",
          "enemy_king_max_hp")
  cfg0 = BH.default_cfg(arm)
  lp0 = cfg0["live"]
  lat = int(round(lp0.latency / BH.DT))
  ring = np.zeros((lat + 2, n_envs, v.observations.shape[2]), np.int32) if lat else None
  deck0 = list(deck0)
  slots0 = list(slots0) if slots0 is not None else [0] * 8

  def board_raw(o):                      # as bs_harness.board_raw (seat frame)
    n = int(o[H["entity_count"]])
    E = None
    if n:
      c = s.columns(o)
      E = {k: np.asarray(c[k][:n]) for k in ("id", "kind", "side", "row", "x", "y", "hp", "max_hp", "deploy_ms")}
    return E, [float(o[H[q]]) for q in BH.TOWER_KEYS[:6]], [float(o[H[q]]) for q in MAXK]

  def hand_names(o):
    return [sc.card_k(voc[int(c)]) if c >= 0 and not o[HPEND[q]] else None for q, c in enumerate(o[HAND])]

  class Game:
    def __init__(self, g, step0, plan):
      self.g, self.step0 = g, step0
      self.e = entries[g // reps]
      self.rep = g % reps
      self.seed = seed0 + g
      self.seat = BH.ModelSeat(0, self.seed, cfg0)
      self.cut, self.cut_src = gc.cut_tick(self.e, cut_mode, int(round(cut_pad_s * 20)), int(max_seconds * 20))
      self.ghost = gc.GhostScript(self.e["plays"], self.cut, slack_ticks)
      self.deal = self.deal0 = None
      self.want, self.deal_try = plan[2], plan[3]
      self.opp_plays = []
      self.crown_ticks_for, self.crown_ticks_against = [], []
      self.cr_prev = (0, 0)
      self.first_own = self.first_enemy = None
      self.refusals = {}
      self.pending_ghost = None          # (play index, card, x, y, tick) submitted this step

  flag_code = lambda f: EVO if f == 1 else HERO if f == 2 else 0

  def ghost_deck(e, seed):
    """(crforge deck to pass, its slot flags, kebab order crforge should deal, deal_try)."""
    pl = gd.ghost_plan(oracle, seed, e, cn.KEBAB2CF, flag_code) if oracle is not None else None
    if pl is None:
      return ([cn.KEBAB2CF[c] for c in e["ghost_deck"]], [flag_code(f) for f in e["ghost_flags"]],
              list(e["ghost_deck"]), 0 if oracle is None else -1)
    return pl

  fout = open(out_dir / "games.jsonl", "w")
  done_n, step, next_g = 0, 0, 0
  games = [None] * n_envs
  active = np.zeros(n_envs, bool)
  t_wall0 = last_prog = time.time()

  def start_batch():
    nonlocal next_g
    ids = list(range(next_g, min(next_g + n_envs, n_games)))
    pad = ids + [ids[-1]] * (n_envs - len(ids))
    d1 = [ghost_deck(entries[g // reps], seed0 + g) for g in pad]
    v.reset([seed0 + g for g in pad], [list(deck0) for _ in pad], [d[0] for d in d1], slots1=[d[1] for d in d1],
            slots0=[list(slots0) for _ in pad], setup0=None, setup1=None)
    for i in range(n_envs):
      games[i] = Game(ids[i], step, d1[i]) if i < len(ids) else None
      active[i] = i < len(ids)
    next_g += len(ids)

  def finish(i, G, o, t, done):
    tw = {k: int(o[H[k]]) for k in TOWER6}
    cf, ca = gc.crowns_from_towers(*(tw[k] for k in TOWER6))
    inf = v.infos[i]
    if done:
      cf, ca = int(inf[I["crowns_0"]]), int(inf[I["crowns_1"]])
      win = int(inf[I["winner"]])
    else:
      win = gc.winner_of(cf, ca)
    st = G.seat.st
    gs = G.ghost.finish()
    se = gs["script_end_tick"]
    rec = {"g": G.g, "seed": G.seed, "ghost": G.e["id"], "rep": G.rep, "t_end": round(t, 2), "winner": win,
           "crowns_for": cf, "crowns_against": ca, "ended_by": "crforge" if done else "cut",
           "fault": int(inf[I["fault"]]) if done else 0, "truncated": int(inf[I["truncated"]]) if done else 0,
           "elixir_end": round(float(o[H["elixir"]]) / 10000.0, 3), "towers_end": tw,
           "princess_max": int(o[H["own_left_max_hp"]]), "enemy_princess_max": int(o[H["enemy_left_max_hp"]]),
           "king_max": int(o[H["own_king_max_hp"]]), "enemy_king_max": int(o[H["enemy_king_max_hp"]]),
           "first_own_tower_t": G.first_own, "first_enemy_tower_t": G.first_enemy,
           "plays": st["plays"], "opp_plays": G.opp_plays, "decisions": st["decisions"], "below_tau": st["below_tau"],
           "looks": st["looks"], "hand_wait": st["hand_wait"], "shield": {}, "mask_reject": st["mask_reject"],
           "submit_fail": st["submit_fail"], "leak": round(st["leak"], 3), "lock_plays": st["lock_plays"],
           "locked_s": G.seat.sched.locked_time(st["lock_plays"], t), "rejects": st["rejects"],
           "cap_s": round(st["cap_s"], 1), "fails": st["fails"],
           "gh": dict(gs, cut_tick=G.cut, cut_src=G.cut_src, deal_match=G.deal, deal0_match=G.deal0, deal_try=G.deal_try,
                      deal_order=G.want, refusals=G.refusals,
                      crown_ticks_for=G.crown_ticks_for, crown_ticks_against=G.crown_ticks_against,
                      crowns_for_after_script=gc.crowns_after_script(G.crown_ticks_for, se),
                      crowns_against_after_script=gc.crowns_after_script(G.crown_ticks_against, se),
                      pro_crowns=G.e.get("pro_crowns"), our_side=G.e.get("our_side"),
                      tag=G.e.get("tag"))}
    if done and rec["fault"]:
      si = v.seat_info(int(i), 0)
      rec["fault_text"] = f"{si.get('fault')}: {str(si.get('fault_message'))[:300]}"
    fout.write(json.dumps(rec) + "\n"); fout.flush()

  v.set_autoreset(True)
  start_batch()
  while True:
    if not active.any():
      if next_g >= n_games:
        break
      start_batch()
    obs = v.observations
    if ring is not None:
      ring[step % ring.shape[0]] = obs[:, 0]
    actions = np.zeros((n_envs, 2), np.int32)
    tick = obs[:, 0, H["tick"]]
    reqs, req_who = [], []
    act_idx = np.flatnonzero(active)
    # cut games that reached the replay's end
    for i in act_idx:
      G = games[i]
      if int(tick[i]) >= G.cut:
        finish(i, G, obs[i, 0], tick[i] / 20.0, False)
        done_n += 1; active[i] = False; games[i] = None
    act_idx = np.flatnonzero(active)
    for i in act_idx:
      G = games[i]; S = G.seat
      t = tick[i] / 20.0
      if G.deal is None:                 # does crforge deal both decks as the oracle says?
        o1 = obs[i, 1]
        h1 = [sc.card_k(voc[int(c)]) if c >= 0 else None for c in o1[HAND]]
        G.deal = bool(set(h1) == set(G.want[:4]) and sc.card_k(voc[int(o1[H["next_card"]])]) == G.want[4])
        if oracle is not None:
          w0 = [sc.card_k(c) for c in oracle.dealt(G.seed, 0, deck0)]
          o0 = obs[i, 0]
          h0 = [sc.card_k(voc[int(c)]) if c >= 0 else None for c in o0[HAND]]
          G.deal0 = bool(set(h0) == set(w0[:4]) and sc.card_k(voc[int(o0[H["next_card"]])]) == w0[4])
      for ev in S.chan.pop_due(t):
        S.hist.add(ev[1], 1, ev[2], ev[3], ev[4])
      if not S.sched.look_due(t):
        continue
      t_p, free = S.sched.take_look(t)
      if lat:
        kb = min(lat, step - G.step0)
        o = ring[(step - kb) % ring.shape[0], i]
      else:
        o = obs[i, 0]
      S.st["looks"] += 1
      if not free:
        continue
      ids = o[HAND]
      if (ids < 0).any() or o[HPEND].any():
        S.st["hand_wait"] += 1
        continue
      hand = [sc.card_k(voc[int(c)]) for c in ids]
      nxt = sc.card_k(voc[int(o[H["next_card"]])])
      el = o[H["elixir"]] / 10000.0
      el = math.floor(el + 1e-9) if lp0.elixir_floor else float(el)
      if cfg0["legal"] == "mask":
        mrow = v.masks[i, 0]

        def legal(card, mrow=mrow, hand=hand):
          cm = sc.seg_to_cell_mask(mrow[1 + hand.index(card) * SLOT: 1 + (hand.index(card) + 1) * SLOT])
          return cm if card in sc.ANYWHERE_CARDS_K else cm & BH.OWN_HALF
      else:
        legal = BH.live_legal
      reqs.append({"hist": S.hist, "t": t_p, "hand": hand, "next": nxt, "elixir": el, "tau": cfg0["tau"],
                   "legal": legal, "t_look": t, "g": G.g, "seat": 0,
                   "towers": [float(o[H[q]]) for q in BH.TOWER_KEYS], "board_raw": board_raw(o)})
      req_who.append(i)
    if reqs:
      for i, r, d in zip(req_who, reqs, policy.decide_batch(reqs)):
        S = games[i].seat
        S.st["decisions"] += 1
        S.st["below_tau"] += int(d["p_play"] < cfg0["tau"])
        if d["play"]:
          lock = S.sched.commit_play(r["t_look"], {"card": d["card"], "x": int(d["x"]), "y": int(d["y"]), "src": "model"})
          S.st["lock_plays"].append((r["t_look"], lock))
    for i in act_idx:
      G = games[i]; S = G.seat
      t = tick[i] / 20.0
      # our submission (as bs_harness)
      if S.sched.submit_due(t):
        P = S.sched.pop_submit()
        o = obs[i, 0]
        hand = hand_names(o)
        if P["card"] not in hand:
          S.st["submit_fail"] += 1; S.st["fails"]["not_in_hand"] = S.st["fails"].get("not_in_hand", 0) + 1
        else:
          q = hand.index(P["card"])
          cm = sc.seg_to_cell_mask(v.masks[i, 0, 1 + q * SLOT: 1 + (q + 1) * SLOT])
          if cfg0["legal"] == "live":
            cm = cm & BH.live_legal(P["card"])
          elif P["card"] not in sc.ANYWHERE_CARDS_K:
            cm = cm & BH.OWN_HALF
          x, y = P["x"], P["y"]
          ok = True
          if not cm[y, x]:
            nl = sc.nearest_legal(cm, x, y)
            if nl is None:
              S.st["submit_fail"] += 1; S.st["fails"]["slot_closed"] = S.st["fails"].get("slot_closed", 0) + 1
              ok = False
            else:
              S.st["mask_reject"] += 1
              S.st["rejects"].append([P["card"], P["src"], x, y, nl[0], nl[1]])
              x, y = nl
          if ok:
            col, row = sc.cell_to_own_tile(x, y)
            actions[i, 0] = s.play(q, col, row)
            S.pending_cmd = (t, P["card"], x, y, P["src"])
      # the ghost
      gh = G.ghost
      gh.advance(int(tick[i]))
      if gh.pending:
        o1 = obs[i, 1]
        h1 = hand_names(o1)
        m1 = v.masks[i, 1]

        def cell_ok(q, x, y, m1=m1):
          c1, r1 = gc.cell_to_opp_tile(x, y)
          return bool(m1[1 + q * SLOT + r1 * sc.GRID_W + c1])

        def slot_open(q, m1=m1):
          return bool(np.any(m1[1 + q * SLOT: 1 + (q + 1) * SLOT]))

        ch = gh.choose(h1, cell_ok, slot_open, snap)
        if ch is not None:
          j, q, x, y, snapped = ch
          c1, r1 = gc.cell_to_opp_tile(x, y)
          actions[i, 1] = s.play(q, c1, r1)
          gh.submitted(j, snapped)
          G.pending_ghost = (j, gh.plays[j][1], x, y, int(tick[i]))
    ill_before = v.infos[:, [I["illegal_0"], I["illegal_1"]]].copy()
    v.actions[:] = actions
    v.step()
    step += 1
    obs = v.observations
    ill_after = v.infos[:, [I["illegal_0"], I["illegal_1"]]]
    tick2 = obs[:, 0, H["tick"]]
    for i in act_idx:
      G = games[i]; S = G.seat
      t = tick2[i] / 20.0
      if actions[i, 0] and S.pending_cmd is not None:
        tp, card, x, y, src = S.pending_cmd
        S.pending_cmd = None
        if ill_after[i, 0] > ill_before[i, 0]:
          S.st["submit_fail"] += 1; S.st["fails"]["refused"] = S.st["fails"].get("refused", 0) + 1
        else:
          S.hist.add(tp, 0, card, x, y)
          S.st["plays"].append([round(tp, 2), card, x, y, src])
      if G.pending_ghost is not None:
        j, card, x, y, tk = G.pending_ghost
        G.pending_ghost = None
        ok = ill_after[i, 1] == ill_before[i, 1]
        if not ok:
          why = str(v.seat_info(int(i), 1).get("last_refusal"))
          G.refusals[why] = G.refusals.get(why, 0) + 1
        G.ghost.answer(tk, bool(ok))            # delay = submission tick - recorded tick
        if ok:
          tp = tk / 20.0
          S.chan.on_play(tp, card, x, y)
          G.opp_plays.append([round(tp, 2), card, x, y, "ghost", j])
      o = obs[i, 0]
      el = o[H["elixir"]] / 10000.0
      if el >= 10.0 - 1e-6:
        S.st["leak"] += BH.DT * sc.elixir_rate(t)
        S.st["cap_s"] += BH.DT
      cr = gc.crowns_from_towers(*(int(o[H[k]]) for k in TOWER6))
      if not v.dones[i]:
        G.crown_ticks_for += [int(tick2[i])] * max(0, cr[0] - G.cr_prev[0])
        G.crown_ticks_against += [int(tick2[i])] * max(0, cr[1] - G.cr_prev[1])
        G.cr_prev = (max(cr[0], G.cr_prev[0]), max(cr[1], G.cr_prev[1]))
        if G.first_own is None and min(o[H["own_left_hp"]], o[H["own_right_hp"]]) <= 0:
          G.first_own = round(t, 2)
        if G.first_enemy is None and min(o[H["enemy_left_hp"]], o[H["enemy_right_hp"]]) <= 0:
          G.first_enemy = round(t, 2)
      if v.dones[i]:
        finish(i, G, o, t, True)
        done_n += 1; active[i] = False; games[i] = None
    if time.time() - last_prog > progress_every:
      last_prog = time.time()
      el_w = time.time() - t_wall0
      print(f"[{arm['name']}] {done_n}/{n_games} games, {el_w:.0f}s, {done_n / max(el_w, 1e-9):.2f} games/s", flush=True)
  fout.close()
  wall = time.time() - t_wall0
  v.close()
  meta = {"arm": {k: (asdict(x) if k == "live" else x) for k, x in arm.items()}, "opp": "ghost", "n_games": n_games,
          "n_ghosts": len(entries), "reps": reps, "seed0": seed0, "n_envs": n_envs, "threads": threads,
          "cut_mode": cut_mode, "cut_pad_s": cut_pad_s, "slack_ticks": slack_ticks, "snap": snap,
          "wall_s": round(wall, 1), "games_per_s": round(n_games / max(wall, 1e-9), 3),
          "forward_calls": getattr(policy, "forward_calls", None), "rows": getattr(policy, "rows", None),
          "steps": step, "sim_step_s": BH.DT}
  with open(out_dir / "meta.json", "w") as f:
    json.dump(meta, f, indent=1)
  return meta
