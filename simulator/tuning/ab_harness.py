"""[ab_harness.py = bsh_harness.py + run(ab=True): each model-seat request also carries ab_raw (human-visible header
fields, ability slots + mask, extra unit columns) and the ability events seen so far (abl_events); a policy answer with
"ability": j taps ability slot j (next free step while the mask allows it, else dropped after 5 steps); successful taps
become ability events of both seats and go to games.jsonl ("abl": per seat [[t, slot, card], ...]).  ab=False (default):
identical to bsh_harness.  (ab_, 2026-12-07)]
[bsh_harness.py = bs_harness.py + optional rule-based abilities (run(abilities=AbilityRule)); bs_harness.py = harness.py + board_raw in each request (agent E, 2026-12-07)]  crforge harness: the event-policy bot (seat 0) against a scripted trainer, the same event model, or crforge's own
ScriptedBot (seat 1), with the live constraints as parameters.

Game g uses crforge seed seed0 + g and RNG streams derived from that seed only, so arms are paired by game.  One record
per game goes to <out>/games.jsonl.  All cells in the records are in SEAT 0's cell frame (18 x 32, enemy king y = 0).

A seat driven by the event model is a ``ModelSeat`` (history, look / lock scheduler, perception, optional threat
shield); it reads only its own seat's observation, which crforge gives in that seat's own frame, so the same frame
conversion serves both seats."""
from __future__ import annotations

import json
import math
import os
import site
import sys
import time
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIM = Path(os.environ.get("CRFORGE_SIM", Path.home() / "katacr-reproduction" / "sim"))
site.addsitedir(str(SIM / "venv" / "lib" / "python3.11" / "site-packages"))   # crforge_env + jpype, appended
os.environ.setdefault("JAVA_HOME", str(SIM / "jdk21"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "vendor" / "ios"))

import numpy as np                                                         # noqa: E402

import simcore as sc                                                       # noqa: E402
from trainer_bot import TrainerBot, TrainerBotV3                           # noqa: E402

INSTALL = SIM / "crforge" / "env" / "build" / "install" / "env"
TABLES = SIM / "crforge-cache" / "tables" / "16.635.8"
WEIGHTS = Path.home() / "katacr-reproduction" / "event_policy" / "out"
OUR_LEVELS = {"Cannon": 14, "Musketeer": 16, "IceGolemite": 13, "Log": 14, "HogRider": 15, "Skeletons": 13,
              "IceSpirits": 13, "Fireball": 14}
SLOT = 576
DECISION_TICKS = 2                     # 0.1 s simulation step
DT = DECISION_TICKS / 20.0
COST_K = {"hog-rider": 4, "musketeer": 4, "cannon": 3, "ice-golem": 2, "ice-spirit": 1, "skeletons": 1, "fireball": 4,
          "the-log": 2}
OWN_HALF = np.zeros((sc.GRID_H, sc.GRID_W), bool)
OWN_HALF[sc.MIN_OWN_Y:] = True
LIVE_LEGAL = {}
TOWER_KEYS = ("own_left_hp", "own_right_hp", "own_king_hp", "enemy_left_hp", "enemy_right_hp", "enemy_king_hp",
              "own_left_max_hp", "own_king_max_hp", "enemy_left_max_hp", "enemy_king_max_hp")


def live_legal(card):
  if card not in LIVE_LEGAL:
    LIVE_LEGAL[card] = sc.bot_legal(card)
  return LIVE_LEGAL[card]


def rng_for(seed: int, stream: int) -> np.random.Generator:
  return np.random.default_rng([int(seed), int(stream)])


def load_arm_policy(device):
  from policy_batch import BatchPolicy
  return BatchPolicy(WEIGHTS / "pre_v3.pt", WEIGHTS / "t_pre_bin_kin_init.pt", device=device)


class ModelSeat:
  """One seat played by the event model.  cfg: tau, shield (bool), live (LiveParams), legal ("live": the phone
  backend's rule, own half except fireball; "mask": crforge's mask, own half except spells / miner / drill),
  strict (raise on an entity row with no class mapping; else count and drop it)."""

  def __init__(self, seat, seed, cfg):
    from policy_batch import History
    self.seat, self.cfg = seat, cfg
    lp = cfg["live"]
    b = 10 * seat
    self.sched = sc.LiveScheduler(lp, rng_for(seed, 1 + b))
    self.perc_rng = rng_for(seed, 2 + b)
    self.chan = sc.OppInfoChannel(lp, rng_for(seed, 3 + b))     # the OTHER side's plays reaching this seat
    self.hist = History()
    self.shield = None
    if cfg.get("shield"):
      from threat_shield import ThreatShield
      self.shield = ThreatShield(**(cfg.get("shield_opts") or {}))
    self.pending_cmd = None
    self.abl = []                      # ab_: ability events (t, who 0 own / 1 opp, hero card) both seats saw
    self.pending_abl = None            # ab_: [slot, card, steps waited]
    self.abl_cmd = None                # ab_: (t, slot, card) submitted this step
    self.ticks = [] if cfg.get("log_ticks") else None
    self.st = {"plays": [], "decisions": 0, "below_tau": 0, "looks": 0, "hand_wait": 0, "shield": {},
               "mask_reject": 0, "submit_fail": 0, "leak": 0.0, "lock_plays": [], "unmapped": {}, "rejects": [],
               "cap_s": 0.0, "fails": {}}


def default_cfg(arm):
  return {"tau": arm["tau"], "shield": arm["shield"], "live": arm["live"], "legal": arm.get("legal", "live"),
          "strict": arm.get("strict", True), "shield_opts": arm.get("shield_opts"), "log_ticks": arm.get("log_ticks", False)}


def run(arm: dict, n_games: int, seed0: int, out_dir: Path, n_envs=64, threads=8, device="cuda", example_games=(),
        policy=None, abilities=None, max_seconds=400.0, progress_every=60.0, opp="trainer", opp_cfg=None, levels="phone",
        deck0=None, decks1=None, slots1=None, game_tags=None, slots0=None, ab=False):
  """opp: "trainer" (scripted TrainerBot), "model" (event model, opp_cfg), "scripted" (crforge ScriptedBot).
  decks1: None (trainer deck for all), one deck (list of 8 crforge names) or one deck per game; slots1 alike.
  levels: "phone" (ours as on the phone, opponent 15) or "11" (everything level 11)."""
  from crforge_env import LadderConfig, ScriptedBot, SideSetup, VectorBattle
  out_dir.mkdir(parents=True, exist_ok=True)
  policy = policy or load_arm_policy(device)
  deck0 = list(deck0 or sc.HOG26_CF)
  per_game0 = isinstance(deck0[0], (list, tuple))          # one deck per game for seat 0 too (self-play)
  per_game = (decks1 is not None and isinstance(decks1[0], (list, tuple))) or per_game0
  if per_game0:
    assert decks1 is not None and isinstance(decks1[0], (list, tuple)), "per-game deck0 needs per-game decks1"
  if decks1 is None:
    decks1 = sc.BEATDOWN_CF
  n_envs = min(n_envs, n_games)
  v = VectorBattle(n_envs, threads, install=str(INSTALL), tables=str(TABLES),
                   config=LadderConfig(decision_ticks=DECISION_TICKS, max_ticks=int(max_seconds * 20)))
  s = v.schema
  voc = list(v.vocabulary)
  hx = lambda k: int(np.ravel(s.header[k])[0])
  H = {k: hx(k) for k in ("tick", "elixir", "own_left_hp", "own_right_hp", "own_king_hp", "enemy_left_hp",
                           "enemy_right_hp", "enemy_king_hp", "own_left_max_hp", "enemy_left_max_hp",
                           "own_king_max_hp", "enemy_king_max_hp", "next_card", "entity_count",
                           "own_right_max_hp", "enemy_right_max_hp")}
  HAND = np.ravel(s.header["hand_card"]).astype(int)
  HPEND = np.ravel(s.header["hand_pending"]).astype(int)
  I = {k: int(np.ravel(s.info[k])[0]) for k in ("winner", "crowns_0", "crowns_1", "illegal_0", "illegal_1", "fault",
                                                "truncated")}
  if levels == "phone":
    setup0 = SideSetup(king_level=15, tower_level=15, card_levels=[OUR_LEVELS[c] for c in deck0])
    setup1 = SideSetup(king_level=15, tower_level=15, card_levels=[15] * 8)
  else:
    setup0 = setup1 = None
  cfg0 = default_cfg(arm)
  cfgs = [cfg0, opp_cfg if opp == "model" else None]
  lat = [int(round(c["live"].latency / DT)) if c else 0 for c in cfgs]
  rings = [np.zeros((lat[k] + 2, n_envs, v.observations.shape[2]), np.int32) if lat[k] else None for k in (0, 1)]
  scripted = ScriptedBot().bind(v) if opp == "scripted" else None
  opp_dt = {"trainer": 0.5, "scripted": 0.3}.get(opp, 0.5)

  class Game:
    def __init__(self, g, step0):
      seed = seed0 + g
      self.g, self.seed, self.step0 = g, seed, step0
      self.seats = [ModelSeat(0, seed, cfg0), ModelSeat(1, seed, opp_cfg) if opp == "model" else None]
      self.trainer = None
      if opp == "trainer":
        self.trainer = (TrainerBotV3 if arm.get("trainer", "v2") == "v3" else TrainerBot)(
          rng_for(seed, 4), **(arm.get("trainer_opts") or {}))
      self.srng = rng_for(seed, 5)
      self.next_opp_t = 0.0
      self.opp_plays, self.pending_opp = [], None
      self.first_own = self.first_enemy = None
      self.log = {"decisions": [], "towers": []} if g in example_games else None
      self.last_sec = -1

  def deck1_of(g):
    return list(decks1[g]) if per_game else list(decks1)

  def slots1_of(g):
    if slots1 is None:
      return [0] * 8
    return list(slots1[g]) if per_game else list(slots1)

  def entities(o):
    n = int(o[H["entity_count"]])
    if n == 0:
      return None
    c = s.columns(o)
    return {k: np.asarray(c[k][:n]) for k in ("row", "side", "kind", "x", "y", "hp")}

  MAXK = ("own_left_max_hp", "own_right_max_hp", "own_king_max_hp", "enemy_left_max_hp", "enemy_right_max_hp",
          "enemy_king_max_hp")

  def board_raw(o):                    # bs_: exact board for the board-state policy (seat frame)
    n = int(o[H["entity_count"]])
    E = None
    if n:
      c = s.columns(o)
      E = {k: np.asarray(c[k][:n]) for k in ("id", "kind", "side", "row", "x", "y", "hp", "max_hp", "deploy_ms")}
    return E, [float(o[H[q]]) for q in TOWER_KEYS[:6]], [float(o[H[q]]) for q in MAXK]

  AB_H = {k: np.ravel(s.header[k]).astype(int) for k in (
    "elixir", "enemy_elixir", "full_bar_ms", "overtime", "section_left_ms", "crowns", "crowns_enemy", "enemy_seen",
    "deck", "deck_slot", "hand_form", "ability_champion", "ability_unit", "ability_state", "ability_cooldown_ms",
    "ability_charges", "ability_command_ticks")} if ab else {}
  UXK = ("id", "kind", "side", "row", "x", "y", "hp", "max_hp", "deploy_ms", "ability_ticks", "shield", "target")

  def ab_raw(o, mrow):                 # ab_: what a human sees / can infer, in the seat's frame (no hidden field)
    n = int(o[H["entity_count"]])
    E = None
    if n:
      c = s.columns(o)
      E = {k: np.asarray(c[k][:n]) for k in UXK}
    hd = {k: np.asarray(o[ix]).astype(np.int64) for k, ix in AB_H.items()}
    hd["abl_mask"] = np.array([bool(mrow[s.first_ability + j]) for j in range(s.ability_slots)])
    return {"E": E, "hd": hd}

  def hand_of(o):
    """KataCR names of the 4 hand cards, or None while a slot is pending / empty (a play of ours is still running)."""
    ids = o[HAND]
    if (ids < 0).any() or o[HPEND].any():
      return None
    return [sc.card_k(voc[int(c)]) for c in ids]

  fout = open(out_dir / "games.jsonl", "w")
  examples, done_n, step = {}, 0, 0
  t_wall0 = last_prog = time.time()
  next_g = 0
  games = [None] * n_envs
  active = np.zeros(n_envs, bool)

  def start_batch():
    nonlocal next_g
    ids = list(range(next_g, min(next_g + n_envs, n_games)))
    pad = ids + [ids[-1]] * (n_envs - len(ids))
    kw = dict(setup0=setup0, setup1=setup1)
    if per_game0:
      kw["slots0"] = [list(slots0[g]) if slots0 is not None else [0] * 8 for g in pad]
      v.reset([seed0 + g for g in pad], [list(deck0[g]) for g in pad], [deck1_of(g) for g in pad],
              slots1=[slots1_of(g) for g in pad], **kw)
    elif per_game:
      v.reset([seed0 + g for g in pad], deck0, [deck1_of(g) for g in pad], slots1=[slots1_of(g) for g in pad], **kw)
    else:
      v.reset([seed0 + g for g in pad], deck0, deck1_of(0), slots1=slots1_of(0) if slots1 is not None else None, **kw)
    for i in range(n_envs):
      if i < len(ids):
        games[i] = Game(ids[i], step); active[i] = True
      else:
        games[i] = None; active[i] = False
    next_g += len(ids)

  v.set_autoreset(per_game)            # per-game decks: batches (finished envs idle on autoreset episodes)
  start_batch()

  while True:
    if not active.any():
      if next_g >= n_games:
        break
      start_batch()
    obs = v.observations
    for k in (0, 1):
      if rings[k] is not None:
        rings[k][step % rings[k].shape[0]] = obs[:, k]
    actions = np.zeros((n_envs, 2), np.int32)
    tick = obs[:, 0, H["tick"]]
    reqs, req_who = [], []
    act_idx = np.flatnonzero(active)
    for i in act_idx:
      G = games[i]
      t = tick[i] / 20.0
      for k in (0, 1):
        S = G.seats[k]
        if S is None:
          continue
        lp = S.cfg["live"]
        for ev in S.chan.pop_due(t):                     # the other side's plays this seat learns about now
          S.hist.add(ev[1], 1, ev[2], ev[3], ev[4])
        if not S.sched.look_due(t):
          continue
        t_p, free = S.sched.take_look(t)
        if lat[k]:
          kb = min(lat[k], step - G.step0)
          o = rings[k][(step - kb) % rings[k].shape[0], i]
        else:
          o = obs[i, k]
        S.st["looks"] += 1
        units = None
        if S.shield is not None or S.ticks is not None:
          E = entities(o)
          units = []
          if E is not None:
            for j in np.flatnonzero((E["side"] == 1) & ((E["kind"] == 1) | (E["kind"] == 2))):
              name = voc[int(E["row"][j])]
              try:
                cls = sc.unit_class(name)
              except sc.UnmappedName:
                if S.cfg.get("strict", True):
                  raise
                S.st["unmapped"][name] = S.st["unmapped"].get(name, 0) + 1
                continue
              if cls is None:
                continue
              x, y = sc.own_pos_to_cont(float(E["x"][j]), float(E["y"][j]))
              units.append((cls, x, y))
          units = sc.perceive_units(units, lp.p_detect, lp.pos_sd, S.perc_rng)
          if S.shield is not None:
            S.shield.observe(units, t_p)
        if not free:
          continue
        hand = hand_of(o)
        if hand is None:
          S.st["hand_wait"] += 1
          continue
        nxt = sc.card_k(voc[int(o[H["next_card"]])])
        el = o[H["elixir"]] / 10000.0
        el = math.floor(el + 1e-9) if lp.elixir_floor else float(el)
        if S.cfg["legal"] == "mask":
          mrow = v.masks[i, k]

          def legal(card, mrow=mrow, hand=hand):
            cm = sc.seg_to_cell_mask(mrow[1 + hand.index(card) * SLOT: 1 + (hand.index(card) + 1) * SLOT])
            return cm if card in sc.ANYWHERE_CARDS_K else cm & OWN_HALF
        else:
          legal = live_legal
        reqs.append({"hist": S.hist, "t": t_p, "hand": hand, "next": nxt, "elixir": el, "tau": S.cfg["tau"],
                     "legal": legal, "t_look": t, "g": G.g, "seat": k, "board_raw": board_raw(o),
                     "towers": [float(o[H[q]]) for q in TOWER_KEYS]})   # critic input for self-play (seat frame)
        if ab:
          reqs[-1].update({"ab_raw": ab_raw(o, v.masks[i, k]), "abl_events": S.abl, "voc": voc})
        req_who.append((i, k))
        if S.ticks is not None:                            # the phone's "decision tick": [t, elixir, history, units, exe, p]
          S.ticks.append([round(t_p, 2), el, min(40, sum(1 for e in S.hist.events if e[0] <= t_p)),
                          [[u[0], round(u[1], 1), round(u[2], 1)] for u in units], None, None])
    if reqs:
      for (i, k), r, d in zip(req_who, reqs, policy.decide_batch(reqs)):
        G = games[i]; S = G.seats[k]
        if ab and d.get("ability") is not None and S.pending_abl is None:
          S.pending_abl = [int(d["ability"]), str(d.get("ability_card")), 0]
        S.st["decisions"] += 1
        S.st["below_tau"] += int(d["p_play"] < S.cfg["tau"])
        choice, src, sk = None, None, None
        if S.shield is not None:                         # ThreatShield.combine = event_policy_backend._shielded + options
          c = S.shield.combine(d, r["hand"], int(r["elixir"]), r["t"], legal=r["legal"])
          sd = c["shield"]
          sk = sd["kind"]
          S.st["shield"][sk] = S.st["shield"].get(sk, 0) + 1
          if str(sd.get("reason", "")).startswith("illegal_cell"):
            S.st["shield"]["illegal_cell"] = S.st["shield"].get("illegal_cell", 0) + 1
          if sd.get("snapped_from") is not None:
            S.st["shield"]["snapped"] = S.st["shield"].get("snapped", 0) + 1
          if c["action"] == "play":
            choice, src = (c["card"], int(c["x"]), int(c["y"])), c["source"]
          elif c["source"] == "shield":
            S.st["shield"]["forced_wait"] = S.st["shield"].get("forced_wait", 0) + int(bool(d["play"]))
        elif d["play"]:
          choice, src = (d["card"], int(d["x"]), int(d["y"])), "model"
        if G.log is not None and k == 0:
          G.log["decisions"].append({"t_look": round(r["t_look"], 2), "t_state": round(r["t"], 2), "elixir": r["elixir"],
                                     "hand": r["hand"], "p_play": round(d["p_play"], 4), "model_card": d["card"],
                                     "model_cell": [d["x"], d["y"]], "model_play": d["play"], "shield": sk,
                                     "chosen": None if choice is None else [choice[0], choice[1], choice[2], src]})
        if S.ticks is not None:
          S.ticks[-1][5] = round(d["p_play"], 4)
        if choice is not None:
          lock = S.sched.commit_play(r["t_look"], {"card": choice[0], "x": choice[1], "y": choice[2], "src": src})
          S.st["lock_plays"].append((r["t_look"], lock))
          if S.ticks is not None:
            S.pending_tick = S.ticks[-1]
    # submissions of earlier choices (the same step when submit_delay is 0)
    for i in act_idx:
      G = games[i]
      t = tick[i] / 20.0
      for k in (0, 1):
        S = G.seats[k]
        if S is None or not S.sched.submit_due(t):
          continue
        P = S.sched.pop_submit()
        o = obs[i, k]
        ids = o[HAND]
        hand = [sc.card_k(voc[int(c)]) if c >= 0 and not o[HPEND[q]] else None for q, c in enumerate(ids)]
        if P["card"] not in hand:
          S.st["submit_fail"] += 1; S.st["fails"]["not_in_hand"] = S.st["fails"].get("not_in_hand", 0) + 1
          continue
        q = hand.index(P["card"])
        cm = sc.seg_to_cell_mask(v.masks[i, k, 1 + q * SLOT: 1 + (q + 1) * SLOT])
        if S.cfg["legal"] == "live":
          cm = cm & live_legal(P["card"])
        elif P["card"] not in sc.ANYWHERE_CARDS_K:
          cm = cm & OWN_HALF
        x, y = P["x"], P["y"]
        if not cm[y, x]:
          nl = sc.nearest_legal(cm, x, y)
          if nl is None:
            S.st["submit_fail"] += 1; S.st["fails"]["slot_closed"] = S.st["fails"].get("slot_closed", 0) + 1
            continue
          S.st["mask_reject"] += 1
          S.st["rejects"].append([P["card"], P["src"], x, y, nl[0], nl[1]])
          x, y = nl
        col, row = sc.cell_to_own_tile(x, y)
        actions[i, k] = s.play(q, col, row)
        S.pending_cmd = (t, P["card"], x, y, P["src"])
      # scripted opponents
      if G.seats[1] is None and t + 1e-9 >= G.next_opp_t:
        G.next_opp_t = t + opp_dt
        o1 = obs[i, 1]
        if G.trainer is not None:
          E = entities(o1)
          units = [] if E is None else [
            {"name": voc[int(E["row"][j])], "side": int(E["side"][j]), "kind": int(E["kind"][j]),
             "x": float(E["x"][j]), "y": float(E["y"][j]), "hp": int(E["hp"][j])} for j in range(len(E["row"]))]
          hand1 = [voc[int(c)] if c >= 0 else "?" for c in o1[HAND]]
          a = G.trainer.act(t, o1[H["elixir"]] / 10000.0, hand1, v.masks[i, 1], units)
          kind = G.trainer.log[-1]["kind"] if a and G.trainer.log else "?"
        else:
          a = int(scripted(o1, v.masks[i, 1], G.srng))
          kind = "scripted"
        if a and 0 < a < s.first_ability:
          actions[i, 1] = a
          sl, col1, row1 = s.decode(int(a))
          G.pending_opp = (t, voc[int(o1[HAND][sl])], col1, row1, kind)
    if abilities is not None:                  # bsh_: rule-based hero / champion abilities (bsh_rules.AbilityRule)
      for i in act_idx:
        for k in (0, 1):
          S = games[i].seats[k]
          if S is None or actions[i, k]:
            continue
          m = v.masks[i, k]
          for j in range(s.ability_slots):
            if m[s.first_ability + j] and abilities.fire(obs[i, k], k, j):
              actions[i, k] = s.first_ability + j
              S.st["abilities"] = S.st.get("abilities", 0) + 1
              break
    if ab:                                     # ab_: the policy's own ability taps
      for i in act_idx:
        for k in (0, 1):
          S = games[i].seats[k]
          if S is None or S.pending_abl is None:
            continue
          j, card, waited = S.pending_abl
          if not actions[i, k] and v.masks[i, k, s.first_ability + j]:
            actions[i, k] = s.first_ability + j
            S.abl_cmd = (tick[i] / 20.0, j, card)
            S.pending_abl = None
          else:
            S.pending_abl[2] += 1
            if S.pending_abl[2] > 5 or not v.masks[i, k, s.first_ability + j]:
              S.st["abl_dropped"] = S.st.get("abl_dropped", 0) + 1
              S.pending_abl = None
    ill_before = v.infos[:, [I["illegal_0"], I["illegal_1"]]].copy()
    v.actions[:] = actions
    v.step()
    step += 1
    obs = v.observations
    ill_after = v.infos[:, [I["illegal_0"], I["illegal_1"]]]
    tick2 = obs[:, 0, H["tick"]]
    for i in act_idx:
      G = games[i]
      t = tick2[i] / 20.0
      for k in (0, 1):
        S = G.seats[k]
        if S is not None and S.abl_cmd is not None:      # ab_: ability tap ran?
          ta, ja, ca = S.abl_cmd
          S.abl_cmd = None
          if ill_after[i, k] > ill_before[i, k]:
            S.st["abl_refused"] = S.st.get("abl_refused", 0) + 1
          else:
            S.abl.append((ta, 0, ca))
            S.st.setdefault("abl_fires", []).append([round(ta, 2), ja, ca])
            O = G.seats[1 - k]
            if O is not None:
              O.abl.append((ta, 1, ca))
        if S is not None and actions[i, k] and S.pending_cmd is not None:
          tp, card, x, y, src = S.pending_cmd
          S.pending_cmd = None
          if ill_after[i, k] > ill_before[i, k]:
            S.st["submit_fail"] += 1; S.st["fails"]["refused"] = S.st["fails"].get("refused", 0) + 1
          else:
            S.hist.add(tp, 0, card, x, y)
            S.st["plays"].append([round(tp, 2), card, x, y, src])
            if S.ticks is not None and getattr(S, "pending_tick", None) is not None:
              lpx = S.cfg["live"]
              S.pending_tick[4] = [card, x, y, COST_K.get(card, 3), round(lpx.latency + lpx.submit_delay, 2)]
              S.pending_tick = None
            O = G.seats[1 - k]
            if O is not None:                            # this play in the other seat's cell frame
              O.chan.on_play(tp, card, sc.GRID_W - 1 - x, sc.GRID_H - 1 - y)
            if k == 1:
              G.opp_plays.append([round(tp, 2), card, sc.GRID_W - 1 - x, sc.GRID_H - 1 - y, "model"])
      if G.pending_opp is not None and actions[i, 1]:
        tp, card_cf, col1, row1, kind = G.pending_opp
        G.pending_opp = None
        if ill_after[i, 1] == ill_before[i, 1]:
          ck = sc.card_k(card_cf)
          x, y = sc.opp_tile_to_cell(col1, row1)
          G.seats[0].chan.on_play(tp, ck, x, y)
          G.opp_plays.append([round(tp, 2), ck, x, y, kind])
      o = obs[i, 0]
      el = o[H["elixir"]] / 10000.0
      if el >= 10.0 - 1e-6:
        G.seats[0].st["leak"] += DT * sc.elixir_rate(t)
        G.seats[0].st["cap_s"] += DT
      if G.first_own is None and min(o[H["own_left_hp"]], o[H["own_right_hp"]]) <= 0:
        G.first_own = round(t, 2)
      if G.first_enemy is None and min(o[H["enemy_left_hp"]], o[H["enemy_right_hp"]]) <= 0:
        G.first_enemy = round(t, 2)
      if G.log is not None and int(t) != G.last_sec:
        G.last_sec = int(t)
        G.log["towers"].append([int(t)] + [int(o[H[k]]) for k in ("own_left_hp", "own_right_hp", "own_king_hp",
                                                                   "enemy_left_hp", "enemy_right_hp", "enemy_king_hp")])
      if v.dones[i]:
        inf = v.infos[i]
        S0 = G.seats[0]
        st = S0.st
        rec = {"g": G.g, "seed": G.seed, "t_end": round(t, 2), "winner": int(inf[I["winner"]]),
               "crowns_for": int(inf[I["crowns_0"]]), "crowns_against": int(inf[I["crowns_1"]]),
               "fault": int(inf[I["fault"]]), "truncated": int(inf[I["truncated"]]), "elixir_end": round(float(el), 3),
               "towers_end": {k: int(o[H[k]]) for k in ("own_left_hp", "own_right_hp", "own_king_hp", "enemy_left_hp",
                                                        "enemy_right_hp", "enemy_king_hp")},
               "princess_max": int(o[H["own_left_max_hp"]]), "enemy_princess_max": int(o[H["enemy_left_max_hp"]]),
               "king_max": int(o[H["own_king_max_hp"]]), "enemy_king_max": int(o[H["enemy_king_max_hp"]]),
               "first_own_tower_t": G.first_own, "first_enemy_tower_t": G.first_enemy,
               "plays": st["plays"], "opp_plays": G.opp_plays, "decisions": st["decisions"],
               "below_tau": st["below_tau"], "looks": st["looks"], "hand_wait": st["hand_wait"], "shield": st["shield"],
               "mask_reject": st["mask_reject"], "submit_fail": st["submit_fail"], "leak": round(st["leak"], 3),
               "lock_plays": st["lock_plays"], "locked_s": S0.sched.locked_time(st["lock_plays"], t),
               "unmapped": st["unmapped"], "rejects": st["rejects"], "cap_s": round(st["cap_s"], 1), "fails": st["fails"]}
        if rec["fault"]:
          si = v.seat_info(int(i), 0)
          rec["fault_text"] = f"{si.get('fault')}: {str(si.get('fault_message'))[:300]}"
        if G.trainer is not None:
          rec["trainer"] = {"t_start": G.trainer.t_start, "build": G.trainer.build, "p_keep": G.trainer.p_keep,
                            "p_defend": G.trainer.p_defend, "lanes": G.trainer.lanes}
        if G.seats[1] is not None:
          s1 = G.seats[1].st
          rec["opp_model"] = {"decisions": s1["decisions"], "below_tau": s1["below_tau"], "submit_fail": s1["submit_fail"],
                              "mask_reject": s1["mask_reject"], "hand_wait": s1["hand_wait"]}
        if ab:
          s1_ = G.seats[1].st if G.seats[1] is not None else {}
          rec["abl"] = [st.get("abl_fires", []), s1_.get("abl_fires", [])]
          rec["abl_dropped"] = [st.get("abl_dropped", 0), s1_.get("abl_dropped", 0)]
          rec["abl_refused"] = [st.get("abl_refused", 0), s1_.get("abl_refused", 0)]
          if G.seats[1] is not None:
            rec["opp_plays_model"] = G.seats[1].st["plays"]
        if abilities is not None:
          rec["abilities"] =[S0.st.get("abilities", 0), G.seats[1].st.get("abilities", 0) if G.seats[1] is not None else 0]
        if game_tags is not None:
          rec["tag"] = game_tags[G.g]
        if S0.ticks is not None:
          rec["ticks"] = S0.ticks
        fout.write(json.dumps(rec) + "\n"); fout.flush()
        if G.log is not None:
          examples[G.g] = {"arm": arm["name"], "seed": G.seed, "record": rec, "decisions": G.log["decisions"],
                           "towers_every_second": G.log["towers"],
                           "columns_towers": ["t", "own_left", "own_right", "own_king", "enemy_left", "enemy_right",
                                              "enemy_king"],
                           "note": "plays / opp_plays rows: [t, card, x, y, source]; cells in our frame"}
        done_n += 1
        if not per_game and next_g < n_games:
          g = next_g; next_g += 1
          v.reset_env(int(i), int(seed0 + g))
          games[i] = Game(g, step)
        else:
          active[i] = False
          games[i] = None
          if not per_game:
            v.reset_env(int(i), 0)       # keep the env steppable; its episode is ignored
    if not per_game:                     # idle envs (no game left for them) must not be stepped while done
      for i in np.flatnonzero(~active & (np.asarray(v.dones) != 0)):
        v.reset_env(int(i), 0)
    if time.time() - last_prog > progress_every:
      last_prog = time.time()
      el_w = time.time() - t_wall0
      print(f"[{arm['name']}] {done_n}/{n_games} games, {el_w:.0f}s, {done_n / max(el_w, 1e-9):.2f} games/s, "
            f"forward calls {policy.forward_calls} rows {policy.rows}", flush=True)
  fout.close()
  wall = time.time() - t_wall0
  v.close()
  for g, ex in examples.items():
    with open(out_dir / f"example_game_{g}.json", "w") as f:
      json.dump(ex, f)
  ser = lambda a_: {k: (asdict(x) if k == "live" else x) for k, x in a_.items()} if a_ else None
  meta = {"arm": ser(arm), "opp": opp, "opp_cfg": ser(opp_cfg), "levels": levels, "n_games": n_games, "seed0": seed0,
          "n_envs": n_envs, "threads": threads, "device": str(policy.dev), "wall_s": round(wall, 1),
          "games_per_s": round(n_games / wall, 3), "forward_calls": policy.forward_calls, "rows": policy.rows,
          "steps": step, "sim_step_s": DT}
  json.dump(meta, open(out_dir / "meta.json", "w"), indent=1)
  return meta
