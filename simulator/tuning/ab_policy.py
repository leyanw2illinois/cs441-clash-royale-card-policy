"""Batched decisions for ab_ checkpoints (ab_model.ABPolicy), 2026-12-07.

ABBatchPolicy(card_ckpt, timing_ckpt, device, mode, ..., abilities=False):
  - plain BS checkpoint (no "ab" key): exactly BSBatchPolicy (abilities impossible).
  - AB checkpoint: same timing head input as before (plays only, so the frozen timing head is unchanged), card model
    input = plays + ability events in the 40-token history (h_abl) + board + info features (needs ab_harness ab=True).
    Card / placement decode identical to BSBatchPolicy (greedy / sample).
  - abilities=True: at every decision look, for each ability slot whose crforge mask is open the head gives
    p = P(fire within W s); "hazard" mode fires with per-look probability 1 - (1 - p)^(dt_look / W) (seeded per game
    [seed, 7373, seat]), "thresh" mode fires when p >= abl_tau.  At most one slot per look.  abilities=False (default):
    the head is never used.
  - log=True (sample mode): card plays as BSBatchPolicy plus the ab_ inputs (bs_decisions.npz), and every look with an
    open ability slot (ab_looks.npz: inputs, open slots, fired slot, p) for outcome-weighted self-imitation.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

import policy_batch as PB
import harness
import simcore as sc
import bs_model as BM
import ab_model as AM
from bs_policy import BSBatchPolicy, SAVE_KEYS, tau_of
from data import K_HIST

ABL_SENT = 9
AB_SAVE = ("h_abl",) + AM.INFO_KEYS + AM.ABL_KEYS


def _name(voc, vid, cache={}):
  vid = int(vid)
  if vid < 0 or vid >= len(voc):
    return None
  key = (id(voc), vid)
  if key not in cache:
    try:
      cache[key] = sc.card_k(voc[vid])
    except Exception:
      cache[key] = None
  return cache[key]


def slot_card(voc, champ, deck_names, deck_flags):
  """KataCR base card of an ability slot's champion row; 'GoblinHero_Flag_Building'-style rows fall back to the
  deck's single hero / champion card."""
  nm = _name(voc, champ)
  if nm is not None:
    return nm
  raw = str(voc[int(champ)]) if 0 <= int(champ) < len(voc) else ""
  for cut in ("_Flag_Building", "_Building", "_Flag"):
    raw = raw.replace(cut, "")
  try:
    return sc.card_k(raw)
  except Exception:
    pass
  hs = [deck_names[q] for q in range(len(deck_names)) if int(deck_flags[q]) & 2 and deck_names[q] is not None]
  if len(hs) == 1:
    return hs[0]
  low = raw.lower()
  for h in hs:
    if h.split("-")[0][:5] in low:
      return h
  return None


class ABBatchPolicy(BSBatchPolicy):
  def __init__(self, card_ckpt, timing_ckpt, device="cuda", mode="greedy", seed0=0, temp=1.0, tau_lo=0.04, tau_hi=0.12,
               log=False, abilities=False, abl_mode="hazard", abl_tau=0.5, abl_bias=None, look_dt=0.56):
    ck = torch.load(card_ckpt, map_location="cpu", weights_only=False)
    self.is_ab = "ab" in ck
    if not self.is_ab:
      assert not abilities, "abilities need an ab_ checkpoint"
      super().__init__(card_ckpt, timing_ckpt, device=device, mode=mode, seed0=seed0, temp=temp, tau_lo=tau_lo,
                       tau_hi=tau_hi, log=log)
      self.abilities = False
      return
    PB.BatchPolicy.__init__(self, harness.WEIGHTS / "pre_v3.pt", timing_ckpt, device=device)
    self.is_bs = True
    self.pol.card_model = AM.build(ck, self.dev).eval()
    self.tok_on = bool(self.pol.card_model.a_tok > 0)           # warm start: ability events stay out of the history
    if abl_bias is not None:
      self.pol.card_model.a_bias.fill_(float(abl_bias))
    assert list(ck["vocab"]) == list(self.pol.vocab.cards)
    self.mode, self.seed0, self.temp, self.tau_lo, self.tau_hi, self.do_log = mode, int(seed0), float(temp), tau_lo, tau_hi, log
    self.abilities, self.abl_mode, self.abl_tau, self.look_dt = bool(abilities), abl_mode, float(abl_tau), float(look_dt)
    self.w_abl = float(ck["ab"].get("w_abl", AM.W_ABL))
    self.first_seen, self.taus, self.rngs, self.arngs, self.last_look = {}, {}, {}, {}, {}
    self.log = {k: [] for k in SAVE_KEYS + BM.BOARD_KEYS + AB_SAVE}
    self.meta = []
    self.alog = {k: [] for k in SAVE_KEYS + BM.BOARD_KEYS + AB_SAVE}
    self.ameta = []
    self.n_fire = 0

  # ------------------------------------------------------------------ features
  def ab_rows(self, reqs, samples0, Bd):
    voc_ = self.pol.vocab
    n = len(reqs)
    i_s = np.zeros((n, AM.N_IS), np.float32)
    i_card = np.zeros((n, AM.N_IT), np.int64)
    i_tf = np.zeros((n, AM.N_IT, AM.N_TF), np.float32)
    u_x = np.zeros((n, BM.U_MAX, AM.N_UX), np.float32)
    a_hero = np.zeros((n, 2), np.int64)
    a_hf = np.zeros((n, 2, AM.N_HF), np.float32)
    a_sf = np.zeros((n, 2, AM.N_SF), np.float32)
    a_avail = np.zeros((n, 2), bool)
    names = [None] * n
    for i, r in enumerate(reqs):
      ar, d0 = r["ab_raw"], samples0[i]
      hd, E, voc, t = ar["hd"], ar["E"], r["voc"], float(r["t"])
      ev = [e for e in r["hist"].events if e[0] <= t]
      own = [e for e in ev if e[1] == 0]
      opp = [e for e in ev if e[1] == 1]
      abl = [e for e in r.get("abl_events", ()) if e[0] <= t]
      oa, ea = [e for e in abl if e[1] == 0], [e for e in abl if e[1] == 1]
      s_ = i_s[i]
      s_[0] = float(hd["elixir"][0]) / 1e5
      rate = 28000.0 / max(float(hd["full_bar_ms"][0]), 1.0)
      s_[1 + (0 if rate < 1.5 else 1 if rate < 2.5 else 2)] = 1.0
      s_[4] = float(hd["overtime"][0] > 0)
      s_[5] = min(max(float(hd["section_left_ms"][0]) / 180000.0, 0.0), 2.0)
      s_[6] = float(hd["enemy_elixir"][0]) / 1e5
      s_[7], s_[8] = float(hd["crowns"][0]) / 3.0, float(hd["crowns_enemy"][0]) / 3.0
      seen = [int(x) for x in hd["enemy_seen"] if int(x) >= 0][:8]
      s_[9] = len(seen) / 8.0
      for q in range(4):
        s_[10 + 4 * q + int(min(max(hd["hand_form"][q], 0), 3))] = 1.0
      s_[26] = t / 300.0
      s_[27], s_[28] = min(len(oa), 5) / 5.0, min(len(ea), 5) / 5.0
      s_[29] = min(t - ea[-1][0], 30.0) / 30.0 if ea else 1.0
      deck = [_name(voc, x) for x in hd["deck"]]
      hand, nxt = list(r["hand"]), r["next"]
      rest = [c for c in deck if c is not None and c not in hand and c != nxt]
      last_own = {}
      for e in own:
        last_own[e[2]] = e[0]
      unk = [c for c in rest if c not in last_own]
      kn = sorted([c for c in rest if c in last_own], key=lambda c: last_own[c])
      for q, c in enumerate((unk + kn)[:3]):
        i_card[i, q] = voc_(c)
        i_tf[i, q] = (q / 3.0, float(c in last_own), 0.0, 0.0, 0.0, 1.0)
      on = [e[2] for e in opp]
      for q, vid in enumerate(seen):
        c = _name(voc, vid)
        if c is None:
          continue
        i_card[i, 3 + q] = voc_(c)
        if c in on:
          li = len(on) - 1 - on[::-1].index(c)
          ps = len(on) - 1 - li
          tl = opp[li][0]
          i_tf[i, 3 + q] = (min(ps, 8) / 8.0, 0.0, float(ps >= 4), min(t - tl, 30.0) / 30.0, q / 8.0, 0.0)
        else:
          i_tf[i, 3 + q] = (1.0, 1.0, 0.0, 1.0, q / 8.0, 0.0)
      # units: extras in bs_model.featurize's order
      aunits = set(int(x) for x in hd["ability_unit"] if int(x) >= 0)
      if E is not None and len(E["row"]):
        m = min(len(E["row"]), BM.U_MAX)
        order = np.argsort(np.where(E["kind"] >= 3, 1, 0), kind="stable")[:m]
        for jj, qq in enumerate(order):
          at = int(E["ability_ticks"][qq])
          u_x[i, jj] = ((1.0 - min(at, 100) / 100.0) if at >= 0 else 0.0, math.log1p(max(float(E["shield"][qq]), 0.0)) / 9.0,
                        float(int(E["id"][qq]) in aunits))
      # ability slots
      for j in range(2):
        ch = int(hd["ability_champion"][j])
        if ch < 0:
          continue
        card = slot_card(voc, ch, deck, hd["deck_slot"])
        a_hero[i, j] = voc_(card) if card is not None else 1
        mine = [e[0] for e in own if e[2] == card] if card is not None else []
        hdt = (t - mine[-1]) if mine else -1.0
        a_hf[i, j] = AM.hero_feats(hdt, len(mine), float(d0["e_own"]), t)
        sf = a_sf[i, j]
        sf[0] = float(hd["abl_mask"][j])
        sf[1] = min(max(int(hd["ability_charges"][j]), 0), 3) / 3.0
        sf[9] = min(max(int(hd["ability_cooldown_ms"][j]), 0), 20000) / 10000.0
        sf[10] = float(int(hd["ability_command_ticks"][j]) > 0)
        uid = int(hd["ability_unit"][j])
        if E is not None and uid >= 0:
          me = np.flatnonzero(E["id"] == uid)
          if len(me):
            q0 = me[0]
            x, y = float(E["x"][q0]), float(E["y"][q0])
            mh = float(E["max_hp"][q0])
            sf[2] = 1.0
            sf[3] = float(E["hp"][q0]) / mh if mh > 0 else 0.0
            sf[4] = min(max(x / 1000.0 / 18.0, 0.0), 1.0)
            sf[5] = min(max((32.0 - y / 1000.0) / 32.0, 0.0), 1.0)
            en = np.flatnonzero((E["side"] == 1) & ((E["kind"] == 1) | (E["kind"] == 2)))
            if len(en):
              dd = np.sqrt(((E["x"][en] - x) / 1000.0) ** 2 + ((E["y"][en] - y) / 1000.0) ** 2)
              sf[6] = min(int((dd <= 3.0).sum()), 5) / 5.0
              sf[7] = min(int((dd <= 6.0).sum()), 5) / 5.0
              sf[8] = min(float(dd.min()) / 10.0, 1.0)
              sf[11] = min(int((E["target"][en] == uid).sum()), 5) / 5.0
            else:
              sf[8] = 1.0
        a_avail[i, j] = bool(hd["abl_mask"][j])
        names[i] = names[i] or {}
        names[i][j] = card
    out = {"i_s": i_s, "i_card": i_card, "i_tf": i_tf, "u_x": u_x, "has_info": np.ones(n, np.float32),
           "a_hero": a_hero, "a_hf": a_hf, "a_sf": a_sf, "a_avail": a_avail}
    return out, names

  # ------------------------------------------------------------------ decisions
  @torch.no_grad()
  def decide_batch(self, reqs):
    if not self.is_ab:
      return super().decide_batch(reqs)
    if not reqs:
      return []
    s0, s1 = [], []
    for r in reqs:
      self.pol.events = r["hist"].events
      d = self.pol.sample(r["t"], r["hand"], r["next"], r["elixir"])
      d["is_hog26"] = set(r["hand"]) <= PB.HOG26_SET
      s0.append(d)
      abl = [(float(e[0]), int(e[1]), str(e[2]), ABL_SENT, -1, -1) for e in r.get("abl_events", ()) if e[0] <= r["t"]] \
          if self.tok_on else []
      if abl:
        hist = sorted([e for e in r["hist"].events if e[0] <= r["t"]] + abl, key=lambda e: (e[0], e[3]))
        d = dict(d, hist=hist[-K_HIST:])
      s1.append(d)
    self.pol.events = []
    A0 = PB.tensorize(s0, self.pol.vocab)
    A0["h_var"][:] = 0
    A0["hand_var"][:] = 0
    A = PB.tensorize(s1, self.pol.vocab)
    A["h_abl"] = (A["h_var"] == ABL_SENT).astype(np.int64)
    A["h_var"][:] = 0
    A["hand_var"][:] = 0
    Bd = self.board_rows(reqs)
    Xd, names = self.ab_rows(reqs, s0, Bd)
    t0 = {k: torch.as_tensor(v).to(self.dev) for k, v in A0.items()}
    b = {k: torch.as_tensor(v).to(self.dev) for k, v in A.items()}
    b.update({k: torch.as_tensor(v).to(self.dev) for k, v in Bd.items()})
    b.update({k: torch.as_tensor(v).to(self.dev) for k, v in Xd.items()})
    n = len(reqs)
    t0["nlab"] = torch.zeros(n, dtype=torch.long, device=self.dev)
    t0["tbin"] = t0["nlab"]
    tm = self.pol.timing_model
    p_play = tm.probs(tm(t0)[0])[:, 0].float().cpu().numpy()
    logits, lp, al = self.pol.card_model.all_with_ability(b)
    p_abl = torch.sigmoid(al).float().cpu().numpy()
    self.forward_calls += 1
    self.rows += n
    out = []
    HW = PB.H * PB.W
    if self.mode == "greedy":
      p_card = logits.softmax(-1).float().cpu().numpy()
    else:
      lc = (logits.float() / self.temp).log_softmax(-1).cpu().numpy()
    for i, r in enumerate(reqs):
      hand, el = r["hand"], r["elixir"]
      o = {"t": float(r["t"]), "p_play": float(p_play[i]), "tau": float(r["tau"]), "play": False, "card": None,
           "slot_index": None, "x": None, "y": None, "reason": "timing_below_threshold", "ability": None}
      out.append(o)
      seed = self.seed0 + int(r["g"])
      gk = (seed, int(r["seat"]))
      dt_look = min(max(float(r["t_look"]) - self.last_look.get(gk, float(r["t_look"]) - self.look_dt), 0.05), 2.0)
      self.last_look[gk] = float(r["t_look"])
      fired = -1
      if self.abilities and Xd["a_avail"][i].any():
        if gk not in self.arngs:
          self.arngs[gk] = np.random.default_rng([seed, 7373, int(r["seat"])])
        ar_ = self.arngs[gk]
        for j in range(2):
          if not Xd["a_avail"][i, j]:
            continue
          pj = float(p_abl[i, j])
          if self.abl_mode == "hazard":
            hz = 1.0 - (1.0 - min(pj, 1.0 - 1e-6)) ** (dt_look / self.w_abl)
            go = ar_.random() < hz
          else:
            go = pj >= self.abl_tau
          if go:
            fired = j
            break
        if fired >= 0:
          o["ability"], o["ability_card"] = fired, names[i].get(fired) if names[i] else None
          self.n_fire += 1
      if self.do_log and self.mode == "sample" and Xd["a_avail"][i].any():
        for k in SAVE_KEYS:
          self.alog[k].append(np.asarray(A[k][i]))
        for k in BM.BOARD_KEYS:
          self.alog[k].append(np.asarray(Bd[k][i]))
        self.alog["h_abl"].append(A["h_abl"][i])
        for k in AM.INFO_KEYS + AM.ABL_KEYS:
          self.alog[k].append(np.asarray(Xd[k][i]))
        self.ameta.append((seed, int(r["seat"]), float(r["t_look"]), fired, float(p_abl[i, 0]), float(p_abl[i, 1]),
                           dt_look))
      # ---- card / placement: BSBatchPolicy's decode
      if self.mode == "greedy":
        if p_play[i] < o["tau"]:
          continue
        pick = None
        for k in np.argsort(-p_card[i]):
          if el is None or float(el) >= PB.cost_of(hand[k]):
            pick = int(k)
            break
        if pick is None:
          o["reason"] = "no_affordable_card"
          continue
        legal = r.get("legal")
        m = np.ones((PB.H, PB.W), bool) if legal is None else np.ascontiguousarray(legal(hand[pick]), dtype=bool)
        if not m.any():
          o["reason"] = "no_legal_cell"
          continue
        p = lp[i, pick].exp().view(1, 1, PB.H, PB.W)
        sc_ = F.avg_pool2d(p, 3, 1, 1, count_include_pad=True) + 1e-6 * p
        mk = torch.as_tensor(m, device=self.dev).view(1, 1, PB.H, PB.W)
        cell = int(torch.where(mk, sc_, torch.full_like(sc_, -1.0)).view(-1).argmax())
      else:
        if seed not in self.taus:
          self.taus[seed] = tau_of(seed, self.tau_lo, self.tau_hi)
          self.rngs[seed] = np.random.default_rng([seed, 9191])
        tau, rng = self.taus[seed], self.rngs[seed]
        o["tau"] = tau
        if p_play[i] < tau:
          continue
        ok = np.array([el is None or float(el) >= PB.cost_of(c) for c in hand])
        if not ok.any():
          o["reason"] = "no_affordable_card"
          continue
        pc = np.where(ok, np.exp(lc[i]), 0.0)
        pc = pc / pc.sum()
        pick = int(rng.choice(4, p=pc))
        legal = r.get("legal")
        m = np.ones((PB.H, PB.W), bool) if legal is None else np.ascontiguousarray(legal(hand[pick]), dtype=bool)
        if not m.any():
          o["reason"] = "no_legal_cell"
          continue
        mk = torch.as_tensor(m.reshape(-1), device=self.dev)
        lq = (lp[i, pick].float() / self.temp).masked_fill(~mk, -1e30).log_softmax(-1)
        pq = lq.exp().double().cpu().numpy()
        cell = int(rng.choice(HW, p=pq / pq.sum()))
        if self.do_log:
          for k in SAVE_KEYS:
            self.log[k].append(np.asarray(A[k][i]))
          for k in BM.BOARD_KEYS:
            self.log[k].append(np.asarray(Bd[k][i]))
          self.log["h_abl"].append(A["h_abl"][i])
          for k in AM.INFO_KEYS + AM.ABL_KEYS:
            self.log[k].append(np.asarray(Xd[k][i]))
          self.meta.append((seed, float(r["t"]), pick, cell % PB.W, cell // PB.W, float(p_play[i]), tau,
                            float(np.log(pc[pick])), float(lq[cell])))
      o.update({"card": hand[pick], "slot_index": pick, "x": cell % PB.W, "y": cell // PB.W, "play": True,
                "reason": "play"})
    return out

  @staticmethod
  def _pack(log):
    D = {k: np.stack(v) for k, v in log.items() if v}
    return {k: (v.astype(np.int16) if v.dtype == np.int64 else
                (v.astype(np.float16) if k in ("h_agef", "u_f", "u_x", "i_tf", "a_sf") else v)) for k, v in D.items()}

  def save_log(self, path):
    if not self.is_ab:
      return super().save_log(path)
    M = np.array(self.meta, dtype=np.float64).reshape(-1, 9)
    D = self._pack(self.log)
    D.update({"seed": M[:, 0].astype(np.int64), "t": M[:, 1].astype(np.float32), "label": M[:, 2].astype(np.int64),
              "x": M[:, 3].astype(np.int64), "y": M[:, 4].astype(np.int64), "p_play": M[:, 5].astype(np.float32),
              "tau": M[:, 6].astype(np.float32), "logp_card": M[:, 7].astype(np.float32),
              "logp_cell": M[:, 8].astype(np.float32)})
    np.savez(path, **D)
    Q = np.array(self.ameta, dtype=np.float64).reshape(-1, 7)
    L = self._pack(self.alog)
    L.update({"seed": Q[:, 0].astype(np.int64), "seat": Q[:, 1].astype(np.int8), "t_look": Q[:, 2].astype(np.float32),
              "fired": Q[:, 3].astype(np.int8), "p0": Q[:, 4].astype(np.float32), "p1": Q[:, 5].astype(np.float32),
              "dt_look": Q[:, 6].astype(np.float32)})
    np.savez(str(path).replace("bs_decisions.npz", "ab_looks.npz"), **L)
    return len(M), len(Q)
