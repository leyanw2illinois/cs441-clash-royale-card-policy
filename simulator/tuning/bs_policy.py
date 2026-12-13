"""Batched decisions for plain or board-state (BS) card/placement checkpoints (agent E, 2026-12-07).

BSBatchPolicy(card_ckpt, timing_ckpt, device, mode="greedy" | "sample", ...): same model input and timing head as
policy_batch.BatchPolicy; a BS checkpoint (key "bs") also gets the exact board from req["board_raw"] (bs_harness.py).
greedy = BatchPolicy's decode (best affordable card, 3x3-window cell argmax among legal cells, play if p >= tau).
sample = si_gen's exploration (per-game tau U(tau_lo, tau_hi), card and cell sampled at temperature temp) and logs every
play (model input + board + action) for self-imitation.
"""
import numpy as np
import torch
import torch.nn.functional as F

import policy_batch as PB
import harness
import bs_model as BM
from eval_external import load_model

SAVE_KEYS = ("h_card", "h_who", "h_var", "h_age", "h_agef", "h_x", "h_y", "h_rank", "hand", "hand_var", "next", "ctx", "hog")


def tau_of(seed, lo, hi):
  return float(np.random.default_rng([int(seed), 7171]).uniform(lo, hi))


class BSBatchPolicy(PB.BatchPolicy):
  def __init__(self, card_ckpt, timing_ckpt, device="cuda", mode="greedy", seed0=0, temp=1.0, tau_lo=0.04, tau_hi=0.12,
               log=False):
    super().__init__(harness.WEIGHTS / "pre_v3.pt", timing_ckpt, device=device)   # sample() building + timing head
    ck = torch.load(card_ckpt, map_location="cpu", weights_only=False)
    self.is_bs = "bs" in ck
    if self.is_bs:
      self.pol.card_model = BM.build(ck, None, self.dev).eval()
    else:
      self.pol.card_model, _ = load_model(str(card_ckpt), self.dev)
    assert list(ck["vocab"]) == list(self.pol.vocab.cards)
    self.mode, self.seed0, self.temp, self.tau_lo, self.tau_hi, self.do_log = mode, int(seed0), float(temp), tau_lo, tau_hi, log
    self.first_seen, self.taus, self.rngs = {}, {}, {}
    self.log = {k: [] for k in SAVE_KEYS + BM.BOARD_KEYS}
    self.meta = []

  def board_rows(self, reqs):
    rows = []
    for r in reqs:
      E, tw, mx = r["board_raw"]
      fs = self.first_seen.setdefault((int(r["g"]), int(r["seat"])), {})
      rows.append(BM.featurize(E, tw, mx, float(r["t"]), fs))
    return {k: np.stack([q[k] for q in rows]) for k in BM.BOARD_KEYS}

  @torch.no_grad()
  def decide_batch(self, reqs):
    if not reqs:
      return []
    samples = []
    for r in reqs:
      self.pol.events = r["hist"].events
      d = self.pol.sample(r["t"], r["hand"], r["next"], r["elixir"])
      d["is_hog26"] = set(r["hand"]) <= PB.HOG26_SET
      samples.append(d)
    self.pol.events = []
    A = PB.tensorize(samples, self.pol.vocab)
    A["h_var"][:] = 0
    A["hand_var"][:] = 0
    Bd = self.board_rows(reqs) if (self.is_bs or self.do_log) else None
    b = {k: torch.as_tensor(v).to(self.dev) for k, v in A.items()}
    if self.is_bs:
      b.update({k: torch.as_tensor(v).to(self.dev) for k, v in Bd.items()})
    n = len(reqs)
    b["nlab"] = torch.zeros(n, dtype=torch.long, device=self.dev)
    b["tbin"] = b["nlab"]
    tm = self.pol.timing_model
    p_play = tm.probs(tm(b)[0])[:, 0].float().cpu().numpy()
    logits, lp = self.pol.card_model.all_placements(b)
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
           "slot_index": None, "x": None, "y": None, "reason": "timing_below_threshold"}
      out.append(o)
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
        seed = self.seed0 + int(r["g"])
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
          self.meta.append((seed, float(r["t"]), pick, cell % PB.W, cell // PB.W, float(p_play[i]), tau,
                            float(np.log(pc[pick])), float(lq[cell])))
      o.update({"card": hand[pick], "slot_index": pick, "x": cell % PB.W, "y": cell // PB.W, "play": True,
                "reason": "play"})
    return out

  def save_log(self, path):
    M = np.array(self.meta, dtype=np.float64).reshape(-1, 9)
    D = {k: np.stack(v) for k, v in self.log.items() if v}
    D = {k: (v.astype(np.int16) if v.dtype == np.int64 else (v.astype(np.float16) if k in ("h_agef", "u_f") else v))
         for k, v in D.items()}
    D.update({"seed": M[:, 0].astype(np.int64), "t": M[:, 1].astype(np.float32), "label": M[:, 2].astype(np.int64),
              "x": M[:, 3].astype(np.int64), "y": M[:, 4].astype(np.int64), "p_play": M[:, 5].astype(np.float32),
              "tau": M[:, 6].astype(np.float32), "logp_card": M[:, 7].astype(np.float32),
              "logp_cell": M[:, 8].astype(np.float32)})
    np.savez(path, **D)
    return len(M)


class SeatRouter:
  def __init__(self, by_seat, default):
    self.by_seat, self.default = by_seat, default
    self.dev = next(iter(by_seat.values())).dev

  def _all(self):
    return list(self.by_seat.values()) + ([self.default] if self.default is not None else [])

  @property
  def forward_calls(self):
    return sum(p.forward_calls for p in self._all())

  @property
  def rows(self):
    return sum(p.rows for p in self._all())

  def decide_batch(self, reqs):
    out = [None] * len(reqs)
    groups = {}
    for i, r in enumerate(reqs):
      groups.setdefault(int(r.get("seat", 0)), []).append(i)
    for seat, idx in groups.items():
      pol = self.by_seat.get(seat, self.default)
      for i, d in zip(idx, pol.decide_batch([reqs[i] for i in idx])):
        out[i] = d
    return out
