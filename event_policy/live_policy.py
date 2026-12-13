"""The frozen event policy as a step-by-step decision maker (for the live runner and for offline replays).

It keeps the play history of both sides and, when asked at match time ``t`` with the current hand, answers
"wait" or "play card C at cell (x, y)".  The state is built by exactly the code path of the offline evaluation
(tdata.grid_samples -> data.tensorize), which ``selfcheck`` verifies on a real battle.

  from live_policy import EventPolicyLive
  pol = EventPolicyLive(card_ckpt, timing_ckpt, tau)
  pol.reset()
  pol.own_play(t, "hog-rider", x, y) / pol.opp_play(t, "giant", x, y)       # as they happen (cells: 18 x 32,
  d = pol.decide(t, hand=["cannon", ...4 cards], next_card="the-log", elixir=7)   #  enemy king y = 0, ours y = 31)
  d["play"], d["card"], d["x"], d["y"], d["p_play"]

Self check:  live_policy.py selfcheck --card CKPT --timing CKPT [--battles 3]
"""
from __future__ import annotations

import argparse
import bisect
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from data import HOG26, K_HIST, Vocab, cost_of, tensorize
from model import H, W
from tdata import gain

HERE = Path(__file__).resolve().parent
FROZEN_TAU = 0.1256             # chosen on the public-corpus hold-out (joint_eval.py tau), see RESULTS.md 3.9


def load_card_model(path, dev):
  from eval_external import load_model
  return load_model(path, dev)


def load_timing_model(path, dev):
  from train_t import TimingNet
  ck = torch.load(path, map_location="cpu")
  m = TimingNet(ck["vocab"], Namespace(**ck["args"])).to(dev)
  m.load_state_dict(ck["state"])
  return m.eval(), ck["vocab"]


def window_scores(logp):
  """(H, W) probability mass of every cell's 3 x 3 neighbourhood (the decode used in the evaluation)."""
  p = logp.exp().view(1, 1, H, W)
  s = torch.nn.functional.avg_pool2d(p, 3, 1, 1, count_include_pad=True) + 1e-6 * p
  return s.view(H, W)


class EventPolicyLive:
  def __init__(self, card_ckpt, timing_ckpt, tau=FROZEN_TAU, device="cpu", deck=HOG26):
    self.dev = torch.device(device)
    self.card_model, self.vocab = load_card_model(card_ckpt, self.dev)
    self.timing_model, tv = load_timing_model(timing_ckpt, self.dev)
    assert list(tv) == list(self.vocab.cards), "card and timing models must share one vocabulary"
    self.tau = float(tau)
    self.deck = list(deck)
    self.reset()

  # ------------------------------------------------------------------ history
  def reset(self):
    self.events = []            # (t, who 0 own / 1 opp, card, var, x, y), sorted by t

  def _add(self, t, who, card, x, y):
    e = (float(t), who, str(card), 0, int(min(max(x, 0), W - 1)), int(min(max(y, 0), H - 1)))
    i = bisect.bisect_right([ev[0] for ev in self.events], e[0])
    self.events.insert(i, e)

  def own_play(self, t, card, x, y):
    self._add(t, 0, card, x, y)

  def opp_play(self, t, card, x, y):
    self._add(t, 1, card, x, y)

  # ------------------------------------------------------------------ state
  def sample(self, t, hand, next_card, elixir=None):
    """The model input at match time ``t`` (same dictionary as tdata.grid_samples builds)."""
    hist = [e for e in self.events if e[0] <= t]
    el, t_prev, last_t = [5.0, 5.0], 0.0, [0.0, 0.0]
    for e in hist:                                          # elixir simulated from the plays (as in training)
      for k in (0, 1):
        el[k] = min(10.0, el[k] + gain(t_prev, e[0]))
      t_prev = e[0]
      el[e[1]] = max(0.0, el[e[1]] - cost_of(e[2])); last_t[e[1]] = e[0]
    e_now = [min(10.0, el[k] + gain(t_prev, t)) for k in (0, 1)]
    if elixir is not None:                                  # live: the bar we can read beats the simulation
      e_now[0] = float(elixir)
    hand = list(hand)
    return {"battle": "live", "side": "team", "player": "live", "is_hog26": True, "t": float(t),
            "e_own": e_now[0], "e_opp": e_now[1], "dt_own": t - last_t[0], "dt_opp": t - last_t[1],
            "hand": hand, "hand_var": [0, 0, 0, 0], "next": next_card, "label": 0, "card": hand[0], "cell": (0, 0),
            "hist": hist[-K_HIST:], "n_own": sum(1 for e in hist if e[1] == 0), "n_opp": sum(1 for e in hist if e[1] == 1)}

  @torch.no_grad()
  def forward(self, d):
    A = tensorize([d], self.vocab)
    A["h_var"][:] = 0; A["hand_var"][:] = 0                 # the public corpus has no evolution / hero flags
    b = {k: torch.as_tensor(v).to(self.dev) for k, v in A.items()}
    b["nlab"] = torch.zeros(1, dtype=torch.long, device=self.dev); b["tbin"] = b["nlab"]
    p_play = float(self.timing_model.probs(self.timing_model(b)[0])[0, 0])
    logits, lp = self.card_model.all_placements(b)
    return p_play, logits[0].softmax(-1).cpu().numpy(), lp[0]

  # ------------------------------------------------------------------ decision
  def decide(self, t, hand, next_card, elixir=None, legal=None, affordable_only=True, blocked=None):
    """``legal(card) -> bool array (H, W)`` restricts the cell (e.g. own half); default: every cell.
    ``blocked``: hand indices (0..3) that may never be picked (opt-in non-blocking play confirmation: a played
    slot stays blocked until its rotation proof); None / empty = unchanged behaviour.
    Returns a dict; ``play`` is False when the timing model says wait or no card is affordable."""
    blocked = frozenset(int(k) for k in blocked) if blocked else frozenset()
    d = self.sample(t, hand, next_card, elixir)
    p_play, p_card, lp = self.forward(d)
    order = np.argsort(-p_card)
    pick = None
    for k in order:
      if int(k) in blocked:
        continue
      if not affordable_only or elixir is None or float(elixir) >= cost_of(hand[k]):
        pick = int(k)
        break
    out = {"t": float(t), "p_play": p_play, "tau": self.tau, "play": False, "card": None, "slot_index": None,
           "x": None, "y": None, "card_probs": {hand[k]: float(p_card[k]) for k in range(4)},
           "top_card": hand[int(order[0])], "e_own": d["e_own"], "e_opp": d["e_opp"], "history": len(d["hist"])}
    if blocked:
      out["blocked"] = sorted(blocked)
    if pick is None:
      out["reason"] = "no_affordable_unblocked_card" if blocked else "no_affordable_card"
      return out
    s = window_scores(lp[pick])
    if legal is not None:
      mask = torch.as_tensor(np.asarray(legal(hand[pick]), bool), device=s.device)
      if not bool(mask.any()):
        out["reason"] = "no_legal_cell"
        return out
      s = torch.where(mask, s, torch.full_like(s, -1.0))
    cell = int(s.argmax())
    p_cell = lp[pick].exp().view(H, W)
    out.update({"card": hand[pick], "slot_index": pick, "x": cell % W, "y": cell // W,
                "cell_mass": float(s.view(-1)[cell]) * 9.0,
                "x_probabilities": p_cell.sum(0).cpu().numpy().tolist(), "y_probabilities": p_cell.sum(1).cpu().numpy().tolist()})
    out["play"] = bool(p_play >= self.tau)
    out["reason"] = "play" if out["play"] else "timing_below_threshold"
    return out


def selfcheck(a):
  """Replay real battles through the step-by-step interface and compare with the batch pipeline."""
  from data import load_battles, side_view
  from tdata import grid_samples
  pol = EventPolicyLive(a.card, a.timing, a.tau)
  rng = np.random.default_rng(0)
  n = bad = plays = 0
  worst = 0.0
  done = 0
  for b in load_battles().values():
    v = side_view(b, "team")
    if v is None or not v["is_hog26"]:
      continue
    G = grid_samples(v, 0.5)
    if len(G) < 50:
      continue
    pol.reset()
    ev, i = v["events"], 0
    for g in [G[j] for j in sorted(rng.choice(len(G), 40, replace=False))]:
      while i < len(ev) and ev[i][0] <= g["t"]:
        (pol.own_play if ev[i][1] == 0 else pol.opp_play)(ev[i][0], ev[i][2], ev[i][4], ev[i][5]); i += 1
      d = pol.sample(g["t"], g["hand"], g["next"])
      same = all(abs(d[k] - g[k]) < 1e-6 for k in ("e_own", "e_opp", "dt_own", "dt_opp")) and d["n_own"] == g["n_own"] \
          and d["n_opp"] == g["n_opp"] and [(e[0], e[1], e[2], e[4], e[5]) for e in d["hist"]] == [(e[0], e[1], e[2], e[4], e[5]) for e in g["hist"]]
      p1, c1, _ = pol.forward(d)
      p2, c2, _ = pol.forward({**g, "hand_var": [0, 0, 0, 0]})
      worst = max(worst, abs(p1 - p2), float(np.abs(c1 - c2).max()))
      bad += not same; n += 1
      out = pol.decide(g["t"], g["hand"], g["next"])
      plays += out["play"]
    done += 1
    if done >= a.battles:
      break
  print(f"selfcheck: battles {done} states {n} state mismatches {bad} max output difference {worst:.2e} "
        f"fires {plays} ({plays / max(n, 1):.3f} of sampled steps)")
  assert bad == 0 and worst < 1e-5, "step-by-step state differs from the batch pipeline"


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("mode", choices=["selfcheck"])
  p.add_argument("--card", default=str(HERE / "frozen" / "pre_v3.pt"))
  p.add_argument("--timing", default=str(HERE / "frozen" / "t_pre_bin_kin_init.pt"))
  p.add_argument("--tau", type=float, default=FROZEN_TAU)
  p.add_argument("--battles", type=int, default=3)
  selfcheck(p.parse_args())
