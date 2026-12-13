"""Batched EventPolicyLive.decide for many simulated games at once (one forward pass per simulation step).

It reuses the vendored, unmodified live_policy.EventPolicyLive (its sample() builds each state, exactly the live
code path) and repeats decide()'s decode per row; check_equal() verifies it against decide() itself."""
from __future__ import annotations

import bisect
import sys
from pathlib import Path
from typing import List

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
VENDOR_EP = HERE / "vendor" / "event_policy"
if str(VENDOR_EP) not in sys.path:
  sys.path.insert(0, str(VENDOR_EP))

from data import cost_of, tensorize            # noqa: E402  (vendored event_policy/data.py)
from live_policy import EventPolicyLive, window_scores   # noqa: E402
from model import H, W                         # noqa: E402
from data import HOG26                         # noqa: E402

HOG26_SET = set(HOG26)


class History:
  """One game's play history in the event policy's format (same insertion rule as EventPolicyLive._add)."""

  def __init__(self):
    self.events: List[tuple] = []

  def add(self, t, who, card, x, y):
    e = (float(t), who, str(card), 0, int(min(max(x, 0), W - 1)), int(min(max(y, 0), H - 1)))
    i = bisect.bisect_right([ev[0] for ev in self.events], e[0])
    self.events.insert(i, e)


class BatchPolicy:
  def __init__(self, card_ckpt, timing_ckpt, device="cpu"):
    self.pol = EventPolicyLive(str(card_ckpt), str(timing_ckpt), device=device)
    self.dev = self.pol.dev
    self.forward_calls = 0
    self.rows = 0

  @torch.no_grad()
  def decide_batch(self, reqs: List[dict]) -> List[dict]:
    """reqs: dicts hist (History), t, hand (4 KataCR names), next, elixir (number), tau, legal (card -> (H, W) bool)."""
    if not reqs:
      return []
    samples = []
    for r in reqs:
      self.pol.events = r["hist"].events
      d = self.pol.sample(r["t"], r["hand"], r["next"], r["elixir"])
      d["is_hog26"] = set(r["hand"]) <= HOG26_SET          # not a model input (tensorize's "hog" array is unused)
      samples.append(d)
    self.pol.events = []
    A = tensorize(samples, self.pol.vocab)
    A["h_var"][:] = 0; A["hand_var"][:] = 0
    b = {k: torch.as_tensor(v).to(self.dev) for k, v in A.items()}
    n = len(reqs)
    b["nlab"] = torch.zeros(n, dtype=torch.long, device=self.dev); b["tbin"] = b["nlab"]
    tm = self.pol.timing_model
    p_play = tm.probs(tm(b)[0])[:, 0].float().cpu().numpy()
    logits, lp = self.pol.card_model.all_placements(b)
    p_card = logits.softmax(-1).float().cpu().numpy()
    self.forward_calls += 1; self.rows += n
    # decide()'s decode for every row at once (live_policy.EventPolicyLive.decide: best affordable card, then the
    # cell with the largest 3 x 3 window mass among the legal cells)
    out, picks, rows, masks = [], [], [], []
    for i, r in enumerate(reqs):
      hand, elixir, d = r["hand"], r["elixir"], samples[i]
      order = np.argsort(-p_card[i])
      pick = None
      for k in order:
        if elixir is None or float(elixir) >= cost_of(hand[k]):
          pick = int(k)
          break
      o = {"t": float(r["t"]), "p_play": float(p_play[i]), "tau": float(r["tau"]), "play": False, "card": None,
           "slot_index": None, "x": None, "y": None, "card_probs": {hand[k]: float(p_card[i][k]) for k in range(4)},
           "top_card": hand[int(order[0])], "e_own": d["e_own"], "e_opp": d["e_opp"], "history": len(d["hist"])}
      out.append(o)
      if pick is None:
        o["reason"] = "no_affordable_card"
        continue
      legal = r.get("legal")
      m = np.ones((H, W), bool) if legal is None else np.asarray(legal(hand[pick]), bool)
      if not m.any():
        o["reason"] = "no_legal_cell"
        continue
      picks.append(pick); rows.append(i); masks.append(m)
    if rows:
      ri = torch.as_tensor(rows, device=self.dev); pi = torch.as_tensor(picks, device=self.dev)
      p = lp[ri, pi].exp().view(-1, 1, H, W)
      sc_ = torch.nn.functional.avg_pool2d(p, 3, 1, 1, count_include_pad=True) + 1e-6 * p
      mk = torch.as_tensor(np.stack(masks), device=self.dev).view(-1, 1, H, W)
      cells = torch.where(mk, sc_, torch.full_like(sc_, -1.0)).view(len(rows), -1).argmax(1).cpu().numpy()
      for i, pick, cell in zip(rows, picks, cells):
        o, r = out[i], reqs[i]
        o.update({"card": r["hand"][pick], "slot_index": pick, "x": int(cell) % W, "y": int(cell) // W})
        o["play"] = bool(o["p_play"] >= o["tau"])
        o["reason"] = "play" if o["play"] else "timing_below_threshold"
    return out

  def check_equal(self, reqs: List[dict], tol=1e-4) -> float:
    """Max |difference| between decide_batch and EventPolicyLive.decide on the same requests (asserts same picks)."""
    got = self.decide_batch(reqs)
    worst = 0.0
    for r, g in zip(reqs, got):
      self.pol.events = list(r["hist"].events); self.pol.tau = float(r["tau"])
      ref = self.pol.decide(r["t"], r["hand"], r["next"], elixir=r["elixir"], legal=r.get("legal"))
      worst = max(worst, abs(ref["p_play"] - g["p_play"]), max(abs(ref["card_probs"][c] - g["card_probs"][c]) for c in r["hand"]))
      assert (ref["card"], ref["x"], ref["y"], ref["play"]) == (g["card"], g["x"], g["y"], g["play"]), (ref, g)
    self.pol.events = []
    assert worst < tol, worst
    return worst
