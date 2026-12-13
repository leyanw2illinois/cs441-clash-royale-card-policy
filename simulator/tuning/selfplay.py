"""Self-play fine-tuning of the event policy in crforge (PPO with a KL anchor to the frozen model, deck changes).

What it does, per iteration:
  1. plays ``--games`` battles at level 11.  Seat 0 is always the learner; seat 1 is drawn per game from a league:
     the learner itself (both seats give training data), the frozen model (pre_v3 + t_pre_bin_kin_init, live decode,
     tau 0.1256) or an earlier snapshot of the learner.  Every game draws NEW decks for both seats: seat 0 plays Hog 2.6
     with probability ``--p-hog`` and otherwise a deck from the TUNE pool, seat 1 a tune-pool deck (evolution / hero
     flags as validated) or Hog 2.6 with probability ``--p-hog1``.  The held-out split is never used.
     Seat 0 alternates between no live constraints and phone-like constraints (latency, lock ~U(2, 4) s, noisy
     opponent information), so the model also learns to play under the lock.
  2. the learner acts stochastically: play ~ Bernoulli(P(play)), card ~ softmax over affordable hand cards, cell ~ the
     placement heat-map over crforge's legal cells (own half, spells / miner / drill anywhere).
  3. return of a game = +1 win / -1 loss / 0 draw + 0.5 * (enemy tower HP share destroyed - own share destroyed);
     advantage = return - V(state) where V is a small critic on privileged state (tower HP, time, elixir).
  4. PPO (clip 0.2) on both networks + beta * KL(learner || frozen) per decision, so the model stays close to how top
     players play and only moves where the simulator rewards it.
Every ``--eval-every`` iterations: learner with the DEPLOYED decode (threshold tau, argmax card, 3x3 window cell)
against (E1) the frozen model on fixed tune-pool decks, our Hog 2.6, no constraints, and (E2) trainer v3 under the
phone constraints (lock 4.0, phone levels).  Iteration 0 is the baseline (learner == frozen).

Checkpoints are written in the frozen models' own formats (``card_iterN.pt`` / ``timing_iterN.pt``; live_policy
loads them) plus ``state.pt`` for --resume.  Progress: <run>/progress.jsonl, eval: <run>/eval.jsonl.

  python selfplay.py --run sp1 --iters 400                    # on the server, from sim/tuning, envs/evt python
  python selfplay.py --run sp1 --resume --iters 800           # continue after a restart / with a longer budget
  python selfplay.py --run t --smoke                          # tiny check (2 iterations of 8 games, eval of 8)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "vendor" / "event_policy"))

from data import cost_of, tensorize                       # noqa: E402
from live_policy import EventPolicyLive                   # noqa: E402
from model import H, W                                    # noqa: E402

FROZEN_TAU = 0.1256
ARR_KEYS = ("h_card", "h_who", "h_var", "h_age", "h_x", "h_y", "h_rank", "h_agef", "hand", "hand_var", "next", "ctx")
N_FEAT = 20


# ------------------------------------------------------------------------------------------------ networks
class Nets:
  """One (card model, timing model) pair."""

  def __init__(self, card, timing):
    self.card, self.timing = card, timing

  def eval(self):
    self.card.eval(); self.timing.eval()
    return self

  def params(self):
    return list(self.card.parameters()) + list(self.timing.parameters())

  def clone(self):
    return Nets(copy.deepcopy(self.card), copy.deepcopy(self.timing)).eval()

  def state(self):
    return {"card": {k: v.detach().cpu() for k, v in self.card.state_dict().items()},
            "timing": {k: v.detach().cpu() for k, v in self.timing.state_dict().items()}}

  def load(self, st):
    self.card.load_state_dict(st["card"]); self.timing.load_state_dict(st["timing"])
    return self

  def heads(self, b, card_idx=None):
    """timing logit (B,), card logits (B, 4), placement log-probs: (B, 4, H*W) if card_idx is None else (B, H*W)."""
    t_logit = self.timing(b)[0][:, 0]
    if card_idx is None:
      cl, lp = self.card.all_placements(b)
    else:
      cl, lp = self.card(b, card_idx)
    return t_logit.float(), cl.float(), lp.float()


class Critic(nn.Module):
  def __init__(self, n=N_FEAT, d=256):
    super().__init__()
    self.f = nn.Sequential(nn.Linear(n, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

  def forward(self, x):
    return self.f(x).squeeze(-1)


def critic_feat(r, e_opp, deck=(0.0,) * 6):
  """Privileged critic input from the harness request (tower HP of this seat's frame, time, elixir)."""
  oL, oR, oK, eL, eR, eK, pm, km, epm, ekm = r["towers"]
  t = r["t"]
  f = [t / 300.0, float(t >= 120), float(t >= 240), oL / max(pm, 1), oR / max(pm, 1), oK / max(km, 1),
       eL / max(epm, 1), eR / max(epm, 1), eK / max(ekm, 1), float(r["elixir"]) / 10.0, float(e_opp) / 10.0,
       float(oL <= 0) + float(oR <= 0), float(eL <= 0) + float(eR <= 0), 1.0, *deck]
  return f


# ------------------------------------------------------------------------------------------------ masked dists
def masked_logsoftmax(logits, mask):
  return torch.log_softmax(logits.masked_fill(~mask, -1e9), -1)


def bern_kl(lp, lq):
  """KL(Bern(p) || Bern(q)) from logits."""
  p = torch.sigmoid(lp)
  return p * (F.logsigmoid(lp) - F.logsigmoid(lq)) + (1 - p) * (F.logsigmoid(-lp) - F.logsigmoid(-lq))


def cat_kl(lp, lq, mask):
  """KL over masked log-prob vectors (already normalised on ``mask``)."""
  p = lp.exp()
  return torch.where(mask, p * (lp - lq), torch.zeros_like(p)).sum(-1)


# ------------------------------------------------------------------------------------------------ league policy
class League:
  """harness ``policy`` object: routes each request (game g, seat) to the learner, the frozen model or a snapshot,
  samples the learner's actions and records them."""

  def __init__(self, learner, frozen, snapshots, builder, dev, rng, mode="train", tau_live=0.08):
    self.learner, self.frozen, self.snapshots = learner, frozen, snapshots
    self.builder = builder                       # EventPolicyLive: its sample() builds the state, its vocab tensorizes
    self.dev, self.rng = dev, rng
    self.mode = mode                             # train: learner samples; eval_live: learner uses the deployed decode;
    self.tau_live = tau_live                     # eval_sample: learner samples, nothing recorded
    self.opp_of = {}                             # g -> "self" | "frozen" | snapshot index
    self.deck_feat = {}                          # g -> [seat 0 deck features, seat 1 deck features] (critic only)
    self.live0 = 0.0                             # seat 0 plays under the phone constraints this run (critic only)
    self.buf = []                                # recorded learner decisions (training data)
    self.rows = 0                                # decisions answered (harness meta reads this)
    self.forward_calls = 0
    self.dev_t = torch.device(dev)

  def who(self, r):
    if r["seat"] == 0:
      return "learner"
    o = self.opp_of.get(r["g"], "frozen")
    return "learner" if o == "self" else o

  def nets_of(self, key):
    if key == "learner":
      return self.learner
    if key == "frozen":
      return self.frozen
    return self.snapshots[int(key)]

  @torch.no_grad()
  def decide_batch(self, reqs):
    if not reqs:
      return []
    groups = {}
    for i, r in enumerate(reqs):
      groups.setdefault(self.who(r), []).append(i)
    out = [None] * len(reqs)
    for key, idx in groups.items():
      sub = [reqs[i] for i in idx]
      if key == "learner":
        how = {"train": "sample_rec", "eval_live": "live", "eval_sample": "sample"}[self.mode]
        tau = self.tau_live
      elif key == "frozen":
        how, tau = "live", FROZEN_TAU
      else:
        how, tau = "sample", None
      for i, d in zip(idx, self._decide(self.nets_of(key), sub, how, tau)):
        out[i] = d
    return out

  def _build(self, reqs):
    samples = []
    for r in reqs:
      self.builder.events = r["hist"].events
      samples.append(self.builder.sample(r["t"], r["hand"], r["next"], r["elixir"]))
    self.builder.events = []
    A = tensorize(samples, self.builder.vocab)
    A["h_var"][:] = 0; A["hand_var"][:] = 0
    return samples, A

  def _todev(self, A):
    n = len(A["hand"])
    b = {k: torch.as_tensor(A[k]).to(self.dev_t) for k in ARR_KEYS}
    b["nlab"] = torch.zeros(n, dtype=torch.long, device=self.dev_t); b["tbin"] = b["nlab"]
    b["label"] = b["nlab"]
    return b

  def _decide(self, nets, reqs, how, tau):
    samples, A = self._build(reqs)
    b = self._todev(A)
    t_logit, cl, lp = nets.heads(b)
    self.forward_calls += 1
    n = len(reqs)
    self.rows += n
    p_play = torch.sigmoid(t_logit).cpu().numpy()
    aff = np.array([[float(r["elixir"]) >= cost_of(c) for c in r["hand"]] for r in reqs])
    out = []
    for i, r in enumerate(reqs):
      out.append({"t": float(r["t"]), "p_play": float(p_play[i]), "tau": tau if tau is not None else 0.0,
                  "play": False, "card": None, "slot_index": None, "x": None, "y": None, "reason": "wait"})
    ok = aff.any(1)
    if how == "live":                            # = policy_batch.BatchPolicy decode (deployed behaviour)
      pc = cl.softmax(-1).cpu().numpy()
      for i, r in enumerate(reqs):
        if not ok[i] or p_play[i] < tau:
          continue
        order = np.argsort(-pc[i]); k = int(next(j for j in order if aff[i, j]))
        m = torch.as_tensor(np.ascontiguousarray(r["legal"](r["hand"][k]), bool), device=self.dev_t)
        if not m.any():
          continue
        p = lp[i, k].exp().view(1, 1, H, W)
        sc_ = (F.avg_pool2d(p, 3, 1, 1, count_include_pad=True) + 1e-6 * p).view(H, W)
        cell = int(torch.where(m, sc_, torch.full_like(sc_, -1.0)).view(-1).argmax())
        out[i].update(play=True, card=r["hand"][k], slot_index=k, x=cell % W, y=cell // W, reason="play")
      return out
    # stochastic: play ~ Bernoulli, card ~ affordable softmax, cell ~ legal heat-map
    affm = torch.as_tensor(aff, device=self.dev_t)
    u = torch.as_tensor(self.rng.random(n), device=self.dev_t)
    play = (u < torch.sigmoid(t_logit)) & torch.as_tensor(ok, device=self.dev_t)
    card_lp = masked_logsoftmax(cl, affm)
    k = torch.multinomial(card_lp.exp().clamp_min(0) * affm + 1e-12 * (~affm), 1).squeeze(1)
    k = torch.where(torch.as_tensor(ok, device=self.dev_t), k, torch.zeros_like(k))
    sel_lp = lp[torch.arange(n, device=self.dev_t), k]                       # (n, H*W)
    legal = np.zeros((n, H * W), bool)
    for i, r in enumerate(reqs):
      if ok[i]:
        legal[i] = np.asarray(r["legal"](r["hand"][int(k[i])]), bool).reshape(-1)
    legm = torch.as_tensor(legal, device=self.dev_t)
    has_cell = legm.any(1)
    play = play & has_cell
    cell_lp = masked_logsoftmax(sel_lp, legm | ~has_cell.unsqueeze(1))
    cell = torch.multinomial(cell_lp.exp(), 1).squeeze(1)
    ar = torch.arange(n, device=self.dev_t)
    logp = torch.where(play, F.logsigmoid(t_logit) + card_lp[ar, k] + cell_lp[ar, cell], F.logsigmoid(-t_logit))
    play_n, k_n, cell_n, logp_n = play.cpu().numpy(), k.cpu().numpy(), cell.cpu().numpy(), logp.cpu().numpy()
    for i, r in enumerate(reqs):
      if play_n[i]:
        c = int(cell_n[i])
        out[i].update(play=True, card=r["hand"][int(k_n[i])], slot_index=int(k_n[i]), x=c % W, y=c // W,
                      reason="play")
    if how == "sample_rec":
      keep = np.flatnonzero(ok & has_cell.cpu().numpy())    # decisions with a real choice
      if len(keep):
        self.buf.append({
          **{key: A[key][keep] for key in ARR_KEYS},
          "aff": aff[keep], "legal": np.packbits(legal[keep], axis=1), "play": play_n[keep], "k": k_n[keep],
          "cell": cell_n[keep], "logp": logp_n[keep],
          "feat": np.array([critic_feat(reqs[i], samples[i]["e_opp"], self._deck(reqs[i])) for i in keep], np.float32),
          "g": np.array([reqs[i]["g"] for i in keep]), "seat": np.array([reqs[i]["seat"] for i in keep])})
    return out

  def _deck(self, r):
    f = self.deck_feat.get(r["g"])
    c = (self.live0, 0.0) if r["seat"] == 0 else (0.0, self.live0)
    if f is None:
      return (0.0, 0.0, 0.0, 0.0) + c
    own, opp = f[r["seat"]], f[1 - r["seat"]]
    return (own[0], opp[0], own[1], opp[1]) + c

  def take_rows(self):
    rows, self.buf = self.buf, []
    if not rows:
      return None
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


# ------------------------------------------------------------------------------------------------ returns
def game_return(rec, w_hp=0.5):
  """Seat 0's return; seat 1's is the negative."""
  T = rec["towers_end"]
  pm, km = rec["princess_max"], rec["king_max"]
  epm, ekm = rec["enemy_princess_max"], rec["enemy_king_max"]
  own = (pm - max(T["own_left_hp"], 0) + pm - max(T["own_right_hp"], 0) + km - max(T["own_king_hp"], 0)) / (2 * pm + km)
  en = (epm - max(T["enemy_left_hp"], 0) + epm - max(T["enemy_right_hp"], 0) + ekm - max(T["enemy_king_hp"], 0)) / (2 * epm + ekm)
  win = {0: 1.0, 1: -1.0}.get(rec["winner"], 0.0)
  return win + w_hp * (en - own)


# ------------------------------------------------------------------------------------------------ decks
def load_pool(split="tune"):
  V = json.load(open(HERE / "decks" / "deck_validation.json"))["decks"]
  ok = [e for e in V if e["status"] == "usable" and not e["not_in_vocab"] and e["split"] == split]
  w = np.array([e["count"] for e in ok], float)
  return ok, w / w.sum()


def draw_decks(n, rng, pool, w, p_hog0, p_hog1, hog):
  d0, s0, d1, s1, tags = [], [], [], [], []
  for _ in range(n):
    if rng.random() < p_hog0:
      d0.append(list(hog)); s0.append([0] * 8); t0 = "hog26"
    else:
      e = pool[rng.choice(len(pool), p=w)]; d0.append(list(e["cf"])); s0.append(list(e["flags"])); t0 = e["i"]
    if rng.random() < p_hog1:
      d1.append(list(hog)); s1.append([0] * 8); t1 = "hog26"
    else:
      e = pool[rng.choice(len(pool), p=w)]; d1.append(list(e["cf"])); s1.append(list(e["flags"])); t1 = e["i"]
    tags.append({"deck0": t0, "deck1": t1})
  return d0, s0, d1, s1, tags


# ------------------------------------------------------------------------------------------------ PPO update
def to_dev(R, idx, dev):
  b = {k: torch.as_tensor(R[k][idx]).to(dev) for k in ARR_KEYS}
  n = len(idx)
  b["nlab"] = torch.zeros(n, dtype=torch.long, device=dev); b["tbin"] = b["nlab"]; b["label"] = b["nlab"]
  return b


def ppo_update(learner, frozen, critic, opt, copt, R, ret, a, dev):
  n = len(ret)
  feat = torch.as_tensor(R["feat"], device=dev)
  retv = torch.as_tensor(ret, dtype=torch.float32, device=dev)
  with torch.no_grad():
    v = torch.cat([critic(feat[s:s + 8192]) for s in range(0, n, 8192)])
  adv = (retv - v)
  adv = (adv - adv.mean()) / (adv.std() + 1e-6)
  legal_all = np.unpackbits(R["legal"], axis=1, count=H * W).astype(bool)
  stats = {k: [] for k in ("pg", "kl", "kl_t", "kl_c", "kl_p", "ent_t", "clipfrac", "ratio_dev", "vloss")}
  for ep in range(a.epochs):
    perm = np.random.permutation(n)
    for s in range(0, n, a.mb):
      idx = perm[s:s + a.mb]
      b = to_dev(R, idx, dev)
      k = torch.as_tensor(R["k"][idx], device=dev)
      cell = torch.as_tensor(R["cell"][idx], device=dev)
      play = torch.as_tensor(R["play"][idx], device=dev)
      affm = torch.as_tensor(R["aff"][idx], device=dev)
      legm = torch.as_tensor(legal_all[idx], device=dev)
      lp_old = torch.as_tensor(R["logp"][idx], device=dev)
      A_ = adv[idx]
      ar = torch.arange(len(idx), device=dev)
      tl, cl, pl = learner.heads(b, k)
      with torch.no_grad():
        tl0, cl0, pl0 = frozen.heads(b, k)
      clp, clp0 = masked_logsoftmax(cl, affm), masked_logsoftmax(cl0, affm)
      plp, plp0 = masked_logsoftmax(pl, legm), masked_logsoftmax(pl0, legm)
      logp = torch.where(play, F.logsigmoid(tl) + clp[ar, k] + plp[ar, cell], F.logsigmoid(-tl))
      ratio = (logp - lp_old).exp()
      pg = -torch.min(ratio * A_, ratio.clamp(1 - a.clip, 1 + a.clip) * A_).mean()
      p_t = torch.sigmoid(tl)
      kl_t = bern_kl(tl, tl0)
      kl_c = cat_kl(clp, clp0, affm)
      kl_p = cat_kl(plp, plp0, legm)
      kl = (kl_t + p_t.detach() * (kl_c + play.float() * kl_p)).mean()  # card / cell KL weighted by how often it acts
      ent_t = -(p_t * F.logsigmoid(tl) + (1 - p_t) * F.logsigmoid(-tl)).mean()
      loss = pg + a.beta * kl - a.ent * ent_t
      opt.zero_grad(set_to_none=True)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(learner.params(), a.grad_clip)
      opt.step()
      stats["pg"].append(pg.item()); stats["kl"].append(kl.item()); stats["kl_t"].append(kl_t.mean().item())
      stats["kl_c"].append(kl_c.mean().item()); stats["kl_p"].append((kl_p * play.float()).sum().item() / max(1, play.sum().item()))
      stats["ent_t"].append(ent_t.item())
      stats["clipfrac"].append(((ratio - 1).abs() > a.clip).float().mean().item())
      stats["ratio_dev"].append((ratio - 1).abs().mean().item())
      if a.kl_stop and np.mean(stats["kl"][-4:]) > a.kl_stop:
        break
  for ep in range(a.critic_epochs):
    perm = np.random.permutation(n)
    for s in range(0, n, 8192):
      idx = torch.as_tensor(perm[s:s + 8192], device=dev)
      vl = F.mse_loss(critic(feat[idx]), retv[idx])
      copt.zero_grad(set_to_none=True); vl.backward(); copt.step()
      stats["vloss"].append(vl.item())
  out = {k: float(np.mean(v)) if v else None for k, v in stats.items()}
  out["v_explained"] = float(1 - ((retv - v) ** 2).mean() / (retv.var() + 1e-9))
  return out


# ------------------------------------------------------------------------------------------------ checkpoints
def save_ckpts(run, it, learner, card_src, timing_src):
  ck = torch.load(card_src, map_location="cpu"); ck["state"] = learner.state()["card"]; ck["selfplay_iter"] = it
  torch.save(ck, run / f"card_iter{it}.pt")
  tk = torch.load(timing_src, map_location="cpu"); tk["state"] = learner.state()["timing"]; tk["selfplay_iter"] = it
  torch.save(tk, run / f"timing_iter{it}.pt")


# ------------------------------------------------------------------------------------------------ main
def main():
  p = argparse.ArgumentParser()
  p.add_argument("--run", required=True)
  p.add_argument("--iters", type=int, default=400)
  p.add_argument("--games", type=int, default=128, help="games per iteration")
  p.add_argument("--envs", type=int, default=128)
  p.add_argument("--threads", type=int, default=10)
  p.add_argument("--device", default="cuda")
  p.add_argument("--seed", type=int, default=1)
  p.add_argument("--p-hog", type=float, default=0.5, help="seat 0 plays Hog 2.6 with this probability, else a pool deck")
  p.add_argument("--p-hog1", type=float, default=0.15, help="seat 1 plays Hog 2.6 (mirror) with this probability")
  p.add_argument("--p-self", type=float, default=0.5)
  p.add_argument("--p-frozen", type=float, default=0.25, help="rest: snapshots (frozen while none exist)")
  p.add_argument("--live-every", type=int, default=2, help="every k-th iteration seat 0 plays under phone constraints")
  p.add_argument("--lock-range", type=float, nargs=2, default=(2.0, 4.0))
  p.add_argument("--lr", type=float, default=1e-5)
  p.add_argument("--clr", type=float, default=1e-3)
  p.add_argument("--beta", type=float, default=0.05, help="KL(learner || frozen) weight")
  p.add_argument("--ent", type=float, default=0.0)
  p.add_argument("--clip", type=float, default=0.2)
  p.add_argument("--epochs", type=int, default=2)
  p.add_argument("--critic-epochs", type=int, default=4)
  p.add_argument("--mb", type=int, default=2048)
  p.add_argument("--grad-clip", type=float, default=1.0)
  p.add_argument("--kl-stop", type=float, default=0.0, help="stop an update early when the mean KL exceeds this (0: off)")
  p.add_argument("--w-hp", type=float, default=0.5)
  p.add_argument("--snap-every", type=int, default=10)
  p.add_argument("--snap-keep", type=int, default=8)
  p.add_argument("--ckpt-every", type=int, default=10)
  p.add_argument("--eval-every", type=int, default=20)
  p.add_argument("--eval-games", type=int, default=256)
  p.add_argument("--tau-live", type=float, default=0.08)
  p.add_argument("--resume", action="store_true")
  p.add_argument("--smoke", action="store_true")
  a = p.parse_args()
  if a.smoke:
    a.iters, a.games, a.envs, a.eval_every, a.eval_games, a.snap_every, a.ckpt_every = 2, 8, 8, 2, 8, 1, 1
    a.mb = 256

  import harness
  import simcore as sc
  dev = a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu"
  run = HERE / "out" / "selfplay" / a.run
  run.mkdir(parents=True, exist_ok=True)
  card_src, timing_src = harness.WEIGHTS / "pre_v3.pt", harness.WEIGHTS / "t_pre_bin_kin_init.pt"
  builder = EventPolicyLive(str(card_src), str(timing_src), device=dev)
  frozen = Nets(builder.card_model, builder.timing_model).eval()
  for q in frozen.params():
    q.requires_grad_(False)
  learner = frozen.clone()
  for q in learner.params():
    q.requires_grad_(True)
  critic = Critic().to(dev)
  opt = torch.optim.Adam(learner.params(), lr=a.lr, eps=1e-6)
  copt = torch.optim.Adam(critic.parameters(), lr=a.clr)
  snapshots, it0 = [], 0
  rng = np.random.default_rng([a.seed, 11])
  if a.resume and (run / "state.pt").exists():
    st = torch.load(run / "state.pt", map_location="cpu", weights_only=False)
    learner.load(st["learner"]); critic.load_state_dict(st["critic"])
    opt.load_state_dict(st["opt"]); copt.load_state_dict(st["copt"])
    snapshots = [frozen.clone().load(s) for s in st["snapshots"]]
    it0 = st["iter"] + 1
    rng = np.random.default_rng([a.seed, 11, it0])
    print(f"resumed at iteration {it0} with {len(snapshots)} snapshots", flush=True)
  json.dump(vars(a), open(run / f"args_{it0}.json", "w"), indent=1)
  pool, w = load_pool("tune")
  print(f"tune pool: {len(pool)} decks; device {dev}", flush=True)
  free = sc.LiveParams.unconstrained()
  opp_cfg = {"tau": FROZEN_TAU, "shield": False, "live": free, "legal": "mask", "strict": False}
  tmp = run / "tmp"

  def run_eval(it):
    learner.eval()
    res = {"iter": it, "t": time.time()}
    erng = np.random.default_rng([a.seed, 99])          # same decks / seeds every eval
    ne = a.eval_games
    _, _, d1, s1, _ = draw_decks(ne, erng, pool, w, 1.0, 0.0, sc.HOG26_CF)
    L = League(learner, frozen, snapshots, builder, dev, np.random.default_rng([a.seed, 98]), mode="eval_live",
               tau_live=a.tau_live)
    L.opp_of = {g: "frozen" for g in range(ne)}
    arm = {"name": "e1", "tau": a.tau_live, "shield": False, "live": free, "legal": "mask", "strict": False}
    harness.run(arm, ne, 900000, tmp / "e1", n_envs=min(a.envs, ne), threads=a.threads, policy=L, opp="model",
                opp_cfg=opp_cfg, levels="11", decks1=d1, slots1=s1)
    res["e1"] = summarize(tmp / "e1" / "games.jsonl")
    for mode in ("eval_live", "eval_sample"):
      L = League(learner, frozen, snapshots, builder, dev, np.random.default_rng([a.seed, 97]), mode=mode,
                 tau_live=a.tau_live)
      arm = {"name": "e2", "tau": a.tau_live, "shield": False, "live": sc.LiveParams(), "legal": "live",
             "trainer": "v3", "strict": False}
      harness.run(arm, ne, 910000, tmp / "e2", n_envs=min(a.envs, ne), threads=a.threads, policy=L, opp="trainer",
                  levels="phone")
      res["e2_" + ("live" if mode == "eval_live" else "sample")] = summarize(tmp / "e2" / "games.jsonl")
    res["wall"] = round(time.time() - res["t"], 1)
    with open(run / "eval.jsonl", "a") as f:
      f.write(json.dumps(res) + "\n")
    print("EVAL", json.dumps(res), flush=True)

  if it0 == 0 and not (run / "eval.jsonl").exists():
    run_eval(0)
  for it in range(it0, a.iters):
    t0 = time.time()
    live = a.live_every > 0 and it % a.live_every == a.live_every - 1
    lp = replace(sc.LiveParams(), lock_mean=float(rng.uniform(*a.lock_range))) if live else free
    arm = {"name": f"it{it}", "tau": a.tau_live, "shield": False, "live": lp, "legal": "mask", "strict": False}
    d0, s0, d1, s1, tags = draw_decks(a.games, rng, pool, w, a.p_hog, a.p_hog1, sc.HOG26_CF)
    L = League(learner, frozen, snapshots, builder, dev, np.random.default_rng([a.seed, 7, it]), mode="train",
               tau_live=a.tau_live)
    L.live0 = float(live)
    for g in range(a.games):
      u = rng.random()
      if u < a.p_self:
        L.opp_of[g] = "self"
      elif u < a.p_self + a.p_frozen or not snapshots:
        L.opp_of[g] = "frozen"
      else:
        L.opp_of[g] = int(rng.integers(len(snapshots)))
      tags[g]["opp"] = L.opp_of[g]
      L.deck_feat[g] = [[sum(1 for f in s0[g] if f) / 2.0, float(tags[g]["deck0"] == "hog26")],
                        [sum(1 for f in s1[g] if f) / 2.0, float(tags[g]["deck1"] == "hog26")]]
    learner.eval()
    harness.run(arm, a.games, a.seed * 10_000_000 + it * 1000, tmp / "train", n_envs=min(a.envs, a.games),
                threads=a.threads, policy=L, opp="model", opp_cfg=opp_cfg, levels="11", deck0=d0, slots0=s0,
                decks1=d1, slots1=s1, game_tags=tags, progress_every=1e9)
    t_play = time.time() - t0
    recs = {r["g"]: r for r in map(json.loads, open(tmp / "train" / "games.jsonl"))}
    R = L.take_rows()
    if R is None:
      print(f"iteration {it}: no decisions recorded", flush=True)
      continue
    g0 = {g: game_return(r, a.w_hp) for g, r in recs.items()}
    ret = np.array([g0[g] if s == 0 else -g0[g] for g, s in zip(R["g"], R["seat"])], np.float32)
    stats = ppo_update(learner, frozen, critic, opt, copt, R, ret, a, dev)
    # bookkeeping
    by = {}
    for g, r in recs.items():
      o = tags[g]["opp"]
      key = "self" if o == "self" else "frozen" if o == "frozen" else "snap"
      d = by.setdefault(key, {"n": 0, "win": 0, "loss": 0, "crown_diff": 0.0, "ret": 0.0})
      d["n"] += 1; d["win"] += r["winner"] == 0; d["loss"] += r["winner"] == 1
      d["crown_diff"] += r["crowns_for"] - r["crowns_against"]; d["ret"] += g0[g]
    for d in by.values():
      for k in ("crown_diff", "ret"):
        d[k] = round(d[k] / max(d["n"], 1), 3)
    hog = [g for g in recs if tags[g]["deck0"] == "hog26" and tags[g]["opp"] == "frozen"]
    plays = np.mean([len(r["plays"]) for r in recs.values()])
    prog = {"iter": it, "live": live, "lock": round(lp.lock_mean, 2), "games": len(recs), "rows": int(len(ret)),
            "play_rate": round(float(R["play"].mean()), 4), "plays_per_game_seat0": round(float(plays), 1),
            "t_end": round(float(np.mean([r["t_end"] for r in recs.values()])), 1),
            "faults": int(sum(r["fault"] for r in recs.values())), "by_opp": by,
            "hog_vs_frozen": {"n": len(hog), "win": int(sum(recs[g]["winner"] == 0 for g in hog))},
            **{k: (round(v, 5) if v is not None else None) for k, v in stats.items()},
            "t_play": round(t_play, 1), "t_total": round(time.time() - t0, 1), "snapshots": len(snapshots)}
    with open(run / "progress.jsonl", "a") as f:
      f.write(json.dumps(prog) + "\n")
    print(json.dumps(prog), flush=True)
    if (it + 1) % a.snap_every == 0:
      snapshots.append(learner.clone())
      for q in snapshots[-1].params():
        q.requires_grad_(False)
      snapshots[:] = snapshots[-a.snap_keep:]
    if (it + 1) % a.ckpt_every == 0 or it + 1 == a.iters:
      save_ckpts(run, it + 1, learner, card_src, timing_src)
      torch.save({"learner": learner.state(), "critic": critic.state_dict(), "opt": opt.state_dict(),
                  "copt": copt.state_dict(), "snapshots": [s.state() for s in snapshots], "iter": it},
                 run / "state.pt.tmp")
      (run / "state.pt.tmp").replace(run / "state.pt")
    if (it + 1) % a.eval_every == 0:
      run_eval(it + 1)


def summarize(path):
  G = [json.loads(l) for l in open(path)]
  n = len(G)
  return {"n": n, "win": round(sum(g["winner"] == 0 for g in G) / max(n, 1), 4),
          "loss": round(sum(g["winner"] == 1 for g in G) / max(n, 1), 4),
          "crown_diff": round(sum(g["crowns_for"] - g["crowns_against"] for g in G) / max(n, 1), 3),
          "ret": round(sum(game_return(g) for g in G) / max(n, 1), 3),
          "plays": round(sum(len(g["plays"]) for g in G) / max(n, 1), 1),
          "first_own_tower": round(float(np.mean([g["first_own_tower_t"] or g["t_end"] for g in G])), 1),
          "faults": sum(g["fault"] for g in G)}


if __name__ == "__main__":
  main()
