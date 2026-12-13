"""Self-imitation data generation (agent E, 2026-12-06).  run_cfg.py with seat 0 played by an EXPLORING policy:

  python si_gen.py [--card pre_v3] [--temp 1.0] [--tau_lo 0.04 --tau_hi 0.12] <run_cfg.py arguments>

Seat 0: same model input and timing head as BatchPolicy, but tau is drawn per game U(tau_lo, tau_hi) (from the game
seed), and when the timing head says play the card is SAMPLED from softmax(card logits / temp) over affordable cards and
the cell from softmax(placement log-probs / temp) over legal cells (instead of best card + 3x3-window argmax).
Other seats (pool opponents): the default greedy pre_v3 policy.  Nothing else changes; no existing file is modified.
Writes into the run directory: si_decisions.npz (exact model input rows of every own play + label/x/y, seed, t,
p_play, tau, logp of the sampled card and cell) and si_tau.json (seed -> tau).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import harness            # noqa: E402
import run_cfg            # noqa: E402
import policy_batch as PB  # noqa: E402
from ck_run_cfg import SeatSplitPolicy, resolve, TIMING   # noqa: E402

SAVE_KEYS = ("h_card", "h_who", "h_var", "h_age", "h_agef", "h_x", "h_y", "h_rank", "hand", "hand_var", "next", "ctx", "hog")


def tau_of(seed, lo, hi):
  return float(np.random.default_rng([int(seed), 7171]).uniform(lo, hi))


class SamplingPolicy(PB.BatchPolicy):
  def __init__(self, card_ckpt, timing_ckpt, device, seed0, temp=1.0, tau_lo=0.04, tau_hi=0.12):
    super().__init__(card_ckpt, timing_ckpt, device=device)
    self.seed0, self.temp, self.tau_lo, self.tau_hi = int(seed0), float(temp), float(tau_lo), float(tau_hi)
    self.rngs, self.taus = {}, {}
    self.log = {k: [] for k in SAVE_KEYS}
    self.meta = []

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
    b = {k: torch.as_tensor(v).to(self.dev) for k, v in A.items()}
    n = len(reqs)
    b["nlab"] = torch.zeros(n, dtype=torch.long, device=self.dev)
    b["tbin"] = b["nlab"]
    tm = self.pol.timing_model
    p_play = tm.probs(tm(b)[0])[:, 0].float().cpu().numpy()
    logits, lp = self.pol.card_model.all_placements(b)
    lc = (logits.float() / self.temp).log_softmax(-1).cpu().numpy()
    self.forward_calls += 1
    self.rows += n
    out = []
    HW = PB.H * PB.W
    for i, r in enumerate(reqs):
      seed = self.seed0 + int(r["g"])
      if seed not in self.taus:
        self.taus[seed] = tau_of(seed, self.tau_lo, self.tau_hi)
        self.rngs[seed] = np.random.default_rng([seed, 9191])
      tau, rng = self.taus[seed], self.rngs[seed]
      o = {"t": float(r["t"]), "p_play": float(p_play[i]), "tau": tau, "play": False, "card": None,
           "slot_index": None, "x": None, "y": None, "reason": "timing_below_threshold"}
      out.append(o)
      if p_play[i] < tau:
        continue
      hand, el = r["hand"], r["elixir"]
      ok = np.array([el is None or float(el) >= PB.cost_of(c) for c in hand])
      if not ok.any():
        o["reason"] = "no_affordable_card"
        continue
      pc = np.where(ok, np.exp(lc[i]), 0.0)
      pc = pc / pc.sum()
      pick = int(rng.choice(4, p=pc))
      legal = r.get("legal")
      m = np.ones((PB.H, PB.W), bool) if legal is None else np.asarray(legal(hand[pick]), bool)
      if not m.any():
        o["reason"] = "no_legal_cell"
        continue
      mk = torch.as_tensor(m.reshape(-1), device=self.dev)
      lq = (lp[i, pick].float() / self.temp).masked_fill(~mk, -1e30).log_softmax(-1)
      pq = lq.exp().double().cpu().numpy()
      pq = pq / pq.sum()
      cell = int(rng.choice(HW, p=pq))
      o.update({"card": hand[pick], "slot_index": pick, "x": cell % PB.W, "y": cell // PB.W, "play": True,
                "reason": "play"})
      for k in SAVE_KEYS:
        self.log[k].append(np.asarray(A[k][i]))
      self.meta.append((seed, float(r["t"]), pick, cell % PB.W, cell // PB.W, float(p_play[i]), tau,
                        float(np.log(pc[pick])), float(lq[cell])))
    return out


def main():
  argv = sys.argv[1:]
  p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
  p.add_argument("--card", default="pre_v3"); p.add_argument("--temp", type=float, default=1.0)
  p.add_argument("--tau_lo", type=float, default=0.04); p.add_argument("--tau_hi", type=float, default=0.12)
  p.add_argument("--name"); p.add_argument("--opp"); p.add_argument("--seed0", type=int, default=30000)
  p.add_argument("--outdir", default=str(HERE / "out" / "p3"))
  k, rest = p.parse_known_args(argv)
  path = resolve(k.card)
  holder = {}

  def load_si(device):
    sp = SamplingPolicy(path, TIMING, device, k.seed0, k.temp, k.tau_lo, k.tau_hi)
    holder["sp"] = sp
    return SeatSplitPolicy(sp, device)

  harness.load_arm_policy = load_si
  sys.argv = [str(HERE / "run_cfg.py"), "--name", k.name, "--opp", k.opp, "--seed0", str(k.seed0),
              "--outdir", k.outdir] + rest
  run_cfg.main()
  sp = holder.get("sp")
  out = Path(k.outdir) / (k.name + "__" + k.opp)
  if sp is None:
    return
  M = np.array(sp.meta, dtype=np.float64).reshape(-1, 9)
  D = {kk: (np.stack(v) if v else np.zeros((0,))) for kk, v in sp.log.items()}
  D = {kk: (v.astype(np.int16) if v.dtype == np.int64 else (v.astype(np.float16) if kk == "h_agef" else v)) for kk, v in D.items()}
  D.update({"seed": M[:, 0].astype(np.int64), "t": M[:, 1].astype(np.float32), "label": M[:, 2].astype(np.int64),
            "x": M[:, 3].astype(np.int64), "y": M[:, 4].astype(np.int64), "p_play": M[:, 5].astype(np.float32),
            "tau": M[:, 6].astype(np.float32), "logp_card": M[:, 7].astype(np.float32),
            "logp_cell": M[:, 8].astype(np.float32)})
  np.savez(out / "si_decisions.npz", **D)
  (out / "si_tau.json").write_text(json.dumps({"card": str(path), "temp": k.temp, "tau": sp.taus}))
  mem = torch.cuda.max_memory_reserved() / 2**20 if torch.cuda.is_available() else 0
  print("si saved", len(M), "decisions;", "cuda max reserved MiB", round(mem), flush=True)


if __name__ == "__main__":
  main()
