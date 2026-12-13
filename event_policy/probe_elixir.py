"""Does the frozen event policy (pre_v3 card/placement + t_pre_bin_kin_init timing) use elixir like players do?

A. opponent short of elixir -> attack (Hog Rider)?      B. near full elixir -> play at the back?
Observational tables on our own Hog 2.6 replays (never used to train these two models) + counterfactual sweeps
in which only the elixir inputs change.  Usage: elixir_behaviour.py EVENT_POLICY_DIR OUT.json
"""
import copy
import json
import sys
from argparse import Namespace
from collections import Counter

import numpy as np
import torch

EP = sys.argv[1]
sys.path.insert(0, EP)
from data import Vocab, cost_of, load_battles, side_view, tensorize, K_HIST, SPELLS  # noqa: E402
from eval_external import load_model  # noqa: E402
from model import W  # noqa: E402
from tdata import grid_samples  # noqa: E402
from train_t import TimingNet  # noqa: E402
import train as T  # noqa: E402

DEV = torch.device("cpu")
TAU = 0.1256
torch.set_num_threads(8)


def zone(y):
  return "enemy" if y < 15 else "front" if y <= 20 else "mid" if y <= 25 else "back"


card_model, vocab = load_model(f"{EP}/frozen/pre_v3.pt", DEV)
ck = torch.load(f"{EP}/frozen/t_pre_bin_kin_init.pt", map_location="cpu")
timing = TimingNet(ck["vocab"], Namespace(**ck["args"])).to(DEV)
timing.load_state_dict(ck["state"]); timing.eval()
assert list(ck["vocab"]) == list(vocab.cards)


@torch.no_grad()
def run(D, bs=1024):
  pp, pc, cells = [], [], []
  for s in range(0, len(D), bs):
    A = tensorize(D[s:s + bs], vocab)
    A["h_var"][:] = 0; A["hand_var"][:] = 0
    b = {k: torch.as_tensor(v).to(DEV) for k, v in A.items()}
    b["nlab"] = torch.zeros(len(A["label"]), dtype=torch.long); b["tbin"] = b["nlab"]
    pp.append(timing.probs(timing(b)[0])[:, 0].numpy())
    logits, lp = card_model.all_placements(b)
    pc.append(logits.softmax(-1).numpy())
    cells.append(torch.stack([T.window_decode(lp[:, k]) for k in range(4)], 1).numpy())
  return np.concatenate(pp), np.concatenate(pc), np.concatenate(cells)


rng = np.random.default_rng(0)
D = []
for b in load_battles().values():
  for side in ("team", "opponent"):
    v = side_view(b, side)
    if v is not None and v["is_hog26"]:
      D += grid_samples(v, 0.5, 0.25, rng)
print("grid states", len(D), flush=True)
pp, pc, cells = run(D)
N = len(D)
e_own = np.array([d["e_own"] for d in D]); e_opp = np.array([d["e_opp"] for d in D])
dt_opp = np.array([d["dt_opp"] for d in D]); play = np.array([d["play"] for d in D])
hog_idx = np.array([d["hand"].index("hog-rider") if "hog-rider" in d["hand"] else -1 for d in D])
has_hog = hog_idx >= 0
p_hog = np.where(has_hog, pc[np.arange(N), np.clip(hog_idx, 0, 3)], 0.0)
human_hog = play & np.array([d["nlab"] >= 0 and d["hand"][d["nlab"]] == "hog-rider" for d in D])
top = pc.argmax(1)
top_card = np.array([d["hand"][k] for d, k in zip(D, top)])
top_y = cells[np.arange(N), top] // W
human_y = np.array([d["cell"][1] for d in D])
human_card = np.array([d["hand"][d["nlab"]] if d["nlab"] >= 0 else "?" for d in D])
out = {"n_grid": N, "play_rate": float(play.mean()), "mean_p_play": float(pp.mean())}


def boot(mask, fn, n=300):
  """battle-bootstrap 95 % interval of fn(indices)"""
  bt = np.array([d["battle"] for d in D])[mask]
  idx = np.where(mask)[0]
  ub = np.unique(bt)
  by = {u: idx[bt == u] for u in ub}
  r = np.random.default_rng(1)
  vals = []
  for _ in range(n):
    s = np.concatenate([by[u] for u in r.choice(ub, len(ub))])
    vals.append(fn(s))
  return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


# ---------------------------------------------------------------- A1: observational, by elixir lead
print("\nA1. Hog in hand, own elixir >= 4.  lead = own - opponent elixir (both simulated from the plays)")
print("lead        n     human play/0.5s   model p_play   human HOG/0.5s   model p_play*P(hog)   human hog share of plays   model P(hog) at those plays")
rows = []
for lo, hi in ((-10, -3), (-3, -1), (-1, 1), (1, 3), (3, 10.1)):
  m = has_hog & (e_own >= 4) & (e_own - e_opp >= lo) & (e_own - e_opp < hi)
  mp = m & play
  r = {"lead": [lo, hi], "n": int(m.sum()), "human_play": float(play[m].mean()), "model_p_play": float(pp[m].mean()),
       "human_hog": float(human_hog[m].mean()), "model_hog": float((pp * p_hog)[m].mean()),
       "human_hog_ci": boot(m, lambda s: human_hog[s].mean()), "model_hog_ci": boot(m, lambda s: (pp * p_hog)[s].mean()),
       "human_hog_share": float(human_hog[mp].mean()), "model_p_hog_at_plays": float(p_hog[mp].mean()), "n_plays": int(mp.sum())}
  rows.append(r)
  print(f"{lo:>4}..{hi:<5} {r['n']:6d}   {r['human_play']:.3f}            {r['model_p_play']:.3f}          {r['human_hog']:.4f} {r['human_hog_ci']}  "
        f"{r['model_hog']:.4f} {r['model_hog_ci']}   {r['human_hog_share']:.3f}   {r['model_p_hog_at_plays']:.3f}")
out["A1_lead"] = rows

# same, but only quiet moments (opponent idle >= 4 s) so that "lead" is not just "he attacked me a moment ago"
print("\nA2. same, opponent idle >= 4 s")
rows = []
for lo, hi in ((-10, -3), (-3, -1), (-1, 1), (1, 3), (3, 10.1)):
  m = has_hog & (e_own >= 4) & (dt_opp >= 4) & (e_own - e_opp >= lo) & (e_own - e_opp < hi)
  if m.sum() < 200:
    print(f"{lo:>4}..{hi:<5} n {int(m.sum())} (too few)"); continue
  r = {"lead": [lo, hi], "n": int(m.sum()), "human_play": float(play[m].mean()), "model_p_play": float(pp[m].mean()),
       "human_hog": float(human_hog[m].mean()), "model_hog": float((pp * p_hog)[m].mean()),
       "human_hog_ci": boot(m, lambda s: human_hog[s].mean()), "model_hog_ci": boot(m, lambda s: (pp * p_hog)[s].mean())}
  rows.append(r)
  print(f"{lo:>4}..{hi:<5} {r['n']:6d}   human play {r['human_play']:.3f}  model {r['model_p_play']:.3f}   human hog {r['human_hog']:.4f} {r['human_hog_ci']}  model {r['model_hog']:.4f} {r['model_hog_ci']}")
out["A2_lead_quiet"] = rows

# ---------------------------------------------------------------- A3: after an expensive opponent troop at the back
print("\nA3. opponent's last play = troop/building costing >= 5 placed at y <= 5 (his back), 1-5 s ago; hog in hand, own elixir >= 4")
last = [d["hist"][-1] if d["hist"] else None for d in D]
lastopp = []
for d in D:
  e = next((h for h in reversed(d["hist"]) if h[1] == 1), None)
  lastopp.append(e)
big_back = np.array([e is not None and e[2] not in SPELLS and cost_of(e[2]) >= 5 and e[5] <= 5 for e in lastopp])
m_b = has_hog & (e_own >= 4) & big_back & (dt_opp >= 1) & (dt_opp < 5)
m_q = has_hog & (e_own >= 4) & (dt_opp >= 6)
for name, m in (("after big back play", m_b), ("quiet (opp idle >= 6 s)", m_q)):
  r = {"n": int(m.sum()), "human_play": float(play[m].mean()), "model_p_play": float(pp[m].mean()),
       "human_hog": float(human_hog[m].mean()), "model_hog": float((pp * p_hog)[m].mean()),
       "human_hog_ci": boot(m, lambda s: human_hog[s].mean()), "model_hog_ci": boot(m, lambda s: (pp * p_hog)[s].mean()),
       "model_P_hog": float(p_hog[m].mean())}
  out["A3_" + name] = r
  print(f"{name:26s} n {r['n']:6d}  human play {r['human_play']:.3f} model {r['model_p_play']:.3f}  human hog/0.5s {r['human_hog']:.4f} {r['human_hog_ci']}  model {r['model_hog']:.4f} {r['model_hog_ci']}  model P(hog|play) {r['model_P_hog']:.3f}")
# lane: when the human answers with hog, is it the lane opposite to the big unit? and the model's hog cell?
mm = m_b & human_hog
opp_x = np.array([e[4] if e is not None else 9 for e in lastopp])
side_lane = (opp_x <= 6) | (opp_x >= 11)               # big unit clearly in one lane
sel = np.where(mm & side_lane)[0]
if len(sel):
  h_x = np.array([D[i]["cell"][0] for i in sel]); mdl_x = cells[sel, hog_idx[sel]] % W
  ox = opp_x[sel]
  out["A3_lane"] = {"n": int(len(sel)), "human_opposite": float(((h_x <= 8) != (ox <= 8)).mean()), "model_opposite": float(((mdl_x <= 8) != (ox <= 8)).mean())}
  print("   hog answers with the big unit in a side lane:", out["A3_lane"])
sel = np.where(m_b & side_lane)[0]
mdl_x = cells[sel, hog_idx[sel]] % W
out["A3_lane_model_all"] = {"n": int(len(sel)), "model_hog_cell_opposite": float(((mdl_x <= 8) != (opp_x[sel] <= 8)).mean())}
print("   model hog cell opposite to the big unit, all such states:", out["A3_lane_model_all"])

# ---------------------------------------------------------------- A4: counterfactual sweeps of the opponent-elixir input
print("\nA4. counterfactual: quiet states (opp idle >= 6 s, own elixir 5-9, hog in hand); ONLY the opponent-elixir input changes")
q = np.where(has_hog & (dt_opp >= 6) & (e_own >= 5) & (e_own <= 9))[0]
q = rng.choice(q, min(2500, len(q)), replace=False)
Q = [D[i] for i in q]
hq = hog_idx[q]
print(f"   states {len(Q)}; their real opponent-elixir estimate: mean {e_opp[q].mean():.1f}")
rows = []
for v in (2, 4, 6, 8, 10):
  DD = []
  for d in Q:
    d2 = copy.copy(d); d2["e_opp"] = float(v); DD.append(d2)
  p1, c1, cl = run(DD)
  ph = c1[np.arange(len(Q)), hq]
  hy = cl[np.arange(len(Q)), hq] // W
  r = {"e_opp": v, "p_play": float(p1.mean()), "above_tau": float((p1 >= TAU).mean()), "P_hog": float(ph.mean()),
       "hog_top": float((c1.argmax(1) == hq).mean()), "attack": float((p1 * ph).mean()), "hog_at_bridge_or_beyond": float((hy <= 20).mean())}
  rows.append(r); print("   ", r)
out["A4_sweep_e_opp"] = rows
# paired difference 2 vs 10 with a bootstrap over states
DD2 = [dict(d, e_opp=2.0) for d in Q]; DD10 = [dict(d, e_opp=10.0) for d in Q]
a2 = run(DD2); a10 = run(DD10)
diff = a2[0] * a2[1][np.arange(len(Q)), hq] - a10[0] * a10[1][np.arange(len(Q)), hq]
r = np.random.default_rng(2)
bs = [diff[r.integers(0, len(diff), len(diff))].mean() for _ in range(1000)]
out["A4_diff_attack_2_vs_10"] = {"mean": float(diff.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                 "dp_play": float((a2[0] - a10[0]).mean())}
print("    attack propensity (p_play*P(hog)) at opp elixir 2 minus at 10:", out["A4_diff_attack_2_vs_10"])

# insert an expensive play at the back, with and without the elixir bookkeeping
print("\nA5. counterfactual: insert Golem (8) / PEKKA (7) at the opponent's back corner 2 s ago; with and without lowering his elixir input")
rows = []
for card in ("golem", "pekka"):
  for keep_el in (False, True):
    res = []
    for x in (2, 15):
      DD = []
      for d in Q:
        d2 = copy.copy(d)
        d2["hist"] = (list(d["hist"]) + [(d["t"] - 2.0, 1, card, 0, x, 2)])[-K_HIST:]
        d2["dt_opp"] = 2.0; d2["n_opp"] = d["n_opp"] + 1
        d2["e_opp"] = d["e_opp"] if keep_el else max(0.0, d["e_opp"] - cost_of(card))
        DD.append(d2)
      p1, c1, cl = run(DD)
      ph = c1[np.arange(len(Q)), hq]; hx = cl[np.arange(len(Q)), hq] % W
      res.append((p1.mean(), ph.mean(), (p1 * ph).mean(), ((hx <= 8) != (x <= 8)).mean()))
    res = np.mean(res, 0)
    r = {"card": card, "elixir_input_lowered": not keep_el, "p_play": float(res[0]), "P_hog": float(res[1]), "attack": float(res[2]), "hog_opposite_lane": float(res[3])}
    rows.append(r); print("   ", r)
base = run(Q)
bh = base[1][np.arange(len(Q)), hq]
out["A5_insert_big_back"] = {"baseline": {"p_play": float(base[0].mean()), "P_hog": float(bh.mean()), "attack": float((base[0] * bh).mean())}, "rows": rows}
print("    baseline (nothing inserted):", out["A5_insert_big_back"]["baseline"])

# ---------------------------------------------------------------- B1: by own elixir
print("\nB1. all grid states by OWN elixir: human play rate per 0.5 s vs model")
rows = []
for lo, hi in ((0, 2), (2, 4), (4, 6), (6, 8), (8, 9), (9, 9.9), (9.9, 10.1)):
  m = (e_own >= lo) & (e_own < hi)
  r = {"e_own": [lo, hi], "n": int(m.sum()), "human_play": float(play[m].mean()), "model_p_play": float(pp[m].mean()), "model_above_tau": float((pp[m] >= TAU).mean())}
  rows.append(r); print("   ", r)
out["B1_by_own_elixir"] = rows

print("\nB2. quiet + nearly full (own elixir >= 9, opp idle >= 5 s): what is played and where")
m = (e_own >= 9) & (dt_opp >= 5)
mp = m & play & np.array([d["nlab"] >= 0 for d in D])
hz = Counter(zone(y) for y in human_y[mp]); mz = Counter(zone(y) for y in top_y[mp])
hc = Counter(human_card[mp]); mc = Counter(top_card[mp])
n = int(mp.sum())
out["B2_full_quiet"] = {"n_states": int(m.sum()), "n_plays": n, "human_play": float(play[m].mean()), "model_p_play": float(pp[m].mean()),
                        "model_above_tau": float((pp[m] >= TAU).mean()),
                        "human_zone": {k: v / n for k, v in hz.items()}, "model_zone": {k: v / n for k, v in mz.items()},
                        "human_card": {k: round(v / n, 3) for k, v in hc.most_common()}, "model_card": {k: round(v / n, 3) for k, v in mc.most_common()},
                        "same_card": float((human_card[mp] == top_card[mp]).mean()),
                        "same_zone": float(np.mean([zone(a) == zone(b) for a, b in zip(human_y[mp], top_y[mp])]))}
for k, v in out["B2_full_quiet"].items():
  print("   ", k, v)
# reference: the same but with a lot less elixir
m2 = (e_own >= 4) & (e_own < 7) & (dt_opp >= 5)
mp2 = m2 & play & np.array([d["nlab"] >= 0 for d in D])
n2 = int(mp2.sum())
out["B2_ref_mid_elixir_quiet"] = {"n_plays": n2, "human_zone": {k: v / n2 for k, v in Counter(zone(y) for y in human_y[mp2]).items()},
                                  "model_zone": {k: v / n2 for k, v in Counter(zone(y) for y in top_y[mp2]).items()},
                                  "human_card": {k: round(v / n2, 3) for k, v in Counter(human_card[mp2]).most_common()},
                                  "model_card": {k: round(v / n2, 3) for k, v in Counter(top_card[mp2]).most_common()}}
print("    reference, own elixir 4-7, quiet:", out["B2_ref_mid_elixir_quiet"])

print("\nB3. counterfactual: quiet states (opp idle >= 6 s); ONLY the own-elixir input changes")
q = np.where((dt_opp >= 6) & (e_own >= 5))[0]
q = rng.choice(q, min(2500, len(q)), replace=False)
Q = [D[i] for i in q]
rows = []
for v in (4, 6, 8, 9, 10):
  DD = [dict(d, e_own=float(v)) for d in Q]
  p1, c1, cl = run(DD)
  tk = c1.argmax(1); ty = cl[np.arange(len(Q)), tk] // W
  tc = Counter(d["hand"][k] for d, k in zip(Q, tk))
  r = {"e_own": v, "p_play": float(p1.mean()), "above_tau": float((p1 >= TAU).mean()),
       "top_zone": {k: round(n_ / len(Q), 3) for k, n_ in Counter(zone(y) for y in ty).most_common()},
       "top_card": {k: round(n_ / len(Q), 3) for k, n_ in tc.most_common()}}
  rows.append(r); print("   ", r)
out["B3_sweep_e_own"] = rows

json.dump(out, open(sys.argv[2], "w"), indent=1)
print("\nsaved", sys.argv[2])
