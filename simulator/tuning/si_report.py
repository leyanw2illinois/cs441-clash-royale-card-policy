"""Generation-data summary (agent E): python si_report.py DIR1,DIR2,... [--crown_bonus 2.0]
Per opponent type: games, own plays, mean sampled-card prob, and by tau bucket: n, win, crown diff, mean G, mean z."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from si_train import game_returns   # noqa: E402

bonus = float(sys.argv[sys.argv.index("--crown_bonus") + 1]) if "--crown_bonus" in sys.argv else 2.0
by = {}
for d in sys.argv[1].split(","):
  d = Path(d)
  opp = "pool" if d.name.endswith("__pool") else "trainer"
  R = game_returns(d, bonus)
  taus = {int(k): v for k, v in json.loads((d / "si_tau.json").read_text())["tau"].items()}
  D = np.load(d / "si_decisions.npz")
  e = by.setdefault(opp, {"rows": [], "pc": [], "pcell": []})
  e["pc"].append(np.exp(D["logp_card"].astype(np.float64)))
  e["pcell"].append(np.exp(D["logp_cell"].astype(np.float64)))
  for s, (G, g) in R.items():
    e["rows"].append((taus[s], G, g["winner"] == 0, g["crowns_for"] - g["crowns_against"]))
for opp, e in by.items():
  A = np.array(e["rows"], dtype=np.float64)
  z = (A[:, 1] - A[:, 1].mean()) / A[:, 1].std()
  pc, pcell = np.concatenate(e["pc"]), np.concatenate(e["pcell"])
  print(f"{opp}: games {len(A)} plays {len(pc)} ({len(pc) / len(A):.1f}/game) mean p(sampled card) {pc.mean():.3f} "
        f"median p(sampled cell) {np.median(pcell):.4f} | G mean {A[:, 1].mean():.2f} sd {A[:, 1].std():.2f}")
  print("  tau bucket | n | win | crown diff | mean G | mean z [95% CI]")
  for lo in (0.04, 0.06, 0.08, 0.10):
    m = (A[:, 0] >= lo) & (A[:, 0] < lo + 0.02 + (1e-9 if lo == 0.10 else 0))
    n = int(m.sum())
    se = z[m].std() / np.sqrt(max(n, 1))
    print(f"  {lo:.2f}-{lo + 0.02:.2f} | {n} | {A[m, 2].mean():.3f} | {A[m, 3].mean():+.2f} | {A[m, 1].mean():.2f} | "
          f"{z[m].mean():+.3f} [{z[m].mean() - 1.96 * se:+.3f}, {z[m].mean() + 1.96 * se:+.3f}]")
