# builds flt_train.py = bsd2_train.py + fl group + imitation rows (bsd2_train.py itself is not changed)
import re
src = open("bsd2_train.py").read()
s = src
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (a, s.count(a))
    s = s.replace(a, b)
HDR = '''"""[flt_train.py = bsd2_train.py + (1) opponent group "fl" (runs named *__fl from flt_run.py: group "fl:<FL checkpoint
stem>", returns standardised per (group, learner deck) like every other group, G = tower-HP difference / 1000 + 2 x crown
difference, i.e. continuous even when nearly every game is lost); (2) the lost-game rule (ZL) ignores fl rows entirely:
the W/L/D counts that trigger it and the rows it zeroes are non-fl rows only (FL beats the learner ~97 %, so counting fl
games would zero all lost games of the Hog deck); (3) --imit_runs: FL-seat rows (fl_imit.npz from flt_run.py --imit)
appended to the training rows with fixed weight --imit_w (z = 0, not part of the beta search; seed % 20 == 0 held out).
Writes out/flt/OUT_train.json; OUT must start with "flt_".  (flt, 2026-12-09)]
'''
s = HDR + s[3:] if s.startswith('"""') else HDR + s
rep('  p.add_argument("--weights_only", default="")\n',
    '  p.add_argument("--weights_only", default="")\n  p.add_argument("--imit_runs", default="")\n  p.add_argument("--imit_w", type=float, default=1.0)\n')
rep('      opp = "self:" + Path(info["card1"]).stem\n',
    '      opp = "self:" + Path(info["card1"]).stem\n    if opp == "fl":\n      opp = "fl:" + Path(info["card1"]).stem\n')
rep('    for s, (G, g) in R.items():\n      c = gcount',
    '    if opp.startswith("fl:"):\n      continue\n    for s, (G, g) in R.items():\n      c = gcount')
rep('    rwin.append(', '    rfl.append(np.full(int(keep.sum()), opp.startswith("fl:"), bool))\n    rwin.append(')
rep('  parts, zs, rdeck, rwin = [], [], [], []\n', '  parts, zs, rdeck, rwin = [], [], [], []\n  rfl = []\n')
rep('  lost = rwin == 1\n', '  rfl = np.concatenate(rfl)\n  lost = (rwin == 1) & ~rfl\n')
rep('    m = (rdeck == k) & trm\n', '    m = (rdeck == k) & trm & ~rfl\n')
IM = '''  # ---- flt: FL-group weight share and FL-seat imitation rows
  sw_all = float(w[tr_i].sum())
  print("FLT fl rows", int(rfl.sum()), "train weight share of fl rows", round(float(w[tr_i][rfl[tr_i]].sum()) / max(sw_all, 1e-9), 4), flush=True)
  n_imit = 0
  if a.imit_runs:
    IMl = [dict(np.load(Path(d) / "fl_imit.npz")) for d in a.imit_runs.split(",") if (Path(d) / "fl_imit.npz").is_file()]
    if IMl:
      IMc = {k: np.concatenate([q[k] for q in IMl]) for k in S}
      n0, n_imit = len(z), len(IMc["seed"])
      S = {k: np.concatenate([S[k], IMc[k].astype(S[k].dtype)]) for k in S}
      z = np.concatenate([z, np.zeros(n_imit, z.dtype)])
      w = np.concatenate([w, np.full(n_imit, a.imit_w, w.dtype)])
      w0 = np.concatenate([w0, np.full(n_imit, a.imit_w, w0.dtype)])
      new = np.arange(n0, n0 + n_imit)
      hm = (IMc["seed"] % 20) == 0
      tr_i = np.concatenate([tr_i, new[~hm]])
      ho_i = np.concatenate([ho_i, new[hm]])
    print("FLT imitation rows", n_imit, "w", a.imit_w, "train weight share", round(float(w[tr_i][tr_i >= len(rfl)].sum()) / max(float(w[tr_i].sum()), 1e-9), 4), flush=True)
'''
rep('  print("selfplay rows", len(z)', IM + '  print("selfplay rows", len(z)')
rep('"bsd2_zeroed_decks": [k for k in zl if zl[k]["action"] == "ZERO_LOST"]}',
    '"bsd2_zeroed_decks": [k for k in zl if zl[k]["action"] == "ZERO_LOST"], "flt_imit_runs": a.imit_runs, "flt_imit_w": a.imit_w, "flt_imit_rows": n_imit}')
rep('(HERE / "out" / "bsd2" / (a.out + "_train.json"))', '(HERE / "out" / "flt" / (a.out + "_train.json"))')
rep('  out_pt = EP / "out" / (a.out + ".pt")\n', '  assert a.out.startswith("flt_"), "flt checkpoints are event_policy/out/flt_*.pt"\n  out_pt = EP / "out" / (a.out + ".pt")\n')
assert "bsd2\" /" not in s
open("flt_train.py", "w").write(s)
print("OK", len(src), len(s))
