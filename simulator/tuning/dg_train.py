"""dg (2026-12-10): DAgger training = fli_train.py (card / placement) or flc_train_t.py (timing) UNCHANGED on disk, run with
  * output names dg_* (event_policy/out/dg_*.pt, curves in sim/tuning/out/dg/),
  * the non-human part of every batch split between FirstLight's own-play rows (teacher 0 / 1) and the shadow rows
    (teacher 2) with share DG_SH_SHARE of the non-human part for the shadow rows (default 0.5; uniform over all
    rows if there are no shadow rows),
  * held-out metrics split by teacher (card: own_val = FL own plays, shadow_val = shadow rows; timing: auc_t0/t1/t2).
  python dg_train.py card --data general.npz,everlight.npz,dg_r1_card.npz --out dg_r1_card --human_share 0.25
  python dg_train.py time --fl t_gr1.npz,...,dg_r1_time.npz --out dg_r1_time --share 0.75
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
kind = sys.argv[1]
tgt = HERE / {"card": "fli_train.py", "time": "flc_train_t.py"}[kind]
src = tgt.read_text()


def rep(a, b, n=1):
    global src
    assert src.count(a) == n, (a, src.count(a))
    src = src.replace(a, b)


if kind == "card":
    rep('a.out.startswith("fli_")', 'a.out.startswith("dg_")')
    rep('"out" / "fli"', '"out" / "dg"', 2)
    rep('return {"fl_val": metrics(F, f_va), "human_val": metrics(HA, h_va)}',
        'return {"fl_val": metrics(F, f_va), "own_val": metrics(F, f_va[F["teacher"][f_va] < 2]), '
        '"shadow_val": metrics(F, f_va[F["teacher"][f_va] == 2]), "human_val": metrics(HA, h_va)}')
    rep("fi = f_tr[rs.integers(len(f_tr), size=nf)]", "fi = _dg_pick(nf)")
    rep("assert len(f_tr) > 0", '''assert len(f_tr) > 0
    import os as _os
    _shs = float(_os.environ.get("DG_SH_SHARE", "0.5") or 0)
    _fo, _fs = f_tr[F["teacher"][f_tr] < 2], f_tr[F["teacher"][f_tr] == 2]
    print("DG_TRAIN card: own rows %d shadow rows %d shadow share %.2f" % (len(_fo), len(_fs), _shs if len(_fs) else 0), flush=True)

    def _dg_pick(n):
        if _shs <= 0 or len(_fs) == 0:
            return f_tr[rs.integers(len(f_tr), size=n)]
        ns = int(round(n * _shs))
        return np.concatenate([_fo[rs.integers(len(_fo), size=n - ns)], _fs[rs.integers(len(_fs), size=ns)]])''')
else:
    rep('c.out.startswith("flc_")', 'c.out.startswith("dg_")')
    rep('"out" / "flc"', '"out" / "dg"')
    rep("for t in (0, 1):", "for t in (0, 1, 2):")
    rep("bs.append(batch_of(FLd, ftr[torch.randint(len(ftr), (n_fl,), device=dev)]))", "bs.append(batch_of(FLd, _dg_pick(n_fl)))")
    rep("fyv = (FLd", '''import os as _os
    _shs = float(_os.environ.get("DG_SH_SHARE", "0.5") or 0)
    _tr = np.where((seed % 20 != 0) & use)[0]
    _fo = torch.as_tensor(_tr[teach[_tr] < 2], device=dev)
    _fs = torch.as_tensor(_tr[teach[_tr] == 2], device=dev)
    print("DG_TRAIN time: own rows %d shadow rows %d shadow share %.2f" % (len(_fo), len(_fs), _shs if len(_fs) else 0), flush=True)

    def _dg_pick(n):
        if _shs <= 0 or len(_fs) == 0:
            return ftr[torch.randint(len(ftr), (n,), device=dev)]
        ns = int(round(n * _shs))
        return torch.cat([_fo[torch.randint(len(_fo), (n - ns,), device=dev)], _fs[torch.randint(len(_fs), (ns,), device=dev)]])
    fyv = (FLd''')
sys.argv = [str(tgt)] + sys.argv[2:]
sys.path.insert(0, str(HERE))
exec(compile(src, str(tgt), "exec"), {"__name__": "__main__", "__file__": str(tgt)})
