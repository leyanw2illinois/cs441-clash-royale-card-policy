"""vn2 (2026-12-10): hand features shared by data generation, training and the search leaf (NEW file).

feats(tw6, e_own, e_opp, t, fl, bfe) -> (n, NF) float32, seat frame:
  own L/R/K hp / max, enemy L/R/K hp / max, own crowns lost / 3, enemy crowns lost / 3, G so far / 8, t / 300, OT flag,
  own elixir / 10, enemy elixir / 10 (both as the policy's ctx sees them), opponent-is-FL flag, board (8, below).
board_feats(E): troops / buildings (kind 1 or 2) by side (0 own, 1 enemy) x half (row < 16, row >= 16): count / 10 and
  hp sum / 1000 -> 8 values.  E = bs_harness.board_raw(o)[0] (dict of entity columns, seat frame) or None.
Splits by game seed: seed % 10 == 0 report (held out), == 1 early-stopping validation, else train."""
import numpy as np

PMAX, KMAX = 3052.0, 4824.0
NB = 8
NF = 14 + NB
BUCKETS = ((0, 60, "0-60"), (60, 120, "60-120"), (120, 180, "120-180"), (180, 1e9, "OT"))


def crowns(tw3):
    l, r, k = tw3[:, 0], tw3[:, 1], tw3[:, 2]
    return np.where(k <= 0, 3, (l <= 0).astype(int) + (r <= 0).astype(int))


def gso(tw6):
    tw6 = np.asarray(tw6, np.float32)
    own, en = np.maximum(tw6[:, 0:3], 0), np.maximum(tw6[:, 3:6], 0)
    co, ce = crowns(tw6[:, 0:3]), crowns(tw6[:, 3:6])
    return (own.sum(1) - en.sum(1)) / 1000.0 + 2.0 * (ce - co), co, ce


def board_feats(E):
    f = np.zeros(NB, np.float32)
    if E is None:
        return f
    kind, side, row = np.asarray(E["kind"]), np.asarray(E["side"]), np.asarray(E["row"])
    hp = np.maximum(np.asarray(E["hp"], np.float64), 0)
    u = (kind == 1) | (kind == 2)
    i = 0
    for s in (0, 1):
        for h in (0, 1):
            m = u & (side == s) & ((row >= 16) if h else (row < 16))
            f[i] = m.sum() / 10.0
            f[i + 1] = hp[m].sum() / 1000.0
            i += 2
    return f


def feats(tw6, e_own, e_opp, t, fl, bfe):
    tw6 = np.asarray(tw6, np.float32)
    g, co, ce = gso(tw6)
    m = np.array([PMAX, PMAX, KMAX, PMAX, PMAX, KMAX], np.float32)
    t = np.asarray(t, np.float32)
    n = len(tw6)
    F = np.concatenate([np.clip(tw6[:, 0:6] / m, 0, 1), (co / 3.0)[:, None], (ce / 3.0)[:, None], (g / 8.0)[:, None],
                        (t / 300.0)[:, None], (t >= 180)[:, None], (np.asarray(e_own) / 10.0)[:, None],
                        (np.asarray(e_opp) / 10.0)[:, None], np.broadcast_to(np.asarray(fl, np.float32), (n,))[:, None],
                        np.asarray(bfe, np.float32).reshape(n, NB)], 1)
    return F.astype(np.float32), g


def bucket_of(t):
    t = np.asarray(t)
    return np.where(t < 60, 0, np.where(t < 120, 1, np.where(t < 180, 2, 3)))


def base_pred(coef, fl, t, g):
    """fitted baseline final G ~ a + b * G_so_far per (group, bucket); coef (2, 4, 2), group 1 = FL."""
    coef = np.asarray(coef)
    gi = np.broadcast_to(np.asarray(fl, int), np.shape(g))
    b = bucket_of(t)
    return coef[gi, b, 0] + coef[gi, b, 1] * g


def fit_base(fl, t, g, y):
    coef = np.zeros((2, 4, 2))
    b = bucket_of(t)
    for gi in (0, 1):
        for k in range(4):
            m = (fl == gi) & (b == k)
            if m.sum() >= 10:
                X = np.stack([np.ones(m.sum()), g[m]], 1)
                coef[gi, k] = np.linalg.lstsq(X, y[m], rcond=None)[0]
    return coef
