import numpy as np
from sklearn.metrics import roc_auc_score

EPS = 1e-6


def ece(y, p, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def metrics(y, p):
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    out = {"n": int(len(y)), "accuracy": float(((p >= 0.5) == y).mean()),
           "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
           "brier": float(np.mean((p - y) ** 2)), "ece": ece(y, p)}
    out["auc"] = float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else float("nan")
    return out


def reconcile(p_rows):
    p = np.asarray(p_rows, float)
    return 0.5 * (p[0::2] + 1.0 - p[1::2])


def bootstrap(y, p, p_base, iters=2000, seed=0):
    y, p, p_base = map(lambda a: np.asarray(a, float), (y, p, p_base))
    rng = np.random.default_rng(seed)
    n = len(y)
    keys = ["accuracy", "auc", "log_loss", "brier", "ece"]
    samp = {k: [] for k in keys}
    diff = []
    for _ in range(iters):
        i = rng.integers(0, n, n)
        m = metrics(y[i], p[i])
        for k in keys:
            samp[k].append(m[k])
        diff.append(np.mean((p[i] - y[i]) ** 2) - np.mean((p_base[i] - y[i]) ** 2))
    ci = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in samp.items()}
    d = np.asarray(diff)
    point = float(np.mean((p - y) ** 2) - np.mean((p_base - y) ** 2))
    ci["brier_minus_prior"] = {"point": point, "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                               "p_model_not_better": float((d >= 0).mean())}
    return ci
