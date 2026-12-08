"""Обучение: логистическая потеря + регуляризация, CV, бутстрэп."""

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

from .model import SIGN, W0

FEAT = ["s", "u", "invF", "invM", "R"]
PRIOR = np.array([np.log(0.05), np.log(3.0), 1.4])  # log lam0, log alpha, logit delta


def prepare(df, s_max=48, u_max=4):
    d = df.copy()
    d["s"] = d["S"] / s_max
    d["u"] = d["U"] / u_max
    d["R"] = 1 - d["U"] / d["K"]
    d["invF"] = 1 - d["F"]
    d["invM"] = 1 - d["M"]
    return d


def predict(theta, d):
    w = theta[:5]
    lam0, alpha, delta = np.exp(theta[5]), np.exp(theta[6]), 1 / (1 + np.exp(-theta[7]))
    D = np.clip((d[FEAT].values * SIGN) @ w, 0, 1)
    lam = lam0 * (1 + alpha * D) * delta ** (d["n"].values - 1)
    return 1 - np.exp(-lam * d["t"].values), D


def loss(theta, d, y, rho_w=0.0, l1=0.0, rho_p=0.0, mu=10.0):
    p, _ = predict(theta, d)
    p = np.clip(p, 1e-9, 1 - 1e-9)
    nll = -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    w = theta[:5]
    reg = rho_w * np.sum((w - W0) ** 2) + l1 * np.sum(np.abs(w - W0))
    reg += rho_p * np.sum((theta[5:] - PRIOR) ** 2) + mu * (w[:4].sum() - 1) ** 2
    return nll + reg


def fit(df, rho0=50.0, l1=0.0, rho_p=1.0, mu=10.0, callback=None):
    d = prepare(df)
    y = d["E"].values
    n = len(d)
    th0 = np.concatenate([W0, PRIOR])
    bounds = [(0, 1)] * 5 + [(-8, 2), (-3, 3), (-3, 3)]
    for i, f in enumerate(FEAT):
        if d[f].std() < 1e-6:
            bounds[i] = (W0[i], W0[i])
    return minimize(
        loss, th0, args=(d, y, rho0 / n, l1, rho_p * 10 / n, mu), method="L-BFGS-B", bounds=bounds, callback=callback
    )


def auc(y, p):
    r = rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def logloss(theta, df):
    d = prepare(df)
    p, _ = predict(theta, d)
    p = np.clip(p, 1e-9, 1 - 1e-9)
    y = d["E"].values
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def cv_select(df, grid=(0.1, 1, 10, 100, 1000), k=5, seed=0):
    idx = np.random.default_rng(seed).permutation(len(df))
    folds = np.array_split(idx, k)
    out = {}
    for rho in grid:
        ll = []
        for f in range(k):
            te = df.iloc[folds[f]]
            tr = df.iloc[np.concatenate([folds[j] for j in range(k) if j != f])]
            ll.append(logloss(fit(tr, rho0=rho * len(tr)).x, te))
        out[rho] = float(np.mean(ll))
    return min(out, key=out.get), out


def bootstrap_std(df, rho0=50.0, B=30, seed=1):
    rng = np.random.default_rng(seed)
    W = [fit(df.iloc[rng.integers(0, len(df), len(df))], rho0=rho0).x[:5] for _ in range(B)]
    return np.std(W, axis=0)


def fit_with_history(df, **kw):
    """Возвращает результат и историю (theta, loss) по итерациям."""
    d = prepare(df)
    y = d["E"].values
    n = len(d)
    H = []
    rho0 = kw.get("rho0", 50.0)
    th0 = np.concatenate([W0, PRIOR])
    f = lambda th: loss(th, d, y, rho0 / n, 0.0, 10 / n, 10.0)
    H.append((th0.copy(), f(th0)))
    res = fit(df, callback=lambda x: H.append((x.copy(), f(x))), **kw)
    return res, H
