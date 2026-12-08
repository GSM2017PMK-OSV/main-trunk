import numpy as np
import pandas as pd
from snv import fit as F


def make(N=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "S": rng.integers(10, 49, N),
            "K": rng.integers(1, 5, N),
            "F": rng.random(N),
            "M": rng.random(N),
            "n": rng.integers(1, 6, N),
            "t": rng.uniform(1, 20, N),
        }
    )
    df["U"] = np.minimum(df.K, rng.integers(1, 5, N))
    true = np.array([0.3, 0.1, 0.5, 0.2, 0.1, np.log(0.03), np.log(3), 1.4])
    p, _ = F.predict(true, F.prepare(df))
    df["E"] = (rng.random(N) < p).astype(int)
    return df


def test_fit_converges_and_beats_chance():
    df = make()
    tr, te = df[:300], df[300:]
    res = F.fit(tr)
    assert res.success
    assert F.auc(te.E.values, F.predict(res.x, F.prepare(te))[0]) > 0.55


def test_regularization_keeps_weights_near_prior():
    df = make(120)
    w_free = F.fit(df, rho0=0.0).x[:5]
    w_reg = F.fit(df, rho0=500.0).x[:5]
    assert np.abs(w_reg - F.W0).sum() <= np.abs(w_free - F.W0).sum() + 1e-6


def test_constant_featrue_weight_frozen():
    df = make(200)
    df["F"] = 0.0
    assert abs(F.fit(df).x[2] - F.W0[2]) < 1e-9


def test_history_decreasing_loss():
    _, H = F.fit_with_history(make(200))
    assert H[-1][1] <= H[0][1]
