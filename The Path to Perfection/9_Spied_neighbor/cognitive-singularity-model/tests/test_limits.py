"""Проверка предельных случаев — доказательство непротиворечивости."""

import numpy as np
import pytest
from csm import Params, State, derivatives, regime, simulate


def test_first_model_limit():
    """Первая модель: ξ→0, β=0, R≫R0 ⇒ dU/dt→0, η падает."""
    p = Params(C_max=10.0, beta=0.0, delta=0.0, kappa=0.0)
    s = State(K=10.0, U=0.0, R=1e6, S=0.0)
    d = derivatives(s, 0.0, p)
    assert d[1] == pytest.approx(0.0, abs=1e-9)  # dU/dt=0 при ξ=0
    assert regime(p) == "raw"


def test_matrue_regime():
    """Вторая модель: высокое κ, низкое μ ⇒ Λ>1, режим matrue."""
    p = Params(kappa=1.0, mu=0.01, beta=0.5, C_max=10.0)
    assert regime(p) == "matrue"


def test_critical_point():
    """Λ=1 достигается подбором κ."""
    p0 = Params()
    kappa_crit = p0.mu * p0.S_crit / (p0.C_max + p0.beta * p0.P0)
    p = Params(kappa=kappa_crit)
    assert regime(p) == "critical"


def test_eta_nonnegative():
    p = Params()
    tr = simulate(p, t_end=50.0, dt=0.1)
    assert np.all(tr.eta >= -1e-6)


def test_structrue_bounded():
    p = Params(kappa=0.5, mu=0.05)
    tr = simulate(p, t_end=200.0, dt=0.1)
    assert np.all(tr.S >= 0.0)
    assert tr.S[-1] < 1e4
