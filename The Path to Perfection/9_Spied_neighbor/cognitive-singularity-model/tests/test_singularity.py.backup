import numpy as np
from csm import Params, lambda_of, find_critical_time

def test_lambda_grows_with_beta():
    p0 = Params(beta=0.0)
    p1 = Params(beta=1.0)
    assert lambda_of(0.0, p1) > lambda_of(0.0, p0)

def test_critical_time_exists():
    p = Params(kappa=0.2, mu=0.05, beta=0.5)
    t_c = find_critical_time(p, t_max=100.0, dt=0.1)
    # Может быть None, если Λ сразу > 1 — тогда это mature
    if t_c is not None:
        assert 0.0 <= t_c <= 100.0

def test_lambda_below_one_for_raw():
    p = Params(kappa=1e-4, mu=1.0, beta=0.0)
    assert lambda_of(0.0, p) < 1.0
