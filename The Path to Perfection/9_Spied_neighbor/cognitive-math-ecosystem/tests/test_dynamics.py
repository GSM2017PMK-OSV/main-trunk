import numpy as np
from cme.potential import Params, lnK
from cme.model import simulate, const_control
from cme.analysis import equilibrium, health_conditions, lyapunov_trace


def _initial(p):
    return np.array([2.0, 0.5, 0.2, 0.3 * lnK(p), 0.2])


def test_lyapunov_monotone():
    p = Params()
    ctrl = const_control(A=0.5, L=1.0, Ad=0.4, Ar=0.1)
    t, xs, pots = simulate(_initial(p), 30.0, 0.02, ctrl, p)
    ly = lyapunov_trace(t, pots)
    assert ly["monotone"], f"potential increased: {ly['max_increase']}"


def test_convergence_to_equilibrium():
    p = Params()
    A, L, Ad, Ar = 0.5, 1.0, 0.4, 0.1
    ctrl = const_control(A, L, Ad, Ar)
    t, xs, pots = simulate(_initial(p), 60.0, 0.02, ctrl, p)
    eq = equilibrium(A, L, Ad, Ar, p)
    target = np.array([eq["F"], eq["U"], eq["V"], eq["H"], eq["S"]])
    err = np.linalg.norm(xs[-1] - target)
    assert err < 1e-2, f"final error {err}"


def test_health_flags_pass():
    p = Params()
    flags = health_conditions(A=0.5, L=1.0, Ad=0.4, Ar=0.1, p=p)
    assert all(flags.values()), flags


def test_health_flags_fail_under_ai_flood():
    p = Params()
    flags = health_conditions(A=100.0, L=0.1, Ad=0.0, Ar=10.0, p=p)
    assert not flags["rho*A<kappa*L"]
    assert not flags["lam*A<sigma"]
    assert not flags["V>=Vmin"]
