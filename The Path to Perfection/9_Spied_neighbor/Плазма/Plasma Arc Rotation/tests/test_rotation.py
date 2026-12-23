import numpy as np
from plasma_arc.magnetic_field import ToroidalMagnet
from plasma_arc.rotation import (PlasmaArcModel, arc_moment_of_inertia,
                                 drag_torque)


def test_drag_torque_monotonic():
    """Момент сопротивления растёт с omega."""
    R = 0.02
    vals = [drag_torque(w, R) for w in [0.0, 10.0, 100.0, 1000.0]]
    assert all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))


def test_drag_zero_at_rest():
    assert drag_torque(0.0, 0.02) == 0.0


def test_moment_of_inertia_positive():
    J = arc_moment_of_inertia(rho=1e-2, a=1e-3, L=0.05, R=0.02)
    assert J > 0


def test_steady_state_reached():
    """При больших временах omega выходит на плато."""
    magnet = ToroidalMagnet(moment=0.5, radius=0.02)
    model = PlasmaArcModel(current=10.0, magnet=magnet, arc_length=0.05)
    res = model.simulate(duration=1.0, n_points=500)
    # производная в конце близка к нулю
    d_omega = np.gradient(res.omega, res.t)
    assert abs(d_omega[-1]) < abs(d_omega[0]) * 0.1 + 1e-3


def test_omega_positive():
    magnet = ToroidalMagnet(moment=0.5, radius=0.02)
    model = PlasmaArcModel(current=10.0, magnet=magnet)
    res = model.simulate(duration=0.1, n_points=200)
    assert res.omega_steady >= 0.0
