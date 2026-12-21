import numpy as np
from phase_thought.field import PhaseField


def test_order_bounds():
    fld = PhaseField.random(32, seed=1)
    assert 0.0 <= fld.order <= 1.0


def test_synchronization():
    fld = PhaseField.random(64, omega_mean=0.0, omega_std=0.01, K=5.0, seed=1)
    hist = fld.run(500, noise=0.0, seed=1)
    assert hist["orders"][-1] > 0.9


def test_collapse():
    fld = PhaseField.random(64, omega_mean=0.0, omega_std=1.0, K=0.0, seed=1)
    hist = fld.run(500, noise=0.0, seed=1)
    assert hist["orders"][-1] < 0.2


def test_noise_prevents_freeze():
    fld = PhaseField.random(64, omega_mean=0.0, omega_std=0.0, K=5.0, seed=1)
    hist = fld.run(200, noise=0.1, seed=1)
    assert hist["orders"][-1] < 0.99


def test_shift_symmetry():
    """Сдвиг всех фаз не меняет R — фундаментальная симметрия."""
    fld = PhaseField.random(32, seed=1)
    r_before = fld.order
    fld.shift_all(1.234)
    assert np.isclose(fld.order, r_before, atol=1e-9)


def test_mean_phase():
    fld = PhaseField.random(32, seed=1)
    assert -np.pi <= fld.mean_phase <= np.pi


def test_is_collapsed_and_synchronized():
    fld_collapse = PhaseField(
        thetas=np.linspace(0, 2 * np.pi, 32, endpoint=False),
        omegas=np.zeros(32), K=0.0)
    assert fld_collapse.is_collapsed()

    fld_sync = PhaseField(
        thetas=np.zeros(32), omegas=np.zeros(32), K=1.0)
    assert fld_sync.is_synchronized()
