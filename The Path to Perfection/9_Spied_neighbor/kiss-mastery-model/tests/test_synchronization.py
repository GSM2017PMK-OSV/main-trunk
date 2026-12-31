from kiss_model.config import ModelConfig
from kiss_model.synchronization import (
    critical_coupling,
    simulate_kuramoto,
)


def test_critical_coupling_formula():
    cfg = ModelConfig(omega_a=1.0, omega_b=1.2)
    assert abs(critical_coupling(cfg) - 0.1) < 1e-9


def test_sync_when_k_above_critical():
    cfg = ModelConfig(omega_a=1.0, omega_b=1.2, coupling_k=1.0, t_end=30.0)
    r = simulate_kuramoto(cfg)
    # phase difference should stabilize
    tail = r["phase_diff"][-1000:]
    assert abs(tail.mean()) < 0.5
