import numpy as np
from smam import neuro


def test_phi_activation_range():
    z = np.linspace(-10, 10, 100)
    y = neuro.phi_activation(z)
    assert np.all(y >= 0) and np.all(y <= 1)


def test_neural_simulation_shape():
    out = neuro.simulate_neural(200, 0.01, lambda t: 1.0 if t > 0.5 else 0.0)
    assert out["E"].shape == (200,)
    assert out["E"].min() >= 0
    assert out["E"].max() <= 1


def test_recognition_time_responds():
    t = np.linspace(0, 1, 100)
    E = np.minimum(t, 1.0)
    rt = neuro.recognition_time(E, t, threshold=0.5)
    assert 0.4 < rt < 0.6


def test_not_in_time_condition():
    assert neuro.not_in_time_condition(0.1, 0.2, 1e-4) is True
    assert neuro.not_in_time_condition(0.1, 0.2, 10.0) is False
