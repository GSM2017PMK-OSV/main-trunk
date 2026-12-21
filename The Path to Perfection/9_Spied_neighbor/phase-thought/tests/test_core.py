import numpy as np
from phase_thought.core import PhaseModel, PhaseState


def test_euler_formula():
    for theta in [0, np.pi / 2, np.pi, 3 * np.pi / 2]:
        s = PhaseState(theta)
        assert np.isclose(s.z.real, np.cos(theta))
        assert np.isclose(s.z.imag, np.sin(theta))


def test_rotate():
    s = PhaseState(0.0).rotate(np.pi / 2)
    assert np.isclose(s.z.real, 0.0, atol=1e-9)
    assert np.isclose(s.z.imag, 1.0)


def test_prediction_is_rotation():
    model = PhaseModel(omega=0.3)
    pred = model.predict(PhaseState(1.0))
    assert np.isclose(pred.theta, 1.3)


def test_collapse_detection():
    assert PhaseModel(omega=0.0).is_collapsed()
    assert not PhaseModel(omega=0.1).is_collapsed()


def test_batch_prediction():
    model = PhaseModel(omega=0.5)
    thetas = np.array([0.0, 1.0, 2.0])
    assert np.allclose(model.predict_batch(thetas), thetas + 0.5)
