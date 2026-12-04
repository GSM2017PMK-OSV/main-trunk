import numpy as np

from src.emulator import QuantumRubik


def test_initialization():
    env = QuantumRubik(n_qubits=2)
    assert env.dim == 4
    assert np.isclose(np.linalg.norm(env.state), 1.0)


def test_apply_gate():
    env = QuantumRubik(n_qubits=1)
    X = np.array([[0, 1], [1, 0]])
    env.apply_gate(X)
    # После X состояние должно стать |1>
    assert np.allclose(env.state, np.array([0, 1]))
