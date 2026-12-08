import numpy as np
from death_star.core.operators import hadamard, measure, oracle, qft


def test_hadamard_unitary():
    H = hadamard(3)
    assert np.allclose(H @ H.conj().T, np.eye(8))


def test_qft_unitary():
    Q = qft(3)
    assert np.allclose(Q @ Q.conj().T, np.eye(8))


def test_oracle_permutation():
    f = lambda x: x % 2
    U = oracle(f, n=2, m=1)
    assert np.allclose(U @ U.conj().T, np.eye(8))


def test_measure_distribution():
    psi = np.array([1, 1], dtype=complex) / np.sqrt(2)
    outs = measure(psi, shots=1000)
    assert set(outs) <= {0, 1}
