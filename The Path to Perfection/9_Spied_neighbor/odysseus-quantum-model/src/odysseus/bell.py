"""Bell / CHSH computations for the Odysseus model."""

import numpy as np


def chsh_classical_bound() -> float:
    return 2.0


def chsh_quantum_bound() -> float:
    return 2.0 * np.sqrt(2.0)


def chsh_correlator(a: np.ndarray, b: np.ndarray, rho: np.ndarray) -> float:
    """CHSH for a two-qubit state rho and measurement vectors a, b."""
    rho = np.asarray(rho, dtype=complex)
    A0, A1 = a
    B0, B1 = b
    E = lambda X, Y: np.trace(rho @ (X + Y)).real
    return E(A0, B0) + E(A0, B1) + E(A1, B0) - E(A1, B1)


def _pauli_x() -> np.ndarray:
    return np.array([[0, 1], [1, 0]], dtype=complex)


def _pauli_z() -> np.ndarray:
    return np.array([[1, 0], [0, -1]], dtype=complex)


def _measurement(angle: float) -> np.ndarray:
    return np.cos(2 * angle) * _pauli_z() + np.sin(2 * angle) * _pauli_x()


def singlet_chsh() -> float:
    """CHSH for the singlet state with optimal angles."""
    rho = 0.5 * np.array(
        [[1, 0, 0, -1],
         [0, 0, 0, 0],
         [0, 0, 0, 0],
         [-1, 0, 0, 1]], dtype=complex,
    )
    a = [_measurement(0), _measurement(np.pi / 4)]
    b = [_measurement(np.pi / 8), _measurement(-np.pi / 8)]
    return abs(chsh_correlator(a, b, rho))
