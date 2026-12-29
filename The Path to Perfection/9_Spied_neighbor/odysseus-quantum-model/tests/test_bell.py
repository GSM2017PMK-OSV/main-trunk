import numpy as np
from odysseus.bell import (
    chsh_classical_bound,
    chsh_quantum_bound,
    singlet_chsh,
)


def test_classical_bound():
    assert chsh_classical_bound() == 2.0


def test_quantum_bound():
    assert np.isclose(chsh_quantum_bound(), 2 * np.sqrt(2))


def test_singlet_violates_classical():
    value = singlet_chsh()
    assert value > chsh_classical_bound()
    assert np.isclose(value, chsh_quantum_bound(), atol=1e-6)
