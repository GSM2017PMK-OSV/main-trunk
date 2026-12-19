import numpy as np

from thermal_radiation import lattice


def test_sample_photon_numbers_shape():
    counts = lattice.sample_photon_numbers(1e12, 300.0, size=1000)
    assert len(counts) == 1000
    assert np.all(counts >= 0)


def test_check_bunching():
    res = lattice.check_bunching(1e12, 300.0, size=20000, seed=42)
    # Эмпирическая g² должна быть близка к 2 + 1/n̄
    assert abs(res["g2_empirical"] - res["g2_theory"]) < 0.3


def test_two_photon_coincidence_shape():
    a = np.random.poisson(10, 1000)
    b = a + np.random.poisson(5, 1000)
    corr = lattice.two_photon_coincidence(a, b)
    assert corr > 1.0  # корреляция


def test_thermal_state_density_matrix():
    rho = lattice.thermal_state_density_matrix(1.0, n_max=20)
    assert np.isclose(np.trace(rho), 1.0, atol=1e-10)
    assert np.all(np.diag(rho) >= 0)


def test_purity_decreases_with_nbar():
    assert lattice.purity(0.1) > lattice.purity(1.0) > lattice.purity(10.0)


def test_von_neumann_entropy():
    S1 = lattice.von_neumann_entropy(0.1)
    S2 = lattice.von_neumann_entropy(1.0)
    assert S2 > S1
