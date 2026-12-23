import numpy as np
from thermal_radiation import radiative_transfer as rt


def test_sample_free_path_exponential():
    rng = np.random.default_rng(0)
    paths = np.array([rt.sample_free_path(1.0, 0.0, rng) for _ in range(10000)])
    assert np.isclose(np.mean(paths), 1.0, rtol=0.05)


def test_sample_direction_unit():
    rng = np.random.default_rng(1)
    dirs = rt.sample_direction_isotropic(rng, n=100)
    norms = np.linalg.norm(dirs, axis=1)
    assert np.allclose(norms, 1.0, rtol=1e-10)


def test_sample_planck_wavelength_positive():
    rng = np.random.default_rng(2)
    lam = rt.sample_planck_wavelength(5778.0, rng, n=1000)
    assert np.all(lam > 0)
    assert 1e-8 < np.mean(lam) < 1e-5


def test_run_mc_transfer_conservation():
    res = rt.run_mc_transfer(
        T_source=5778.0,
        n_photons=500,
        kappa=0.5,
        sigma=0.5,
        box_size=1.0,
    )
    assert res["n_escaped"] + res["n_absorbed"] <= 500
    assert res["n_escaped"] > 0
    assert res["mean_scatterings"] >= 0


def test_escape_fraction_positive():
    frac = rt.escape_fraction(n_photons=1000, kappa=0.5, sigma=0.5)
    assert 0.0 < frac < 1.0


def test_build_emergent_spectrum():
    centers, hist = rt.build_emergent_spectrum(n_photons=500, n_bins=20)
    assert len(centers) == 20
    assert np.sum(hist) > 0
