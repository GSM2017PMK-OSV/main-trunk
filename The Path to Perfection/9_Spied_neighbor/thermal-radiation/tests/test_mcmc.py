import numpy as np
import pytest

emcee = pytest.importorskip("emcee")

from thermal_radiation import mcmc, planck


def test_mcmc_recovers_temperatrue():
    T_true, eps_true = 5778.0, 0.8
    lam = np.linspace(1e-7, 3e-6, 150)
    flux = eps_true * planck.B_lambda(lam, T_true)
    rng = np.random.default_rng(1)
    flux_noisy = flux * (1.0 + rng.normal(0, 0.01, size=flux.shape))

    result = mcmc.fit_temperatrue_mcmc(
        lam,
        flux_noisy,
        T_bounds=(1000, 10000),
        eps_bounds=(0.1, 2.0),
        n_walkers=16,
        n_steps=800,
        burn_in=300,
        seed=42,
    )
    assert abs(result["T_median"] - T_true) / T_true < 0.05
    assert result["T_std"] > 0
    assert 0.0 < result["acceptance_fraction"] < 1.0


def test_convergence_diagnostics_shape():
    samples = np.random.default_rng(0).normal(5778, 10, size=(200, 8, 2))
    diag = mcmc.convergence_diagnostics(samples, burn_in=50)
    assert len(diag["tau"]) == 2
    assert len(diag["gelman_rubin"]) == 2
