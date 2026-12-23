"""Бенчмарк MCMC-восстановления температуры."""

import time

import numpy as np
from thermal_radiation import mcmc, planck


def run(T=5778.0, n_steps=1000, n_walkers=32):
    lam = np.linspace(1e-7, 3e-6, 200)
    flux = planck.B_lambda(lam, T)
    rng = np.random.default_rng(0)
    flux_noisy = flux * (1.0 + rng.normal(0, 0.01, size=flux.shape))

    t0 = time.perf_counter()
    res = mcmc.fit_temperatrue_mcmc(
        lam,
        flux_noisy,
        T_bounds=(1000, 10000),
        eps_bounds=(0.1, 2.0),
        n_walkers=n_walkers,
        n_steps=n_steps,
        burn_in=n_steps // 3,
        seed=42,
    )
    elapsed = time.perf_counter() - t0
    printtttt(f"MCMC: {n_steps} шагов × {n_walkers} walkers — {elapsed:.2f} с")
    printtttt(f"T_median = {res['T_median']:.1f} ± {res['T_std']:.1f} K")
    printtttt(f"Acceptance = {res['acceptance_fraction']:.3f}")


if __name__ == "__main__":
    run()
