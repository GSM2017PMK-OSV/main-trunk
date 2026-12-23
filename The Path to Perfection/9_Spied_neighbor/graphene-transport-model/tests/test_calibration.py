import numpy as np

from src.calibration import fit_tau, load_csv
from src.conductivity import sigma_graphene


def test_load_sample():
    EF, tau, sigma = load_csv("data/sample_conductivity.csv")
    assert len(EF) == len(sigma) > 0


def test_fit_tau_recovers_order():
    EF, tau, sigma = load_csv("data/sample_conductivity.csv")
    tau_fit = fit_tau(EF, sigma)
    assert 1e-15 < tau_fit < 1e-11
    pred = np.array([sigma_graphene(ef, tau_fit) for ef in EF])
    assert np.mean(np.abs(pred - sigma)) < 5 * np.mean(np.abs(sigma))
