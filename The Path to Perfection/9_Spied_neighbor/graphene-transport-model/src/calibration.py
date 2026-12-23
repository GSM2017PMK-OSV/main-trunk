"""Калибровка tau и EF по экспериментальным данным."""

import csv

import numpy as np
from scipy.optimize import least_squares

from .conductivity import sigma_graphene

E_CHARGE = 1.602176634e-19


def load_csv(path: str):
    EF_list, tau_list, sigma_list = [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            EF_list.append(float(row["EF_eV"]) * E_CHARGE)
            tau_list.append(float(row["tau_s"]))
            sigma_list.append(float(row["sigma_S"]))
    return np.array(EF_list), np.array(tau_list), np.array(sigma_list)


def fit_tau(EF: np.ndarray, sigma_obs: np.ndarray, tau_bounds=(1e-15, 1e-11)) -> float:
    """Подбор tau при известном EF."""

    def residual(x):
        tau = x[0]
        pred = np.array([sigma_graphene(ef, tau) for ef in EF])
        return (pred - sigma_obs) / (np.abs(sigma_obs) + 1e-12)

    res = least_squares(residual, x0=[1e-13], bounds=tau_bounds)
    return float(res.x[0])


def fit_tau_EF(EF_obs, tau_obs, sigma_obs, bounds_tau=(1e-15, 1e-11), bounds_EF=(0.01 * E_CHARGE, 0.5 * E_CHARGE)):
    """Совместный подбор масштаба EF и tau."""

    def residual(x):
        ef_scale, tau = x
        pred = np.array([sigma_graphene(ef * ef_scale, tau) for ef in EF_obs])
        return (pred - sigma_obs) / (np.abs(sigma_obs) + 1e-12)

    res = least_squares(
        residual,
        x0=[1.0, 1e-13],
        bounds=(
            [bounds_EF[0] / max(EF_obs.mean(), 1e-30), bounds_tau[0]],
            [bounds_EF[1] / max(EF_obs.mean(), 1e-30), bounds_tau[1]],
        ),
    )
    return float(res.x[0]), float(res.x[1])
