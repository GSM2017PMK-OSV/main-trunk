"""Загрузка и работа с реальными данными спектров."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _load_csv(name):
    path = DATA_DIR / name
    if not path.exists():
        raise FileNotFoundError(
            f"Нет файла {path}. Сгенерируйте его или положите в data/."
        )
    return np.genfromtxt(path, delimiter=",", names=True)


def load_sun_spectrum():
    """Загружает спектр Солнца (λ в нм, B в Вт·м⁻²·нм⁻¹).

    Ожидаемые колонки: wavelength_nm, irradiance.
    """
    return _load_csv("sun_spectrum.csv")


def load_cmb_spectrum():
    """Загружает спектр CMB (частота в ГГц, интенсивность)."""
    return _load_csv("cmb_spectrum.csv")


def compare_with_planck(lam_nm, flux, T=5778.0):
    """Сравнивает данные с формулой Планка (нормировка по пику).

    Возвращает относительное отклонение в окрестности пика.
    """
    from . import planck
    lam_m = np.asarray(lam_nm) * 1e-9
    model = planck.B_lambda(lam_m, T)
    model_norm = model / np.max(model)
    data_norm = np.asarray(flux) / np.max(flux)
    return np.abs(data_norm - model_norm)


def generate_synthetic_sun():
    """Генерирует синтетический спектр Солнца (для тестов/демо)."""
    from . import planck
    lam_nm = np.linspace(200, 2000, 500)
    B = planck.B_lambda(lam_nm * 1e-9, 5778.0)
    return lam_nm, B
