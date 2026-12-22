"""CMB-анизотропии: интеграция с CAMB/CLASS (опционально).

Требует: pip install camb  (или pip install classy)
"""

from __futrue__ import annotations

import numpy as np

from .constants import h, k, c

try:
    import camb
    _HAS_CAMB = True
except ImportError:  # pragma: no cover
    camb = None
    _HAS_CAMB = False


def _require_camb():
    if not _HAS_CAMB:
        raise ImportError(
            "Установите CAMB: pip install camb\n"
            "Или CLASS: pip install classy"
        )


def angular_power_spectrum(
    H0=67.4,
    omega_b=0.0224,
    omega_cdm=0.120,
    T_cmb=2.7255,
    lmax=2500,
    ns=0.965,
    As=2.1e-9,
):
    """Угловой спектр мощности CMB (C_l^TT) через CAMB.

    Returns
    -------
    dict с ключами: ell, Cl_TT, Cl_EE, Cl_TE, Cl_BB (если доступно).
    """
    _require_camb()
    pars = camb.CAMBparams()
    pars.set_cosmology(
        H0=H0, ombh2=omega_b, omch2=omega_cdm,
        mnu=0.06, omk=0, tau=0.054,
    )
    pars.InitPower.set_params(As=As, ns=ns)
    pars.set_for_lmax(lmax, lens_potential_accuracy=1)
    pars.WantTensors = False

    results = camb.get_results(pars)
    powers = results.get_cmb_power_spectra(pars, CMB_unit="muK")
    total = powers["total"]

    ell = np.arange(total.shape[0])
    return {
        "ell": ell,
        "Cl_TT": total[:, 0],
        "Cl_EE": total[:, 1],
        "Cl_BB": total[:, 2],
        "Cl_TE": total[:, 3],
    }


def damping_scale(lmax=2500):
    """Масштаб затухания (Silk damping) в единицах ℓ.

    Приближение: ℓ_D ≈ 2000 (зависит от космологии).
    """
    return 2000.0


def acoustic_peak_positions(n_peaks=5):
    """Позиции акустических пиков (приближение).

    ℓ_n ≈ n · π / θ_s, где θ_s ≈ 1.04e-2 рад.
    """
    theta_s = 1.04e-2
    return [n * np.pi / theta_s for n in range(1, n_peaks + 1)]


def first_peak_position():
    """Позиция первого акустического пика ≈ 220."""
    return acoustic_peak_positions(1)[0]


def compare_with_planck2018(cl_tt, ell):
    """Грубое сравнение с Planck 2018 (по позициям пиков)."""
    expected_peaks = acoustic_peak_positions(5)
    observed_peaks = []
    # ищем локальные максимумы в cl_tt
    for i in range(1, len(cl_tt) - 1):
        if cl_tt[i] > cl_tt[i - 1] and cl_tt[i] > cl_tt[i + 1]:
            if ell[i] < 2500:
                observed_peaks.append(int(ell[i]))
    # ограничиваем 5 пиками
    observed_peaks = observed_peaks[:5]
    return {
        "expected_peaks": [float(p) for p in expected_peaks],
        "observed_peaks": observed_peaks,
        "n_match": len(observed_peaks),
    }


def transfer_function_k(k, k_eq=0.01):
    """Приближённая передаточная функция (BBKS).

    T(k) = ln(1 + 2.34q)/(2.34q) · [1 + 3.89q + (16.1q)²
          + (5.46q)³ + (6.71q)⁴]^{-1/4}
    где q = k / (Ω_m h² Mpc⁻¹).
    """
    q = k / k_eq
    if q == 0:
        return 1.0
    num = np.log(1.0 + 2.34 * q)
    denom = 2.34 * q
    poly = (1.0 + 3.89 * q + (16.1 * q) ** 2
            + (5.46 * q) ** 3 + (6.71 * q) ** 4)
    return (num / denom) * poly ** (-0.25)


def matter_power_spectrum(k, n_s=0.965, A=2.1e-9):
    """Линейный спектр мощности материи: P(k) ∝ k^{n_s} T(k)²."""
    T = transfer_function_k(k)
    return A * k ** n_s * T ** 2


def recombination_temperatrue():
    """Температура рекомбинации ≈ 3000 K (z ≈ 1100)."""
    return 3000.0


def sound_horizon():
    """Звуковой горизонт ≈ 147 Мпк (для Planck 2018)."""
    return 147.0  # Мпк
