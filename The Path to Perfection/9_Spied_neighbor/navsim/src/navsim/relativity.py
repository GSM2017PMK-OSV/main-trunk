"""Релятивистские поправки для GNSS-часов и Sagnac-эффект."""
import numpy as np
from .config import WGS84_A

C = 299792458.0
MU_EARTH = 3.986004418e14

# Гравитационное замедление на орбите GPS (высота 20200 км):
# Δt_grav = +45.7 мкс/сут, Δt_kin = -7.2 мкс/сут → итого +38.5 мкс/сут
RELATIVISTIC_OFFSET_S_PER_DAY = 38.5e-6

def gravitational_time_dilation(r_mag: float, t_sec: float) -> float:
    """Δt_grav = (GM/c²)(1/R_E - 1/r) · t — часы на орбите идут быстрее."""
    return (MU_EARTH / C**2) * (1.0 / WGS84_A - 1.0 / r_mag) * t_sec

def kinematic_time_dilation(v_mag: float, t_sec: float) -> float:
    """Δt_kin = -v²/(2c²) · t — часы движущегося идут медленнее."""
    return -0.5 * (v_mag**2 / C**2) * t_sec

def total_relativistic_correction(r_mag: float, v_mag: float,
                                  t_sec: float) -> float:
    """Полная поправка часов спутника относительно земных."""
    return gravitational_time_dilation(r_mag, t_sec) + kinematic_time_dilation(v_mag, t_sec)

def sagnac_correction(r_sat_ecef: np.ndarray, r_rx_ecef: np.ndarray) -> float:
    """Sagnac: вращение Земли за время распространения сигнала.
    Δρ = (Ω_E / c) · (x_s·y_r - y_s·x_r)
    """
    OMEGA_E = 7.292115e-5
    x_s, y_s = r_sat_ecef[0], r_sat_ecef[1]
    x_r, y_r = r_rx_ecef[0], r_rx_ecef[1]
    return (OMEGA_E / C) * (x_s * y_r - y_s * x_r)

def clock_bias_from_relativity(r_mag: float, v_mag: float,
                               t_sec: float) -> float:
    """Clock bias (в метрах) для компенсации в псевдодальности."""
    return C * total_relativistic_correction(r_mag, v_mag, t_sec)

def apply_relativity_to_pseudorange(rho: float,
                                    r_sat_ecef: np.ndarray,
                                    r_rx_ecef: np.ndarray,
                                    r_sat_mag: float,
                                    v_sat_mag: float,
                                    t_sec: float) -> float:
    """Скорректированная псевдодальность."""
    return (rho
            - sagnac_correction(r_sat_ecef, r_rx_ecef)
            - clock_bias_from_relativity(r_sat_mag, v_sat_mag, t_sec))
