"""Multi-GNSS: дальности, DOP, RTK на орбите."""

import numpy as np

from .config import WGS84_A
from .ephemeris import constellation_positions
from .orbit import OMEGA_EARTH

C_LIGHT = 299792458.0


def eci_to_ecef(r_eci: np.ndarray, t: float) -> np.ndarray:
    """Вращение ECI → ECEF на момент t."""
    theta = OMEGA_EARTH * t
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    return R @ r_eci


def geometric_range(r_sat_ecef: np.ndarray, r_rx_ecef: np.ndarray) -> float:
    return float(np.linalg.norm(r_sat_ecef - r_rx_ecef))


def pseudorange(
    r_sat_ecef: np.ndarray,
    r_rx_ecef: np.ndarray,
    c_dt_rx: float,
    iono_delay: float = 0.0,
    tropo_delay: float = 0.0,
    multipath: float = 0.0,
) -> float:
    """Псевдодальность: ρ = ||r_s - r_r|| + c·δt + ионо + тропо + шум."""
    return geometric_range(r_sat_ecef, r_rx_ecef) + c_dt_rx + iono_delay + tropo_delay + multipath


def iono_delay_klobuchar(r_rx_ecef: np.ndarray, t: float, r_sat_ecef: np.ndarray) -> float:
    """Упрощённая ионосферная задержка (Klobuchar-lite)."""
    # На орбите (высота > 700 км) ионосферная задержка ~0;
    # в верхней атмосфере — до 10 м на L1.
    alt = np.linalg.norm(r_rx_ecef) - WGS84_A
    if alt > 1000e3:
        return 0.0
    elevation = np.clip(
        (
            np.dot(r_sat_ecef - r_rx_ecef, r_rx_ecef)
            / (np.linalg.norm(r_sat_ecef - r_rx_ecef) * np.linalg.norm(r_rx_ecef))
        ),
        -1,
        1,
    )
    return 5.0 / max(elevation, 0.1)  # метры


def tropo_delay_saastamoinen(elevation_rad: float) -> float:
    """Тропосферная задержка (упрощённо Saastamoinen)."""
    return 2.3 / np.sin(elevation_rad) if elevation_rad > 0 else 0.0


def dop_matrix(r_rx_ecef: np.ndarray, sats_ecef: np.ndarray) -> np.ndarray:
    """Матрица геометрии H (n_sats, 4): [los_x, los_y, los_z, 1]."""
    H = np.zeros((len(sats_ecef), 4))
    for i, r_s in enumerate(sats_ecef):
        d = r_s - r_rx_ecef
        rho = np.linalg.norm(d)
        H[i, 0:3] = -d / rho
        H[i, 3] = 1.0
    return H


def dilution_of_precision(H: np.ndarray) -> dict:
    """DOP: GDOP, PDOP, HDOP, VDOP, TDOP."""
    Q = np.linalg.inv(H.T @ H)
    return dict(
        GDOP=float(np.sqrt(np.trace(Q))),
        PDOP=float(np.sqrt(np.trace(Q[0:3, 0:3]))),
        HDOP=float(np.sqrt(Q[0, 0] + Q[1, 1])),
        VDOP=float(np.sqrt(Q[2, 2])),
        TDOP=float(np.sqrt(Q[3, 3])),
    )


class SpaceGNSS:
    """Приёмник на орбите: multi-GNSS."""

    def __init__(self, constellations: list[str], sigma_code: float = 0.3, rng: np.random.Generator | None = None):
        self.constellations = constellations
        self.sigma_code = sigma_code
        self.rng = rng or np.random.default_rng(0)

    def measure(
        self, r_rx_eci: np.ndarray, t: float, c_dt_rx: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Возвращает (псевдодальности, матрица H, координаты спутников)."""
        sats = []
        for name in self.constellations:
            sats.append(constellation_positions(name, t))
        sats_eci = np.vstack(sats)
        # видимость: только спутники ниже приёмника по радиусу (для LEO)
        r_rx_mag = np.linalg.norm(r_rx_eci)
        sats_eci = sats_eci[np.linalg.norm(sats_eci, axis=1) > r_rx_mag - 1e6]
        # переводим в ECEF
        sats_ecef = np.array([eci_to_ecef(r, t) for r in sats_eci])
        r_rx_ecef = eci_to_ecef(r_rx_eci, t)
        rhos = np.array(
            [
                pseudorange(
                    r_s,
                    r_rx_ecef,
                    c_dt_rx,
                    iono_delay_klobuchar(r_rx_ecef, t, r_s),
                    tropo_delay_saastamoinen(np.pi / 4),
                    self.sigma_code * self.rng.standard_normal(),
                )
                for r_s in sats_ecef
            ]
        )
        H = dop_matrix(r_rx_ecef, sats_ecef)
        return rhos, H, sats_ecef

    def solve_position(self, rhos: np.ndarray, H: np.ndarray, r_rx_ecef: np.ndarray, iters: int = 5) -> np.ndarray:
        """Итеративный least-squares: r_rx + c·dt_rx."""
        x = np.concatenate([r_rx_ecef, [0.0]])
        for _ in range(iters):
            dx = np.linalg.lstsq(H, rhos, rcond=None)[0]
            x += dx
            # H пересчитывается в вызывающем коде при желании
        return x[0:3]
