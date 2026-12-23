"""Орбитальная механика: Кеплер, J2, переходные орбиты."""

import numpy as np

from .config import WGS84_A

MU_EARTH = 3.986004418e14  # м³/с²
J2 = 1.08262668e-3
R_EARTH = WGS84_A
OMEGA_EARTH = 7.292115e-5


def kepler_to_rv(a: float, e: float, i: float, raan: float, argp: float, nu: float) -> tuple[np.ndarray, np.ndarray]:
    """Кеплеровы элементы → (r, v) в ECI."""
    p = a * (1 - e**2)
    r_mag = p / (1 + e * np.cos(nu))
    r_pf = np.array([r_mag * np.cos(nu), r_mag * np.sin(nu), 0.0])
    v_pf = np.sqrt(MU_EARTH / p) * np.array([-np.sin(nu), e + np.cos(nu), 0.0])

    cO, sO = np.cos(raan), np.sin(raan)
    ci, si = np.cos(i), np.sin(i)
    cw, sw = np.cos(argp), np.sin(argp)
    R = np.array(
        [
            [cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
            [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
            [sw * si, cw * si, ci],
        ]
    )
    return R @ r_pf, R @ v_pf


def rv_to_kepler(r: np.ndarray, v: np.ndarray) -> dict:
    """(r, v) ECI → Кеплеровы элементы."""
    r_mag = np.linalg.norm(r)
    v_mag = np.linalg.norm(v)
    h = np.cross(r, v)
    h_mag = np.linalg.norm(h)
    n = np.cross(np.array([0, 0, 1.0]), h)
    n_mag = np.linalg.norm(n)
    e_vec = ((v_mag**2 - MU_EARTH / r_mag) * r - np.dot(r, v) * v) / MU_EARTH
    e = np.linalg.norm(e_vec)
    energy = v_mag**2 / 2 - MU_EARTH / r_mag
    a = -MU_EARTH / (2 * energy) if energy < 0 else np.inf
    i = np.arccos(np.clip(h[2] / h_mag, -1, 1))
    raan = np.arctan2(n[1], n[0]) if n_mag > 1e-9 else 0.0
    argp = np.arccos(np.clip(np.dot(n, e_vec) / (n_mag * e), -1, 1)) if n_mag > 1e-9 and e > 1e-9 else 0.0
    if e_vec[2] < 0:
        argp = 2 * np.pi - argp
    nu = np.arccos(np.clip(np.dot(e_vec, r) / (e * r_mag), -1, 1)) if e > 1e-9 else 0.0
    if np.dot(r, v) < 0:
        nu = 2 * np.pi - nu
    return dict(a=a, e=e, i=i, raan=raan, argp=argp, nu=nu)


def propagate_kepler(r0: np.ndarray, v0: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Двухтельный прогноз на dt (простая универсальная переменная)."""
    el = rv_to_kepler(r0, v0)
    if not np.isfinite(el["a"]) or el["a"] <= 0:
        # гипербола/парабола — линейная аппроксимация
        return r0 + v0 * dt, v0
    n = np.sqrt(MU_EARTH / el["a"] ** 3)
    nu_new = el["nu"] + n * dt
    return kepler_to_rv(el["a"], el["e"], el["i"], el["raan"], el["argp"], nu_new)


def j2_acceleration(r: np.ndarray) -> np.ndarray:
    """Возмущение от J2."""
    r_mag = np.linalg.norm(r)
    z = r[2]
    factor = -1.5 * J2 * MU_EARTH * R_EARTH**2 / r_mag**5
    return factor * np.array(
        [
            r[0] * (1 - 5 * z**2 / r_mag**2),
            r[1] * (1 - 5 * z**2 / r_mag**2),
            r[2] * (3 - 5 * z**2 / r_mag**2),
        ]
    )


def propagate_j2(r0: np.ndarray, v0: np.ndarray, dt: float, substeps: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """RK4 с J2."""
    h = dt / substeps
    r, v = r0.copy(), v0.copy()

    def deriv(rr, vv):
        a = -MU_EARTH * rr / np.linalg.norm(rr) ** 3 + j2_acceleration(rr)
        return vv, a

    for _ in range(substeps):
        k1r, k1v = deriv(r, v)
        k2r, k2v = deriv(r + 0.5 * h * k1r, v + 0.5 * h * k1v)
        k3r, k3v = deriv(r + 0.5 * h * k2r, v + 0.5 * h * k2v)
        k4r, k4v = deriv(r + h * k3r, v + h * k3v)
        r = r + h / 6 * (k1r + 2 * k2r + 2 * k3r + k4r)
        v = v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    return r, v


def hohmann_delta_v(r1: float, r2: float) -> tuple[float, float]:
    """Два импульса Гомана (LEO→GEO и т.п.)."""
    v1 = np.sqrt(MU_EARTH / r1)
    v2 = np.sqrt(MU_EARTH / r2)
    a_t = 0.5 * (r1 + r2)
    v_p = np.sqrt(MU_EARTH * (2 / r1 - 1 / a_t))
    v_a = np.sqrt(MU_EARTH * (2 / r2 - 1 / a_t))
    return abs(v_p - v1), abs(v2 - v_a)
