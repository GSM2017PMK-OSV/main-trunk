"""Перенос излучения с поляризацией (Stokes I, Q, U, V).

Упрощённая модель: рассеяние Рэлея + поглощение.
"""

import numpy as np


def stokes_vector(I=1.0, Q=0.0, U=0.0, V=0.0):
    """Возвращает вектор Стокса [I, Q, U, V]."""
    return np.array([I, Q, U, V], dtype=float)


def rayleigh_scattering_matrix(theta):
    """Матрица рассеяния Рэлея для угла θ.

    Возвращает 4×4 матрицу Мюллера.
    """
    c = np.cos(theta)
    s2 = np.sin(theta) ** 2
    return 0.5 * np.array(
        [
            [1 + c**2, s2, 0, 0],
            [s2, 1 + c**2, 0, 0],
            [0, 0, 2 * c, 0],
            [0, 0, 0, 2 * c],
        ]
    )


def degree_of_polarization(S):
    """Степень поляризации P = sqrt(Q² + U² + V²)/I."""
    I, Q, U, V = S
    if I == 0:
        return 0.0
    return float(np.sqrt(Q**2 + U**2 + V**2) / I)


def linear_polarization_angle(S):
    """Угол линейной поляризации χ = 0.5 atan2(U, Q)."""
    _, Q, U, _ = S
    return 0.5 * np.arctan2(U, Q)


def circular_polarization_fraction(S):
    """Доля циркулярной поляризации: V/I."""
    I, _, _, V = S
    if I == 0:
        return 0.0
    return float(V / I)


def rotate_stokes(S, angle):
    """Поворот вектора Стокса на угол angle (рад)."""
    _, Q, U, V = S
    c2 = np.cos(2 * angle)
    s2 = np.sin(2 * angle)
    Q_new = Q * c2 + U * s2
    U_new = -Q * s2 + U * c2
    return np.array([S[0], Q_new, U_new, V], dtype=float)


def scattering_update(S, theta):
    """Обновление вектора Стокса при рассеянии на угол θ."""
    M = rayleigh_scattering_matrix(theta)
    return M @ S


def run_polarized_transfer(
    T_source=5778.0,
    n_photons=1000,
    n_steps=100,
    kappa=0.5,
    sigma=0.5,
    box_size=1.0,
    seed=42,
):
    """Monte Carlo с поляризацией.

    Каждый фотон несёт вектор Стокса [I, Q, U, V].
    При рассеянии применяется матрица Мюллера.
    """
    rng = np.random.default_rng(seed)
    n = n_photons
    positions = rng.uniform(0.0, box_size, size=(n, 3))
    directions = _sample_directions(rng, n)

    # начальная поляризация: неполяризованное (Q=U=V=0)
    stokes = np.zeros((n, 4))
    stokes[:, 0] = 1.0

    absorbed = np.zeros(n, dtype=bool)
    escaped = np.zeros(n, dtype=bool)

    for _ in range(n_steps):
        active = (~absorbed) & (~escaped)
        if not np.any(active):
            break
        idx = np.where(active)[0]
        total = kappa + sigma
        free = -np.log(np.clip(rng.random(len(idx)), 1e-12, None)) / total
        positions[idx] += directions[idx] * free[:, None]

        out = np.any(
            (positions[idx] < 0) | (positions[idx] > box_size),
            axis=1,
        )
        escaped[idx[out]] = True
        rem = idx[~out]
        if len(rem) == 0:
            continue

        # поглощение или рассеяние
        p_abs = kappa / total
        rand = rng.random(len(rem))
        abs_mask = rand < p_abs
        absorbed[rem[abs_mask]] = True
        scat = rem[~abs_mask]
        if len(scat) == 0:
            continue

        # новое направление и угол рассеяния
        new_dirs = _sample_directions(rng, len(scat))
        cos_theta = np.sum(directions[scat] * new_dirs, axis=1)
        for i, ct in enumerate(cos_theta):
            theta = np.arccos(np.clip(ct, -1, 1))
            stokes[scat[i]] = scattering_update(stokes[scat[i]], theta)
        directions[scat] = new_dirs

    return {
        "stokes": stokes,
        "escaped": escaped,
        "absorbed": absorbed,
        "n_escaped": int(np.sum(escaped)),
        "n_absorbed": int(np.sum(absorbed)),
    }


def _sample_directions(rng, n):
    cos_theta = rng.uniform(-1.0, 1.0, size=n)
    sin_theta = np.sqrt(1.0 - cos_theta**2)
    phi = rng.uniform(0, 2 * np.pi, size=n)
    return np.column_stack(
        [
            sin_theta * np.cos(phi),
            sin_theta * np.sin(phi),
            cos_theta,
        ]
    )


def mean_polarization(res):
    """Средняя степень поляризации вылетевших фотонов."""
    escaped = res["escaped"]
    if not np.any(escaped):
        return {"I": 0.0, "P": 0.0, "angle": 0.0, "V_frac": 0.0}
    S = res["stokes"][escaped]
    I = np.mean(S[:, 0])
    Q = np.mean(S[:, 1])
    U = np.mean(S[:, 2])
    V = np.mean(S[:, 3])
    mean_S = np.array([I, Q, U, V])
    return {
        "I": float(I),
        "P": degree_of_polarization(mean_S),
        "angle": linear_polarization_angle(mean_S),
        "V_frac": circular_polarization_fraction(mean_S),
    }
