"""Сила и момент Лоренца, действующие на плазменный шнур."""

import numpy as np
from dataclasses import dataclass


@dataclass
class LorentzForce:
    """Результат расчёта силы Лоренца."""
    F_total: np.ndarray       # полная сила (3D)
    F_azimuthal: float        # азимутальная компонента
    M_z: float                # момент относительно оси z


def azimuthal_force_density(J_r, J_z, B_r, B_z):
    """Азимутальная компонента плотности силы Лоренца (J × B)_phi.

    В цилиндрических координатах при осевой симметрии:
        f_phi = J_z * B_r - J_r * B_z
    """
    return J_z * B_r - J_r * B_z


def lorentz_force_on_curve(curve_points, current, field, n_samples=200):
    """Полная сила Лоренца на кривую (дугу) с током I в поле B.

    Parameters
    ----------
    curve_points : callable or (N,3) array
        Параметризация кривой r(t), t∈[0,1] в декартовых координатах,
        либо массив точек (N,3).
    current : float
        Ток, А.
    field : MagneticField or callable
        Поле B(r) в декартовых координатах.
    n_samples : int
        Число точек дискретизации.

    Returns
    -------
    LorentzForce
    """
    if callable(curve_points):
        t = np.linspace(0, 1, n_samples)
        P = np.array([curve_points(ti) for ti in t])
    else:
        P = np.asarray(curve_points, dtype=float)
        t = np.linspace(0, 1, len(P))

    dP = np.gradient(P, axis=0)
    # поле в каждой точке (в декартовых координатах)
    B_cart = np.array([field(*p) for p in P])  # ожидаем (Bx,By,Bz)

    # dF = I * dl × B
    dF = current * np.cross(dP, B_cart)
    F_total = np.sum(dF, axis=0) * (t[1] - t[0]) * n_samples / (len(P))

    # азимутальная компонента и момент
    r_xy = P[:, :2]
    phi_vec = np.array([[-r_xy[i, 1], r_xy[i, 0], 0] for i in range(len(P))])
    phi_hat = phi_vec / np.maximum(np.linalg.norm(phi_vec, axis=1, keepdims=True), 1e-18)
    F_az = np.sum(dF * phi_hat) * (t[1] - t[0]) * n_samples / len(P)
    M_z = np.sum(P[:, 0] * dF[:, 1] - P[:, 1] * dF[:, 0]) * (t[1] - t[0]) * n_samples / len(P)

    return LorentzForce(F_total=F_total, F_azimuthal=float(F_az), M_z=float(M_z))
