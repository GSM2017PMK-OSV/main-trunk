"""Вертикальная динамика удара и опоры.

Уравнения — ДУБЛИКАТ (сессия), раздел «Единая модель», блоки 1–2:
  m1 y1'' = F_g - F_leg - m1 g
  m2 y2'' = F_leg - m2 g
  F_s = k_s d + k3 d^3 + c_s d'   (d = -y1 >= 0)
  F_leg = (k_t + kappa a) dL + c_t dL'   (dL = y1 - y2)
  tau_a a' = a_target - a,  a_target = a0 - beta (k_s/k_ref - 1)
Реализация (RK4, обработка контакта, метрики) — НОВОЕ.
"""

from dataclasses import dataclass

import numpy as np

from .params import Params


@dataclass
class Result:
    t: np.ndarray
    y1: np.ndarray
    v1: np.ndarray
    y2: np.ndarray
    v2: np.ndarray
    a: np.ndarray
    Fg: np.ndarray  # сила реакции опоры
    Fleg: np.ndarray
    dL: np.ndarray  # сжатие ноги
    ds: np.ndarray  # сжатие подошвы
    vs: np.ndarray
    params: Params

    @property
    def contact_time(self) -> float:
        return float(self.t[-1])


def _forces(p: Params, y1, v1, y2, v2, a):
    ds = -y1
    vs = -v1
    if ds > 0.0:
        Fs = p.k_s * ds + p.k_s3 * ds**3 + p.c_s * vs
        Fs = max(Fs, 0.0)
    else:
        Fs = 0.0
    dL = y1 - y2
    vL = v1 - v2
    Fl = max((p.k_t + p.kappa * a) * dL + p.c_t * vL, 0.0)
    return Fs, Fl, ds, vs, dL


def _a_target(p: Params) -> float:
    return float(np.clip(p.a0 - p.beta * (p.k_s / p.k_s_ref - 1.0), 0.0, 1.0))


def _rhs(p: Params, s, a_t):
    y1, v1, y2, v2, a = s
    Fs, Fl, *_ = _forces(p, y1, v1, y2, v2, a)
    return np.array(
        [
            v1,
            (Fs - Fl) / p.m1 - p.g,
            v2,
            Fl / p.m2 - p.g,
            (a_t - a) / p.tau_a,
        ]
    )


def simulate(p: Params) -> Result:
    p.validate()
    a_t = _a_target(p)
    s = np.array([0.0, -p.v0, 0.0, -p.v0, p.a0])
    n_max = int(p.t_max / p.dt) + 1
    rows = []
    t = 0.0
    for i in range(n_max):
        Fs, Fl, ds, vs, dL = _forces(p, s[0], s[1], s[2], s[3], s[4])
        rows.append((t, *s, Fs, Fl, dL, ds, vs))
        if i > 5 and s[0] >= 0.0 and Fs == 0.0:
            break
        k1 = _rhs(p, s, a_t)
        k2 = _rhs(p, s + 0.5 * p.dt * k1, a_t)
        k3 = _rhs(p, s + 0.5 * p.dt * k2, a_t)
        k4 = _rhs(p, s + p.dt * k3, a_t)
        s = s + p.dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += p.dt
    A = np.array(rows)
    return Result(
        t=A[:, 0],
        y1=A[:, 1],
        v1=A[:, 2],
        y2=A[:, 3],
        v2=A[:, 4],
        a=A[:, 5],
        Fg=A[:, 6],
        Fleg=A[:, 7],
        dL=A[:, 8],
        ds=A[:, 9],
        vs=A[:, 10],
        params=p,
    )
