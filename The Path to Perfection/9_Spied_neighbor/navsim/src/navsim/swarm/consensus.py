"""Консенсус для роя."""
import numpy as np

def consensus_mean(values: list[np.ndarray],
                   neighbors: list[list[int]],
                   eps: float, iters: int) -> list[np.ndarray]:
    """Дискретный средний консенсус по векторам состояния."""
    v = [x.copy() for x in values]
    for _ in range(iters):
        new_v = []
        for i, xi in enumerate(v):
            s = np.zeros_like(xi)
            for j in neighbors[i]:
                s += v[j] - xi
            new_v.append(xi + eps * s)
        v = new_v
    return v

def consensus_ekf(agents: list, iters: int = 3):
    """Консенсус по (x, P) агентов."""
    xs = [a.ekf.x.copy() for a in agents]
    Ps = [a.ekf.P.copy() for a in agents]
    neigh = [a.neighbors for a in agents]
    xs = consensus_mean(xs, neigh, eps=0.2, iters=iters)
    for a, x in zip(agents, xs):
        a.ekf.x = x
    # Простая ковариационная консенсуса
    for _ in range(iters):
        new_Ps = []
        for i, Pi in enumerate(Ps):
            s = np.zeros_like(Pi)
            for j in neigh[i]:
                s += Ps[j] - Pi
            new_Ps.append(Pi + 0.2 * s)
        Ps = new_Ps
    for a, P in zip(agents, Ps):
        a.ekf.P = P
