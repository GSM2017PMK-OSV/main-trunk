"""[NEW] Minimal testable core (replaces the 9-variable model for inference).

One state: I (scaled inflammation, e.g. standardized CRP). Inputs: F (fiber, scaled),
A (Akkermansia relative abundance, 0..1). Time scale and I scale fixed to 1 (delta=1, K=1).

    dI/dt = alpha - beta*F*(1 + gamma*A) - I + kappa * I^2 / (1 + I^2)

Hypotheses encoded in parameters:
  H1  beta  > 0      fiber lowers inflammation
  H2  gamma > 0      effect of fiber is larger when Akkermansia is higher (interaction)
  H3  kappa > 2      self-reinforcing inflammation -> bistability/hysteresis (kappa>2 is the
                     necessary scale condition for two stable states in this form)
"""

import numpy as np
from scipy.optimize import least_squares


def simulate(theta, F0, F1, A, I0, t_switch=10.0, T=20.0, dt=0.05, n_obs=11):
    a, b, g, k = theta
    F0, F1, A, I = map(np.asarray, (F0, F1, A, I0))
    I = I.astype(float).copy()
    steps = int(T / dt)
    idx = np.round(np.linspace(0, T, n_obs) / dt).astype(int)
    traj = np.empty((steps + 1, I.size))
    traj[0] = I
    for n in range(steps):
        F = np.where(n * dt < t_switch, F0, F1)
        I = I + dt * (a - b * F * (1 + g * A) - I + k * I**2 / (1 + I**2))
        traj[n + 1] = I
    return traj[idx].T


def fit(Y, F0, F1, A, I0, starts=None, bounds=([0, 0, 0, 0], [2, 2, 5, 5])):
    starts = starts or [[0.2, 0.2, 0.5, 1.0], [0.5, 0.5, 1.5, 2.0], [0.3, 0.4, 0.8, 1.2]]
    best = None
    for s in starts:
        r = least_squares(lambda th: (simulate(th, F0, F1, A, I0) - Y).ravel(), s, bounds=bounds)
        if best is None or r.cost < best.cost:
            best = r
    J = best.jac
    s2 = 2 * best.cost / (Y.size - 4)
    cond = float(np.linalg.cond(J))
    se = np.sqrt(np.diag(np.linalg.pinv(J.T @ J) * s2))
    return best.x, se, cond
