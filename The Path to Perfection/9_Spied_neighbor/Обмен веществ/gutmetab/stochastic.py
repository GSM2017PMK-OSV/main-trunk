"""[NEW] Minimal noisy extension (Euler-Maruyama). Not part of the session's results.

Adds additive noise on inflammation and cortisol to estimate how often the system
leaves the healthy state. Illustrative only; noise levels are arbitrary.
"""

import numpy as np

from .model import Params, rhs


def simulate(x0, F, T, Ab=0.0, p: Params = Params(), sigma=0.05, dt=0.05, steps=4000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.array(x0, float)
    traj = np.empty((steps, 5))
    for k in range(steps):
        d = np.array(rhs(0, x, F, T, Ab, p))
        noise = np.zeros(5)
        noise[1:3] = rng.normal(0, sigma * np.sqrt(dt), 2)
        x = np.clip(x + d * dt + noise, 0, None)
        traj[k] = x
    return traj


def collapse_fraction(x0, F, T, n=20, **kw):
    """Fraction of noisy runs whose final inflammation exceeds 1."""
    return float(np.mean([simulate(x0, F, T, seed=s, **kw)[-1, 1] > 1 for s in range(n)]))
