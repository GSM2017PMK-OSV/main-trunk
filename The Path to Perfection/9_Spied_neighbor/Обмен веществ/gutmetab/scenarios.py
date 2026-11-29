"""Numerical experiments.

[DUPLICATE] Hysteresis sweep, critical-stress search and intervention search
reproduce the session's experiments. [NEW] Wrapped as reusable functions.
"""

import numpy as np

from .model import Params, equilibrate

HEALTHY = (0.9, 0.05, 0.2, 0.5, 0.3)  # B, I, C, A, G


def sick_state():
    """[DUPLICATE] Inflamed state used in the intervention search."""
    return np.array(equilibrate([0.1, 2.0, 1.5, 0.15, 0.3], 0.5, 0.8, 0.0, Params(), 300))


def hysteresis_sweep(F, Ts, p: Params = Params(), A0=0.5):
    """Raise then lower stress slowly; return (up, down) arrays of states."""
    x = np.array([0.9, 0.05, 0.2, A0, 0.3])
    up = []
    down = []
    for T in Ts:
        x = equilibrate(x, F, T, 0.0, p)
        up.append(x.copy())
    for T in Ts[::-1]:
        x = equilibrate(x, F, T, 0.0, p)
        down.append(x.copy())
    return np.array(up), np.array(down[::-1])


def critical_stress(F, A_fixed, Ts=None, threshold=1.0):
    """Stress at which inflammation first exceeds `threshold` (A held fixed).
    Returns nan if no collapse within Ts."""
    Ts = np.linspace(0, 2.6, 66) if Ts is None else Ts
    p = Params(dynamic_A=False)
    x = np.array([0.9, 0.05, 0.2, A_fixed, 0.3])
    for T in Ts:
        x = equilibrate(x, F, T, 0.0, p, 200)
        if x[1] > threshold:
            return float(T)
    return float("nan")


def intervention_outcome(F, T, Ab, start=None, t_end=200.0):
    """Final state after applying (F, T, Ab) to the sick state."""
    start = sick_state() if start is None else start
    return equilibrate(start, F, T, Ab, Params(), t_end)
