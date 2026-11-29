"""Core ODE model.

[DUPLICATE] Equations and coefficients are taken unchanged from the chat session.
[NEW] Packaging into a dataclass and function API.

State (dimensionless): B barrier, I inflammation, C cortisol, A Akkermansia, G GLP-1.
Inputs: F fiber, T stress, Ab constant Akkermansia influx (only if dynamic_A).
All coefficients are illustrative and NOT fitted to data.
"""

from dataclasses import dataclass

from scipy.integrate import solve_ivp

STATE_NAMES = ("B", "I", "C", "A", "G")


@dataclass(frozen=True)
class Params:
    dynamic_A: bool = True  # False -> A stays fixed at its initial value
    kB_F: float = 0.8
    kB_A: float = 0.5
    kB_loss: float = 0.6
    kI_in: float = 0.5
    kI_self: float = 1.6
    I_half: float = 0.5
    kC_I: float = 0.6
    kA_grow: float = 0.5
    kA_loss: float = 0.4


def rhs(t, x, F, T, Ab=0.0, p: Params = Params()):
    B, I, C, A, G = x
    dA = (p.kA_grow * (0.3 + 0.7 * B) * (1 - A) - p.kA_loss * A * (1 + I) + Ab) if p.dynamic_A else 0.0
    dG = 0.5 * (0.6 * F + 0.5 * A) - 0.5 * G
    dB = p.kB_F * F * (1 - B) + p.kB_A * A * (1 - B) - p.kB_loss * B * (I + 0.5 * C)
    dI = p.kI_in * (1 - B) + p.kI_self * I**3 / (p.I_half**3 + I**3) - I * (1 + 0.5 * G)
    dC = T + p.kC_I * I - C
    return [dB, dI, dC, dA, dG]


def equilibrate(x0, F, T, Ab=0.0, p: Params = Params(), t_end=300.0):
    """Integrate to (approximate) steady state and return the final state."""
    sol = solve_ivp(rhs, [0, t_end], x0, args=(F, T, Ab, p), rtol=1e-8, atol=1e-10)
    return sol.y[:, -1]
