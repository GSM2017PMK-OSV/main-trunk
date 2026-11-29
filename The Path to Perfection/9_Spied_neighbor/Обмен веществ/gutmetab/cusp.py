"""[DUPLICATE] Cusp normal form used in the session's reduced description.

V(r) = r^4/4 + alpha r^2/2 + beta r ;  equilibria: r^3 + alpha r + beta = 0.
Bistable iff 4 alpha^3 + 27 beta^2 < 0. This is a generic normal form, not
derived from the ODE coefficients in model.py.
"""

import numpy as np


def is_bistable(alpha, beta):
    return 4 * alpha**3 + 27 * beta**2 < 0


def equilibria(alpha, beta):
    roots = np.roots([1, 0, alpha, beta])
    return np.sort(roots[np.abs(roots.imag) < 1e-9].real)
