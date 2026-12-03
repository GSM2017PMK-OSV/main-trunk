import numpy as np


def validate_x(x, lam_range=(0, 20), mu_range=(-10, 10), S_range=(-10, 10)):
    if not isinstance(x, np.ndarray) or x.shape != (3,):
        raise ValueError("x должен быть np.ndarray формы (3,)")
    if np.any(np.isnan(x)) or np.any(np.isinf(x)):
        raise ValueError("x содержит NaN или inf")
    lam, mu, S = x
    if not (lam_range[0] <= lam <= lam_range[1]):
        raise ValueError(f"lambda вне диапазона {lam_range}")
    if not (mu_range[0] <= mu <= mu_range[1]):
        raise ValueError(f"mu вне диапазона {mu_range}")
    if not (S_range[0] <= S <= S_range[1]):
        raise ValueError(f"S вне диапазона {S_range}")
    return True
