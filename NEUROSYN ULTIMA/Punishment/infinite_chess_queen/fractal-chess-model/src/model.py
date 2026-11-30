import math

PARAMS = {
    "N_games": 14,
    "T_horizon": 50,
    "R_max": 100.0,
    "lambda_micro": 0.002,
    "D_critical": 50.0,
}


def resource_after(t, R0=None, lam=None):
    R0 = PARAMS["R_max"] if R0 is None else R0
    lam = PARAMS["lambda_micro"] if lam is None else lam
    return max(0.0, R0 * math.exp(-lam * t))
