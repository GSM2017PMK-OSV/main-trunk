"""Ядро модели «Сложно, но возможно»."""
from dataclasses import dataclass, field
import numpy as np

W0 = np.array([0.45, 0.20, 0.25, 0.10, 0.15])
SIGN = np.array([1, 1, 1, 1, -1])

@dataclass
class Params:
    w: np.ndarray = field(default_factory=lambda: W0.copy())
    lam0: float = 0.05    # базовая скорость забывания, 1/день
    alpha: float = 3.0    # влияние сложности на забывание
    delta: float = 0.8    # ослабление забывания после каждого повтора
    a_p: float = 1.0      # коэффициент ученика

def difficulty(x: np.ndarray, p: Params) -> float:
    """D = clip(w1 s + w2 u + w3(1-F) + w4(1-M) - w5 R, 0, 1)."""
    return float(np.clip((np.asarray(x) * SIGN) @ p.w, 0.0, 1.0))

def forgetting_rate(D: float, n: int, p: Params) -> float:
    return p.lam0 * p.a_p * (1 + p.alpha * D) * p.delta ** (n - 1)

def error_prob(D: float, n: int, t: float, p: Params) -> float:
    return float(1 - np.exp(-forgetting_rate(D, n, p) * t))

def interval(D: float, n: int, p: Params, theta: float = 0.8) -> float:
    """I_n = ln(1/theta) / lambda_n (дни)."""
    if not 0 < theta < 1:
        raise ValueError("theta должно быть в (0, 1)")
    return float(np.log(1 / theta) / forgetting_rate(D, n, p))

def time_needed(D: float, p: Params, n_rep: int = 5, theta: float = 0.8) -> float:
    return float(sum(interval(D, n, p, theta) for n in range(1, n_rep + 1)))

def is_feasible(D: float, p: Params, budget_days: float, n_rep: int = 5, theta: float = 0.8) -> bool:
    """Критерий «возможно»: T_need <= T_budget."""
    return time_needed(D, p, n_rep, theta) <= budget_days

def sensitivity(c_K: int, p: Params, s_max: float = 48, u_max: float = 4) -> dict:
    """Частные производные D по параметрам."""
    w = p.w
    return {"dD/dS": w[0] / s_max, "dD/dU": w[1] / u_max + w[4] / c_K,
            "dD/dF": -w[2], "dD/dM": -w[3]}
