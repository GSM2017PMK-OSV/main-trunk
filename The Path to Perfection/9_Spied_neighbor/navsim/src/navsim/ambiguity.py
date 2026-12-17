"""Разрешение целочисленных неоднозначностей (LAMBDA) и cycle-slip."""
import numpy as np

class AmbiguityResolver:
    """Упрощённый LAMBDA: Z-преобразование + поиск."""
    def __init__(self, n_amb: int):
        self.n_amb = n_amb
        self.N = np.zeros(n_amb, dtype=float)  # float ambiguities
        self.fixed = False

    def update_float(self, N_float: np.ndarray, Q_N: np.ndarray):
        self.N = N_float.copy()
        self.Q_N = Q_N.copy()

    def resolve(self, max_candidates: int = 2) -> tuple[np.ndarray, float]:
        """Возвращает (N_fixed, ratio) — ratio = второй/первый минимум."""
        # Упрощение: округление + ratio test
        N_int = np.round(self.N)
        residuals = []
        for k in range(max_candidates):
            # кандидаты: округление с малыми вариациями
            cand = N_int.copy()
            if k == 1 and len(cand) > 0:
                cand[0] += 1
            d = self.N - cand
            res = float(d @ np.linalg.inv(self.Q_N) @ d)
            residuals.append(res)
        residuals.sort()
        ratio = residuals[1] / max(residuals[0], 1e-12)
        self.fixed = ratio > 3.0
        return N_int, ratio

    def cycle_slip_detect(self, phase_prev: np.ndarray,
                          phase_curr: np.ndarray,
                          threshold: float = 0.05) -> np.ndarray:
        """Обнаружение cycle slip по разности фаз."""
        d = np.abs(phase_curr - phase_prev)
        return d > threshold

class PhaseObservable:
    """Фазовая наблюдаемая: Φ = ρ/λ + N + ε."""
    def __init__(self, wavelength: float, sigma: float = 0.01, rng=None):
        self.wavelength = wavelength
        self.sigma = sigma
        self.rng = rng or np.random.default_rng(0)
        self.N = None

    def init_ambiguity(self, rho_true: float, phase_meas: float):
        self.N = round(phase_meas - rho_true / self.wavelength)

    def measure(self, rho_true: float) -> float:
        if self.N is None:
            self.N = 0.0
        return (rho_true / self.wavelength + self.N
                + self.sigma * self.rng.standard_normal())
