"""GNSS-RO: радиозатмение (атмосфера Земли)."""
import numpy as np

class GNSSRO:
    """Радиозатмение: измерение профиля рефракции атмосферы."""
    def __init__(self, sigma_phase: float = 0.05, rng=None):
        self.sigma_phase = sigma_phase
        self.rng = rng or np.random.default_rng(0)

    def bending_angle(self, impact_param: float, alt_km: float) -> float:
        """Упрощённый угол рефракции α(p) по модели экспоненциальной атмосферы."""
        H = 7.5  # км, высота однородной атмосферы
        if alt_km < 0 or alt_km > 60:
            return 0.0
        alpha = 0.002 * np.exp(-alt_km / H)  # рад
        return float(alpha)

    def measure(self, r_leo: np.ndarray, r_gnss: np.ndarray,
                t: float) -> dict:
        """Возвращает: impact_param, bending, phase_delay."""
        # геометрия затмения: луч касается атмосферы
        d = r_gnss - r_leo
        r_mag = np.linalg.norm(r_leo)
        impact = r_mag * np.sin(np.arccos(
            np.clip(np.dot(d, -r_leo) / (np.linalg.norm(d) * r_mag), -1, 1)))
        alt_km = (impact - 6378137.0) / 1000.0
        bend = self.bending_angle(impact, alt_km)
        phase = 0.001 * bend + self.sigma_phase * self.rng.standard_normal()
        return dict(impact_param=impact, bending=bend, phase_delay=phase,
                    altitude_km=alt_km)
