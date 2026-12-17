"""GNSS-R: рефлектометрия (отражения от поверхности океана/льда)."""
import numpy as np

class GNSSR:
    """Рефлектометрия: отражённый сигнал от поверхности Земли."""
    def __init__(self, sigma_delay: float = 1e-9, rng=None):
        self.sigma_delay = sigma_delay
        self.rng = rng or np.random.default_rng(0)

    def specular_point(self, r_leo: np.ndarray, r_gnss: np.ndarray) -> np.ndarray:
        """Зеркальная точка на поверхности Земли (метод касательной)."""
        # Упрощение: точка касания луча с высотой 0
        d = r_gnss - r_leo
        t_cross = -np.dot(r_leo, d) / np.dot(d, d)
        return r_leo + t_cross * d

    def delay_doppler_map(self, r_leo: np.ndarray, r_gnss: np.ndarray,
                          t: float) -> dict:
        """DDM: delay-Doppler map (упрощённо)."""
        spec = self.specular_point(r_leo, r_gnss)
        range_dir = np.linalg.norm(r_gnss - spec) + np.linalg.norm(spec - r_leo)
        range_ref = np.linalg.norm(r_gnss - r_leo)
        delay = (range_dir - range_ref) / 299792458.0
        return dict(specular_point=spec, delay=float(delay),
                    roughness=0.1)
