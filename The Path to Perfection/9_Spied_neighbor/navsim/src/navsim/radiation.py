"""Радиационные пояса Van Allen: деградация электроники."""

import numpy as np


class RadiationModel:
    """Упрощённая модель: flux(alt, lat)."""

    def __init__(self):
        self.total_dose_rad = 0.0
        self.seu_count = 0

    def flux(self, altitude_km: float, lat_deg: float) -> float:
        """Поток частиц (условные единицы) — два пояса."""
        # внутренний пояс: 1000–6000 км
        # внешний: 13000–25000 км
        if 1000 < altitude_km < 6000:
            return 1.0 * np.exp(-(((altitude_km - 3000) / 1500) ** 2))
        if 13000 < altitude_km < 25000:
            return 0.5 * np.exp(-(((altitude_km - 19000) / 5000) ** 2))
        return 0.0

    def step(self, altitude_km: float, lat_deg: float, dt: float):
        """Накопление дозы и вероятность SEU."""
        f = self.flux(altitude_km, lat_deg)
        self.total_dose_rad += f * dt * 1e-3  # условно
        # вероятность single-event upset ~ 1e-6 на шаг при высоком flux
        if np.random.random() < f * 1e-6 * dt:
            self.seu_count += 1
            return True  # SEU произошёл
        return False

    def degradation_factor(self) -> float:
        """Деградация сенсоров: 0..1 (1 = нет деградации)."""
        return float(np.exp(-self.total_dose_rad / 1e5))
