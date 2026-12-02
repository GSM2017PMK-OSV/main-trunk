"""Тесто: замес, инварианты, спектр."""
import numpy as np


class Dough:
    def __init__(self, flour_g=500, water_ml=250, salt_tsp=1, oil_tbsp=2):
        self.flour = flour_g
        self.water = water_ml
        self.salt = salt_tsp
        self.oil = oil_tbsp

    def lambda_flour_water(self) -> float:
        return self.flour / self.water

    def membrane_frequency(self, r_cm: float, h_mm: float,
                           sigma: float = 1.0, rho: float = 1.0) -> float:
        """omega ~ alpha/r * sqrt(sigma/(rho*h))."""
        alpha = 2.4048  # первый корень J0
        return float(alpha / r_cm * np.sqrt(sigma / (rho * h_mm)))
