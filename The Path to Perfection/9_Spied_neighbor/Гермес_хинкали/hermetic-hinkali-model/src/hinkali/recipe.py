"""Полный рецепт хинкали из файла."""

from dataclasses import dataclass


@dataclass
class HinkaliRecipe:
    flour_g: float = 500
    water_ml: float = 250
    salt_tsp: float = 1
    oil_tbsp: float = 2
    beef_g: float = 300
    pork_g: float = 300
    onion_g: float = 200
    garlic_cloves: int = 2
    water_filling_ml: float = 100
    cilantro_bunch: int = 1
    dough_per_item_g: float = 40
    filling_per_item_g: float = 40
    radius_cm: float = 6.0
    thickness_mm: float = 2.0
    folds_max: int = 32
    cook_min: tuple = (8, 10)
    yield_items: int = 20

    def check_invariants(self) -> dict:
        return {
            "lambda1": self.flour_g / self.water_ml,
            "lambda2": (self.beef_g + self.pork_g) / self.onion_g,
            "lambda3": self.dough_per_item_g / self.filling_per_item_g,
        }
