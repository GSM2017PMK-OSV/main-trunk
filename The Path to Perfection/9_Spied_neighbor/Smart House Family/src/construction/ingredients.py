"""Ингредиенты для бетона: цемент, песок, щебень, вода + добавки"""


class Ingredient:
    """Базовый ингредиент."""

    def __init__(self, name: str, unit: str, quantity: float, quality_notes: str = ""):
        self.name = name
        self.unit = unit
        self.quantity = quantity
        self.quality_notes = quality_notes

    def __repr__(self):
        return f"{self.name}: {self.quantity} {self.unit}"


class Cement(Ingredient):
    def __init__(self, quantity_kg: float, brand: str = "M500"):
        super().__init__(
            name=f"Цемент {brand}",
            unit="кг",
            quantity=quantity_kg,
            quality_notes="Сухой, без комков, свежий (не старше 3 мес).",
        )
        self.brand = brand


class Sand(Ingredient):
    def __init__(self, quantity_kg: float, kind: str = "речной"):
        super().__init__(
            name=f"Песок {kind}",
            unit="кг",
            quantity=quantity_kg,
            quality_notes="Чистый, без глины, фракция 1.5–2.5 мм.",
        )
        self.kind = kind


class Gravel(Ingredient):
    def __init__(self, quantity_kg: float, fraction_mm: str = "5-20"):
        super().__init__(
            name=f"Щебень фракция {fraction_mm} мм",
            unit="кг",
            quantity=quantity_kg,
            quality_notes="Гранитный или гравийный, без пыли, промытый.",
        )
        self.fraction_mm = fraction_mm


class Water(Ingredient):
    def __init__(self, quantity_l: float):
        super().__init__(
            name="Вода",
            unit="л",
            quantity=quantity_l,
            quality_notes="Питьевая, без масел и органики, +15…+20 °C.",
        )


class Plasticizer(Ingredient):
    def __init__(self, quantity_l: float):
        super().__init__(
            name="Пластификатор",
            unit="л",
            quantity=quantity_l,
            quality_notes="Улучшает текучесть, дозировка по инструкции.",
        )


class IngredientKit:
    """Комплект ингредиентов на замес."""

    def __init__(
        self, cement: Cement, sand: Sand, gravel: Gravel, water: Water, plasticizer: Plasticizer | None = None
    ):
        self.cement = cement
        self.sand = sand
        self.gravel = gravel
        self.water = water
        self.plasticizer = plasticizer

    def all(self) -> list:
        items = [self.cement, self.sand, self.gravel, self.water]
        if self.plasticizer:
            items.append(self.plasticizer)
        return items

    def total_weight_kg(self) -> float:
        return self.cement.quantity + self.sand.quantity + self.gravel.quantity + self.water.quantity

    def checklist(self) -> list:
        """Чек-лист проверки качества ингредиентов."""
        return [
            f"{self.cement.name}: {self.cement.quality_notes}",
            f"{self.sand.name}: {self.sand.quality_notes}",
            f"{self.gravel.name}: {self.gravel.quality_notes}",
            f"{self.water.name}: {self.water.quality_notes}",
        ] + ([f"{self.plasticizer.name}: {self.plasticizer.quality_notes}"] if self.plasticizer else [])


def build_kit(volume_m3: float, grade: str = "M300") -> IngredientKit:
    """Собирает комплект ингредиентов под объём."""
    from .recipe_book import RECIPES

    r = RECIPES[grade]
    cement_kg = r["cement_per_m3"] * volume_m3
    sand_kg = cement_kg * r["sand"] / r["cement"]
    gravel_kg = cement_kg * r["gravel"] / r["cement"]
    water_l = cement_kg * r["water_ratio"]
    return IngredientKit(
        cement=Cement(cement_kg, brand="M500"),
        sand=Sand(sand_kg, kind="речной"),
        gravel=Gravel(gravel_kg, fraction_mm="5-20"),
        water=Water(water_l),
        plasticizer=Plasticizer(cement_kg * 0.01),  # ~1% от цемента
    )
