"""Фабрика бетона — как приготовить бетон в домашних условиях"""

from .recipe_book import RECIPES


class ConcreteFactory:
    """Готовит бетон: расчёт + инструкция + техника безопасности."""

    def __init__(self, grade: str = "M300"):
        if grade not in RECIPES:
            raise ValueError(f"Марка {grade} не поддерживается. Доступно: {list(RECIPES)}")
        self.grade = grade
        self.recipe = RECIPES[grade]

    def calculate(self, volume_m3: float) -> dict:
        cement_per_m3 = self.recipe["cement_per_m3"]
        cement_kg = cement_per_m3 * volume_m3
        sand_kg = cement_kg * self.recipe["sand"] / self.recipe["cement"]
        gravel_kg = cement_kg * self.recipe["gravel"] / self.recipe["cement"]
        water_l = cement_kg * self.recipe["water_ratio"]
        return {
            "grade": self.grade,
            "volume_m3": volume_m3,
            "cement_kg": round(cement_kg, 1),
            "sand_kg": round(sand_kg, 1),
            "gravel_kg": round(gravel_kg, 1),
            "water_l": round(water_l, 1),
        }

    def step_by_step_instructions(self) -> list:
        """Пошаговая инструкция приготовления."""
        return [
            "1. Подготовь сухие компоненты: цемент, песок, щебень.",
            "2. Смешай сухо в пропорции Ц:П:Щ = "
            f"{self.recipe['cement']}:{self.recipe['sand']}:{self.recipe['gravel']}.",
            "3. Добавь воду (В/Ц = " f"{self.recipe['water_ratio']}).",
            "4. Перемешивай 5–10 минут до однородной массы.",
            "5. Добавь пластификатор по инструкции (опционально).",
            "6. Используй в течение 1–2 часов.",
        ]

    def safety_rules(self) -> list:
        return [
            "Надень перчатки и очки — цемент щелочной.",
            "Не вдыхай сухую смесь — используй респиратор.",
            "Бетон — тяжёлый: работай с помощником.",
            "Не бросай остатки в канализацию — загрязняет.",
        ]

    def quality_checks(self) -> list:
        return [
            "Осадка конуса: 5–9 см для фундамента.",
            "Убедись, что песок чистый (без глины).",
            "Вода — питьевая, без масла и органики.",
            "Замешивай небольшими порциями для однородности.",
        ]
